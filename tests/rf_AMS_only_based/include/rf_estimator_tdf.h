#ifndef RF_ESTIMATOR_TDF_H
#define RF_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    rf_estimator_tdf.h
 * @brief   Random Forest estimator as a single SystemC-AMS TDF module.
 *
 * Pure-AMS replacement of the former TLM target + TDF source pair.
 * No TLM socket, no shared bridge, no extension: the data path is a
 * straightforward TDF chain where features arrive on an sca_in port,
 * ONNX inference runs in processing(), and prediction / abs_error are
 * written to sca_out ports.
 *
 * Why a single module is enough now
 * ---------------------------------
 * With TLM gone there is no longer a need to split sc_module from
 * sca_tdf::sca_module: every port is a TDF port, which is exactly the
 * constraint that forced the two-module design before. Simpler is
 * better.
 *
 * Inference is invoked only when valid_in == true. Until the first
 * valid sample arrives the outputs hold their initial values
 * (pred=0, ready=false) so the sink can classify "pre-data" ticks.
 *****************************************************************************/

#include "feature_vector.h"
#include "onnx_rf_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

SCA_TDF_MODULE(RF_Estimator_TDF)
{
public:
    // Inputs — from AMS_DataSource
    sca_tdf::sca_in<rfsim::FeatureVector> features_in;
    sca_tdf::sca_in<double>               ground_truth_in;
    sca_tdf::sca_in<bool>                 valid_in;

    // Outputs — to Sink_TDF
    sca_tdf::sca_out<double> prediction_out;
    sca_tdf::sca_out<double> ground_truth_out;
    sca_tdf::sca_out<double> abs_error_out;
    sca_tdf::sca_out<bool>   ready_out;

    RF_Estimator_TDF(sc_core::sc_module_name          name,
                     std::unique_ptr<ONNXRFPredictor> predictor,
                     double                           timestep_seconds)
      : sca_module(name),
        features_in     ("features_in"),
        ground_truth_in ("ground_truth_in"),
        valid_in        ("valid_in"),
        prediction_out  ("prediction_out"),
        ground_truth_out("ground_truth_out"),
        abs_error_out   ("abs_error_out"),
        ready_out       ("ready_out"),
        predictor_(std::move(predictor)),
        ts_(timestep_seconds)
    {
        // Pre-allocate the scratch vector once so processing() never
        // allocates on the hot path.
        scratch_.resize(rfsim::kNumFeatures);
    }

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[RF_Estimator] TDF estimator active, timestep="
                  << ts_ << " s\n";
        if (predictor_)
            std::cout << "[RF_Estimator] predictor has "
                      << predictor_->num_features() << " features\n";

        // No port writes here — LRM 4.1.1.5.16 forbids writing TDF
        // outputs outside processing().
    }

    void processing() override
    {
        const rfsim::FeatureVector fv    = features_in    .read();
        const double               truth = ground_truth_in.read();
        const bool                 valid = valid_in       .read();

        if (!valid)
        {
            // No new data this tick — propagate the last valid prediction
            // (so "repeated"-tick detection in Sink_TDF still works) but
            // mark ready=false so the sink ignores it.
            prediction_out  .write(last_pred_);
            ground_truth_out.write(last_truth_);
            abs_error_out   .write(last_abs_err_);
            ready_out       .write(false);
            return;
        }

        // Copy the fixed-size FeatureVector into the predictor's
        // std::vector<double> input contract.
        for (std::size_t i = 0; i < rfsim::kNumFeatures; ++i)
            scratch_[i] = fv[i];

        const double pred = predictor_->predict(scratch_);
        const double err  = std::abs(pred - truth);

        last_pred_    = pred;
        last_truth_   = truth;
        last_abs_err_ = err;

        prediction_out  .write(pred);
        ground_truth_out.write(truth);
        abs_error_out   .write(err);
        ready_out       .write(true);

        ++num_received_;
    }

    std::size_t num_received() const { return num_received_; }

private:
    std::unique_ptr<ONNXRFPredictor> predictor_;
    double                           ts_;

    // Reused per-tick scratch buffer — the predictor takes vector<double>.
    std::vector<double>              scratch_;

    // Last valid sample, replayed on invalid ticks.
    double last_pred_    = 0.0;
    double last_truth_   = 0.0;
    double last_abs_err_ = 0.0;

    std::size_t num_received_ = 0;
};

#endif // RF_ESTIMATOR_TDF_H