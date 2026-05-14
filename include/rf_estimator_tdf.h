#ifndef RF_ESTIMATOR_TDF_H
#define RF_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    rf_estimator_tdf.h
 * @brief   Random Forest estimator as a single SystemC-AMS TDF module.
 *
 * Owns an IPredictor (base_predictor.h) via unique_ptr so it is backend-
 * agnostic. In practice sc_main passes an ONNXRFPredictor, which is a
 * single-step model: ready() is true after the first push(), so there is
 * no warm-up phase for this estimator.
 *****************************************************************************/

#include "base_predictor.h"
#include "feature_vector.h"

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
    sca_tdf::sca_in<rfsim::FeatureVector> features_in;
    sca_tdf::sca_in<double>               ground_truth_in;
    sca_tdf::sca_in<bool>                 valid_in;

    sca_tdf::sca_out<double> prediction_out;
    sca_tdf::sca_out<double> ground_truth_out;
    sca_tdf::sca_out<double> abs_error_out;
    sca_tdf::sca_out<bool>   ready_out;

    RF_Estimator_TDF(sc_core::sc_module_name  name,
                     std::unique_ptr<IPredictor> predictor,
                     double                   timestep_seconds)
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
        scratch_.resize(rfsim::kNumFeatures);
    }

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[RF_Estimator] TDF estimator active ("
                  << (predictor_ ? predictor_->backend_name() : "null")
                  << "), timestep=" << ts_ << " s\n";
        if (predictor_)
            std::cout << "[RF_Estimator] predictor has "
                      << predictor_->num_features() << " features\n";
    }

    void processing() override
    {
        const rfsim::FeatureVector fv    = features_in    .read();
        const double               truth = ground_truth_in.read();
        const bool                 valid = valid_in       .read();

        if (!valid)
        {
            prediction_out  .write(last_pred_);
            ground_truth_out.write(last_truth_);
            abs_error_out   .write(last_abs_err_);
            ready_out       .write(false);
            return;
        }

        for (std::size_t i = 0; i < rfsim::kNumFeatures; ++i)
            scratch_[i] = fv[i];

        predictor_->push(scratch_);

        if (!predictor_->ready())
        {
            // Should not happen for RF, but guard anyway
            prediction_out  .write(0.0);
            ground_truth_out.write(truth);
            abs_error_out   .write(0.0);
            ready_out       .write(false);
            return;
        }

        const double pred = predictor_->predict();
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
    std::unique_ptr<IPredictor> predictor_;
    double                      ts_;

    std::vector<double> scratch_;

    double      last_pred_    = 0.0;
    double      last_truth_   = 0.0;
    double      last_abs_err_ = 0.0;

    std::size_t num_received_ = 0;
};

#endif // RF_ESTIMATOR_TDF_H