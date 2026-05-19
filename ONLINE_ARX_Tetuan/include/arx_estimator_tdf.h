#ifndef ARX_ESTIMATOR_TDF_H
#define ARX_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    arx_estimator_tdf.h
 * @brief   Online ARX-RLS estimator as a SystemC-AMS TDF module.
 *
 * Unlike RF_Estimator_TDF (offline, no learning after loading ONNX),
 * this module drives the full online-learning loop every TDF tick:
 *
 *   1. push(features)          — slide feature history window
 *   2. predict()               — compute y_hat from current theta
 *   3. emit outputs to sink    — prediction, abs_error, ready
 *   4. update(ground_truth)    — RLS parameter update
 *
 * Step 4 uses the ground_truth value that arrives on ground_truth_in
 * from AMS_DataSource — this is the "online supervision" signal.
 *
 * Warm-up (first max(na, nb) ticks)
 * -----------------------------------
 * During warm-up, predict() is unreliable (history buffers are zeros).
 * ready_out is driven LOW and prediction_out holds 0.0.
 * update() is also skipped during warm-up.
 *
 * Port contract (identical to RF_Estimator_TDF for sink compatibility)
 * ----------------------------------------------------------------------
 *   IN   features_in      sca_in<FeatureVector>
 *   IN   ground_truth_in  sca_in<double>
 *   IN   valid_in         sca_in<bool>
 *   OUT  prediction_out   sca_out<double>
 *   OUT  ground_truth_out sca_out<double>
 *   OUT  abs_error_out    sca_out<double>
 *   OUT  ready_out        sca_out<bool>
 *****************************************************************************/

#include "arx_rls_predictor.h"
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

SCA_TDF_MODULE(ARX_Estimator_TDF)
{
public:
    sca_tdf::sca_in<rfsim::FeatureVector> features_in;
    sca_tdf::sca_in<double>               ground_truth_in;
    sca_tdf::sca_in<bool>                 valid_in;

    sca_tdf::sca_out<double> prediction_out;
    sca_tdf::sca_out<double> ground_truth_out;
    sca_tdf::sca_out<double> abs_error_out;
    sca_tdf::sca_out<bool>   ready_out;

    ARX_Estimator_TDF(sc_core::sc_module_name        name,
                      std::unique_ptr<ARXRLSPredictor> predictor,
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
        scratch_.resize(rfsim::kNumFeatures);
    }

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[ARX_Estimator] online ARX-RLS active, timestep="
                  << ts_ << " s\n";
        if (predictor_)
            std::cout << "[ARX_Estimator] d=" << predictor_->theta().size()
                      << " parameters\n";
    }

    void processing() override
    {
        const rfsim::FeatureVector fv    = features_in    .read();
        const double               truth = ground_truth_in.read();
        const bool                 valid = valid_in       .read();

        // ── invalid tick: replay last outputs, do NOT update ───────────────
        if (!valid)
        {
            prediction_out  .write(last_pred_);
            ground_truth_out.write(last_truth_);
            abs_error_out   .write(last_abs_err_);
            ready_out       .write(false);
            return;
        }

        // ── copy FeatureVector → scratch vector ────────────────────────────
        for (std::size_t i = 0; i < rfsim::kNumFeatures; ++i)
            scratch_[i] = fv[i];

        // ── Step 1: push features into history window ──────────────────────
        predictor_->push(scratch_);

        // ── warm-up: history not yet full ──────────────────────────────────
        if (!predictor_->ready())
        {
            prediction_out  .write(0.0);
            ground_truth_out.write(truth);
            abs_error_out   .write(0.0);
            ready_out       .write(false);
            ++ticks_warmup_;
            return;
        }

        // ── Step 2: predict ────────────────────────────────────────────────
        const double pred = predictor_->predict();
        const double err  = std::abs(pred - truth);

        // ── Step 3: emit to sink ───────────────────────────────────────────
        last_pred_    = pred;
        last_truth_   = truth;
        last_abs_err_ = err;

        prediction_out  .write(pred);
        ground_truth_out.write(truth);
        abs_error_out   .write(err);
        ready_out       .write(true);

        // ── Step 4: online RLS update with the ground truth ────────────────
        // This is the key difference from the offline estimators:
        // the model learns from every sample as it arrives.
        predictor_->update(truth);

        ++num_predicted_;
    }

    std::size_t num_predicted() const { return num_predicted_; }
    std::size_t ticks_warmup()  const { return ticks_warmup_;  }

    /** Access the predictor for final diagnostics in sc_main. */
    const ARXRLSPredictor* predictor() const { return predictor_.get(); }

private:
    std::unique_ptr<ARXRLSPredictor> predictor_;
    double                           ts_;

    std::vector<double> scratch_;

    double      last_pred_    = 0.0;
    double      last_truth_   = 0.0;
    double      last_abs_err_ = 0.0;

    std::size_t num_predicted_ = 0;
    std::size_t ticks_warmup_  = 0;
};

#endif // ARX_ESTIMATOR_TDF_H