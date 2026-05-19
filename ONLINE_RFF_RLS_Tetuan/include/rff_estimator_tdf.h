#ifndef RFF_ESTIMATOR_TDF_H
#define RFF_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    rff_estimator_tdf.h
 * @brief   Online RFF-RLS estimator as a SystemC-AMS TDF module.
 *
 * Identical online-learning loop as ARX_Estimator_TDF:
 *
 *   1. push(u(t))        — slide history + update normaliser
 *   2. predict()         — normalise → RFF map → z^T·theta
 *   3. emit outputs      — prediction / abs_error / ready
 *   4. update(y(t))      — RLS update in projected space
 *
 * Warm-up
 * -------
 * warmup_needed = max(na, nb) + norm_warmup
 * During warm-up ready_out is LOW, prediction_out = 0, no RLS update.
 *
 * Port contract (identical to all other estimators)
 * --------------------------------------------------
 *   IN   features_in      sca_in<FeatureVector>
 *   IN   ground_truth_in  sca_in<double>
 *   IN   valid_in         sca_in<bool>
 *   OUT  prediction_out   sca_out<double>
 *   OUT  ground_truth_out sca_out<double>
 *   OUT  abs_error_out    sca_out<double>
 *   OUT  ready_out        sca_out<bool>
 *****************************************************************************/

#include "feature_vector.h"
#include "rff_rls_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

SCA_TDF_MODULE(RFF_Estimator_TDF)
{
public:
    sca_tdf::sca_in<rfsim::FeatureVector> features_in;
    sca_tdf::sca_in<double>               ground_truth_in;
    sca_tdf::sca_in<bool>                 valid_in;

    sca_tdf::sca_out<double> prediction_out;
    sca_tdf::sca_out<double> ground_truth_out;
    sca_tdf::sca_out<double> abs_error_out;
    sca_tdf::sca_out<bool>   ready_out;

    RFF_Estimator_TDF(sc_core::sc_module_name         name,
                      std::unique_ptr<RFFRLSPredictor> predictor,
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
        std::cout << "[RFF_Estimator] online RFF-RLS active, timestep="
                  << ts_ << " s\n";
        if (predictor_)
            std::cout << "[RFF_Estimator] D=" << predictor_->rff_dim()
                      << "  d_raw=" << predictor_->raw_dim() << "\n";
    }

    void processing() override
    {
        const rfsim::FeatureVector fv    = features_in    .read();
        const double               truth = ground_truth_in.read();
        const bool                 valid = valid_in       .read();

        // ── Invalid tick: replay, no update ───────────────────────────────
        if (!valid)
        {
            prediction_out  .write(last_pred_);
            ground_truth_out.write(last_truth_);
            abs_error_out   .write(last_abs_err_);
            ready_out       .write(false);
            return;
        }

        // ── Copy FeatureVector → scratch ──────────────────────────────────
        for (std::size_t i = 0; i < rfsim::kNumFeatures; ++i)
            scratch_[i] = fv[i];

        // ── Step 1: push (slides history + updates normaliser) ────────────
        predictor_->push(scratch_);

        // ── Warm-up guard ─────────────────────────────────────────────────
        if (!predictor_->ready())
        {
            prediction_out  .write(0.0);
            ground_truth_out.write(truth);
            abs_error_out   .write(0.0);
            ready_out       .write(false);
            ++ticks_warmup_;
            return;
        }

        // ── Step 2: predict ───────────────────────────────────────────────
        const double pred = predictor_->predict();
        const double err  = std::abs(pred - truth);

        // ── Step 3: emit ──────────────────────────────────────────────────
        last_pred_    = pred;
        last_truth_   = truth;
        last_abs_err_ = err;

        prediction_out  .write(pred);
        ground_truth_out.write(truth);
        abs_error_out   .write(err);
        ready_out       .write(true);

        // ── Step 4: online RLS update ─────────────────────────────────────
        predictor_->update(truth);

        ++num_predicted_;
    }

    std::size_t num_predicted() const { return num_predicted_; }
    std::size_t ticks_warmup()  const { return ticks_warmup_;  }

    const RFFRLSPredictor* predictor() const { return predictor_.get(); }

private:
    std::unique_ptr<RFFRLSPredictor> predictor_;
    double                           ts_;

    std::vector<double> scratch_;

    double      last_pred_    = 0.0;
    double      last_truth_   = 0.0;
    double      last_abs_err_ = 0.0;

    std::size_t num_predicted_ = 0;
    std::size_t ticks_warmup_  = 0;
};

#endif // RFF_ESTIMATOR_TDF_H