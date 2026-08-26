#ifndef ONLINE_ESTIMATOR_TDF_H
#define ONLINE_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    online_estimator_tdf.h
 * @brief   Generic online-learning estimator as a SystemC-AMS TDF module.
 *
 * This is a templated generalisation of arx_estimator_tdf.h / rff_estimator_tdf.h.
 * Any predictor P that exposes the online contract
 *
 *     void   push(const std::vector<double>&);
 *     bool   ready() const;
 *     double predict();
 *     void   update(double ground_truth);
 *     double last_prediction() const;
 *     std::string backend_name() const;
 *
 * can be dropped in as OnlineEstimatorTDF<P>. The per-tick loop is identical
 * to the hand-written ARX/RFF estimators:
 *
 *   1. push(features)        slide history / update normaliser
 *   2. predict()             compute y_hat from current parameters
 *   3. emit to sink          prediction, abs_error, ready
 *   4. update(ground_truth)  online parameter update
 *
 * Warm-up: while predictor_->ready() is false, ready_out is driven LOW,
 * prediction_out holds 0.0, and update() is skipped.
 *
 * Port contract is byte-for-byte identical to ARX_Estimator_TDF and
 * RFF_Estimator_TDF, so Sink_TDF needs no changes.
 *
 * NOTE on SCA_TDF_MODULE + templates
 * ----------------------------------
 * The SCA_TDF_MODULE macro does not play nicely with template syntax, so the
 * module is written out longhand: a class deriving from sca_tdf::sca_module
 * with an SC_CTOR-free constructor (SystemC-AMS modules don't need SC_CTOR).
 *
 * C++14 only.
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

template <typename Predictor>
class OnlineEstimatorTDF : public sca_tdf::sca_module
{
public:
    sca_tdf::sca_in<rfsim::FeatureVector> features_in;
    sca_tdf::sca_in<double>               ground_truth_in;
    sca_tdf::sca_in<bool>                 valid_in;
    sca_tdf::sca_in<bool>                 is_forecast_in;


    sca_tdf::sca_out<double> prediction_out;
    sca_tdf::sca_out<double> ground_truth_out;
    sca_tdf::sca_out<double> abs_error_out;
    sca_tdf::sca_out<bool>   ready_out;
    sca_tdf::sca_out<bool>   is_forecast_out;

    
    OnlineEstimatorTDF(sc_core::sc_module_name      name,
                       std::unique_ptr<Predictor>   predictor,
                       double                       timestep_seconds)
      : sca_tdf::sca_module(name),
        features_in     ("features_in"),
        ground_truth_in ("ground_truth_in"),
        valid_in        ("valid_in"),
        is_forecast_in  ("is_forecast_in"),
        prediction_out  ("prediction_out"),
        ground_truth_out("ground_truth_out"),
        abs_error_out   ("abs_error_out"),
        ready_out       ("ready_out"),
        is_forecast_out ("is_forecast_out"),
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
        std::cout << "[OnlineEstimator] backend="
                  << (predictor_ ? predictor_->backend_name() : "null")
                  << ", timestep=" << ts_ << " s\n";
    }

void processing() override
{
    const rfsim::FeatureVector fv    = features_in    .read();
    const double               truth = ground_truth_in.read();
    const bool                 valid = valid_in       .read();
    const bool                 is_fc = is_forecast_in .read();   // NEW

    if (!valid) {
        prediction_out  .write(last_pred_);
        ground_truth_out.write(last_truth_);
        abs_error_out   .write(last_abs_err_);
        ready_out       .write(false);
        is_forecast_out .write(false);
        return;
    }

    for (std::size_t i = 0; i < rfsim::kNumFeatures; ++i)
        scratch_[i] = fv[i];
    predictor_->push(scratch_);

    if (!predictor_->ready()) {
        predictor_->update(truth);          // warm-up fix (riempie y_hist_)
        prediction_out  .write(0.0);
        ground_truth_out.write(truth);
        abs_error_out   .write(0.0);
        ready_out       .write(false);
        is_forecast_out .write(false);
        ++ticks_warmup_;
        return;
    }

    const double pred = predictor_->predict();   // y_hist_[0] = y(t-1) qui

    if (is_fc) {
        last_pred_ = pred; last_truth_ = std::nan(""); last_abs_err_ = 0.0;
        prediction_out  .write(pred);
        ground_truth_out.write(std::nan(""));
        abs_error_out   .write(0.0);
        ready_out       .write(true);
        is_forecast_out .write(true);

        // ARX models: fill y_hist_ with the prediction so lag-based experts
        // can look back into the forecast horizon on the next tick.
        // Non-AR models: features alone drive the prediction; calling update()
        // with a synthetic truth corrupts the learned weights → skip entirely.
        if (predictor_->is_autoregressive())
            predictor_->update(pred);

        ++num_forecast_;
        return;
    }

    // ── Test set: verità reale ───────────────────────────────────────────
    const double err = std::abs(pred - truth);
    last_pred_ = pred; last_truth_ = truth; last_abs_err_ = err;
    prediction_out  .write(pred);
    ground_truth_out.write(truth);
    abs_error_out   .write(err);
    ready_out       .write(true);
    is_forecast_out .write(false);
    predictor_->update(truth);
    ++num_predicted_;
}

    std::size_t      num_predicted() const { return num_predicted_; }
    std::size_t      ticks_warmup()  const { return ticks_warmup_;  }
    const Predictor* predictor()     const { return predictor_.get(); }
    std::size_t num_forecast() const { return num_forecast_; }

private:
    std::unique_ptr<Predictor> predictor_;
    double                     ts_;

    std::vector<double> scratch_;

    double last_pred_    = 0.0;
    double last_truth_   = 0.0;
    double last_abs_err_ = 0.0;

    std::size_t num_predicted_ = 0;
    std::size_t ticks_warmup_  = 0;
    std::size_t num_forecast_ = 0;
};

#endif // ONLINE_ESTIMATOR_TDF_H