#ifndef ML_ESTIMATOR_TDF_H
#define ML_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    ml_estimator_tdf.h
 * @brief   Model-agnostic TDF estimator. Replaces rf_estimator_tdf.h.
 *
 * Changes from the original RF_Estimator_TDF:
 *   - Uses mlsim::FeatureVector (runtime-sized) and mlsim::ONNXPredictor
 *   - scratch_ sized from predictor->num_features() at construction
 *   - No dependency on rfsim:: namespace or kNumFeatures constant
 *   - Exposes out_of_range_count() forwarded from the predictor
 ******************************************************************************/

#include "feature_vector.h"
#include "onnx_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

namespace mlsim
{

SCA_TDF_MODULE(ML_Estimator_TDF)
{
public:
    sca_tdf::sca_in<mlsim::FeatureVector> features_in;
    sca_tdf::sca_in<double>               ground_truth_in;
    sca_tdf::sca_in<bool>                 valid_in;

    sca_tdf::sca_out<double> prediction_out;
    sca_tdf::sca_out<double> ground_truth_out;
    sca_tdf::sca_out<double> abs_error_out;
    sca_tdf::sca_out<bool>   ready_out;

    ML_Estimator_TDF(sc_core::sc_module_name        name,
                     std::unique_ptr<ONNXPredictor>  predictor,
                     double                          timestep_seconds)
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
        if (predictor_)
            scratch_.resize(
                static_cast<std::size_t>(predictor_->num_features()));
    }

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[ML_Estimator] TDF estimator active, timestep="
                  << ts_ << " s";
        if (predictor_)
            std::cout << ", n_features=" << predictor_->num_features();
        std::cout << "\n";
    }

    void processing() override
    {
        const mlsim::FeatureVector fv    = features_in    .read();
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

        // Unpack FeatureVector → std::vector<double> for the predictor
        const std::size_t n = std::min(fv.size(), scratch_.size());
        for (std::size_t i = 0; i < n; ++i)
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

    std::size_t num_received()       const noexcept { return num_received_; }
    std::size_t out_of_range_count() const noexcept
    {
        return predictor_ ? predictor_->out_of_range_count() : 0;
    }

private:
    std::unique_ptr<ONNXPredictor> predictor_;
    double                         ts_;
    std::vector<double>            scratch_;

    double      last_pred_    = 0.0;
    double      last_truth_   = 0.0;
    double      last_abs_err_ = 0.0;
    std::size_t num_received_ = 0;
};

} // namespace mlsim

#endif // ML_ESTIMATOR_TDF_H