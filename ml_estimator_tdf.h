#ifndef ML_ESTIMATOR_TDF_H
#define ML_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    ml_estimator_tdf.h
 * @brief   Generic SystemC-AMS TDF wrapper for any IMLModel.
 *
 * This module is MODEL-AGNOSTIC. The same code hosts:
 *   - LinearRegressionModel   (instantaneous, window=1)
 *   - HMMModel                (sequential or instantaneous)
 *   - ONNXModel               (sequential, window=N)
 *
 * Responsibilities:
 *   - Read incoming AMS samples from feature_in (vector port)
 *   - Maintain a sliding window of size required_window_size()
 *   - Call model->predict(window) when is_ready() returns true
 *   - Emit a fallback value during warm-up
 *   - Write the result on prediction_out
 *
 * This is the part of the framework that justifies the "infrastructure"
 * claim: integrating a new ML model only requires implementing IMLModel,
 * not modifying any SystemC-AMS code.
 *****************************************************************************/

#include "core/i_ml_model.h"

#include "systemc.h"
#include "systemc-ams.h"
#include <deque>
#include <memory>
#include <vector>



SCA_TDF_MODULE(MLEstimator_TDF)
{
public:
    sca_tdf::sca_in<double>  feature_in;     // single feature for now
    sca_tdf::sca_out<double> prediction_out;
    sca_tdf::sca_out<bool>   ready_out;      // indicates warm-up completion

    // -------------------------------------------------------------------------
    // Construction
    // -------------------------------------------------------------------------
    //
    // The model is INJECTED at construction time. The TDF module owns it
    // (via unique_ptr) and never knows the concrete type.
    //
    // fallback_value is used during warm-up. Typical choice: empirical mean
    // from Dataset_information.
    //
    MLEstimator_TDF(sc_core::sc_module_name name,
                    std::unique_ptr<IMLModel> model,
                    double timestep_seconds,
                    double fallback_value = 0.0)
        : sca_module(name),
          model_(std::move(model)),
          ts_(timestep_seconds),
          fallback_(fallback_value),
          window_size_(model_ ? model_->required_window_size() : 1)
    {}

    // -------------------------------------------------------------------------
    // TDF lifecycle
    // -------------------------------------------------------------------------

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        if (!model_)
        {
            std::cerr << "[MLEstimator] No model attached. Stopping.\n";
            sc_core::sc_stop();
            return;
        }
        std::cout << "[MLEstimator] Hosting model '" << model_->name()
                  << "' with window=" << window_size_
                  << ", features_in=" << model_->num_features_in() << ".\n";
    }

    void processing() override
    {
        // 1. Push the new sample into the rolling window.
        //    For multi-feature models this would be a vector_in port -> extend
        //    feature_in to sca_tdf::sca_in<vector<double>> when needed.
        std::vector<double> sample = { feature_in.read() };
        push_window(sample);

        // 2. Bridge the readiness state
        bool ready = model_->is_ready() && static_cast<int>(window_.size()) >= window_size_;
        ready_out.write(ready);

        // 3. Either predict or emit fallback
        double output = fallback_;
        if (ready)
        {
            std::vector<std::vector<double>> snapshot(window_.begin(), window_.end());
            auto y = model_->predict(snapshot);
            if (!y.empty()) output = y[0];
        }
        prediction_out.write(output);
    }

    // -------------------------------------------------------------------------
    // Accessors (used by sc_main for reporting)
    // -------------------------------------------------------------------------

    const IMLModel* model() const { return model_.get(); }

private:
    void push_window(const std::vector<double>& sample)
    {
        window_.push_back(sample);
        while (static_cast<int>(window_.size()) > window_size_) window_.pop_front();
    }

    std::unique_ptr<IMLModel>          model_;
    double                             ts_;
    double                             fallback_;
    int                                window_size_;
    std::deque<std::vector<double>>    window_;
};

#endif // ML_ESTIMATOR_TDF_H