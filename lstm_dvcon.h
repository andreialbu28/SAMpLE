// lstm_power_estimator_tdf.h
#ifndef LSTM_POWER_ESTIMATOR_TDF_H
#define LSTM_POWER_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    lstm_power_estimator_tdf.h
 * @brief   LSTM-based power estimator as a SystemC-AMS TDF module.
 * 
 * This module uses the ONNXPowerEngine to predict power consumption
 * based on the current state (activity) and recent power history.
 *****************************************************************************/

#include "onnx_power_engine.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <string>

SCA_TDF_MODULE(LSTMPowerEstimatorTDF)
{
public:
    // Inputs
    sca_tdf::sca_in<std::string> state_in;      // Current state/activity
    sca_tdf::sca_in<double>      actual_power_in;  // Ground truth (for training/validation)
    sca_tdf::sca_in<bool>        valid_in;       // Data valid flag

    // Outputs
    sca_tdf::sca_out<double>     predicted_power_out;
    sca_tdf::sca_out<double>     error_out;
    sca_tdf::sca_out<bool>       ready_out;

    LSTMPowerEstimatorTDF(sc_core::sc_module_name name,
                          std::unique_ptr<ONNXPowerEngine> engine,
                          double timestep_seconds)
      : sca_module(name),
        state_in("state_in"),
        actual_power_in("actual_power_in"),
        valid_in("valid_in"),
        predicted_power_out("predicted_power_out"),
        error_out("error_out"),
        ready_out("ready_out"),
        engine_(std::move(engine)),
        ts_(timestep_seconds)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[LSTMPowerEstimator] initialized, timestep=" 
                  << ts_ << " s\n";
    }

    void processing() override
    {
        bool valid = valid_in.read();
        
        if (!valid)
        {
            // No new data - propagate last values
            predicted_power_out.write(last_prediction_);
            error_out.write(last_error_);
            ready_out.write(false);
            return;
        }

        std::string state = state_in.read();
        double actual_power = actual_power_in.read();

        // Predict power for current state (using recent history)
        double predicted_power = engine_->predict(state);
        double error = std::abs(predicted_power - actual_power);

        // Update engine with ground truth for next prediction
        engine_->push_sample(state, actual_power);

        // Store for replay on invalid ticks
        last_prediction_ = predicted_power;
        last_error_ = error;

        // Write outputs
        predicted_power_out.write(predicted_power);
        error_out.write(error);
        ready_out.write(true);

        ++num_processed_;
    }

    void end_of_simulation()
    {
        std::cout << "\n[LSTMPowerEstimator] Statistics:\n";
        std::cout << "  Processed samples: " << num_processed_ << "\n";
        std::cout << "  Real samples (window filled): " << engine_->real_samples() << "\n";
        std::cout << "  Last prediction: " << engine_->last_prediction() << " W\n";
    }

    size_t num_processed() const { return num_processed_; }

private:
    std::unique_ptr<ONNXPowerEngine> engine_;
    double ts_;
    
    double last_prediction_ = 0.0;
    double last_error_ = 0.0;
    size_t num_processed_ = 0;
};

#endif // LSTM_POWER_ESTIMATOR_TDF_H