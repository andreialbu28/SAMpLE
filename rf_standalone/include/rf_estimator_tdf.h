#ifndef RF_ESTIMATOR_TDF_H
#define RF_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    rf_estimator_tdf.h
 * @brief   SystemC-AMS TDF module hosting the ONNX Random Forest predictor.
 *
 * Pipeline (per TDF tick)
 * -----------------------
 *  1. Read raw feature vector from features_in (vector port, length F)
 *  2. Read ground truth from ground_truth_in
 *  3. Call predictor->predict(features)
 *  4. Write prediction (Watts) to prediction_out
 *  5. Write absolute error to abs_error_out
 *
 * Why a vector input port?
 * ------------------------
 * The earlier MLEstimator_TDF prototype in the project used a scalar
 * sca_in<double>, which only supports models with a single feature.
 * The Random Forest needs all 11 features simultaneously, so this module
 * uses sca_in<std::vector<double>>. This is the "fix" the framework was
 * missing for multi-feature models.
 *
 * Ownership
 * ---------
 * The TDF module owns the predictor through unique_ptr, so the model's
 * lifetime is bound to the simulation. No global state.
 *****************************************************************************/

// ----------------------------------------------------------------------------
// CRITICAL: vector_ostream_fix.h MUST be included before <systemc-ams.h>.
// SystemC-AMS instantiates an internal tracing helper that does
// `str << T` for every sca_signal<T>, so for T = vector<double> we need
// the operator<< to be visible at that template's instantiation point.
// ----------------------------------------------------------------------------
#include "vector_ostream.h"

#include "onnx_rf_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <iostream>
#include <memory>
#include <vector>

SCA_TDF_MODULE(RF_Estimator_TDF)
{
public:
    // -------------------------------------------------------------------------
    // Ports
    // -------------------------------------------------------------------------
    // Multi-feature input is the whole point of this module:
    sca_tdf::sca_in <std::vector<double>>  features_in;
    sca_tdf::sca_in <double>               ground_truth_in;

    sca_tdf::sca_out<double>               prediction_out;
    sca_tdf::sca_out<double>               abs_error_out;
    sca_tdf::sca_out<bool>                 ready_out;

    // -------------------------------------------------------------------------
    // Construction
    // -------------------------------------------------------------------------
    RF_Estimator_TDF(sc_core::sc_module_name name,
                     std::unique_ptr<ONNXRFPredictor> predictor,
                     double timestep_seconds)
      : sca_module(name),
        predictor_(std::move(predictor)),
        ts_(timestep_seconds)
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
        if (!predictor_)
        {
            std::cerr << "[RF_TDF] no predictor attached, stopping\n";
            sc_core::sc_stop();
            return;
        }
        std::cout << "[RF_TDF] hosting RF predictor with "
                  << predictor_->num_features() << " features, "
                  << "timestep=" << ts_ << "s\n";
    }

    void processing() override
    {
        // 1. read raw features + ground truth
        const std::vector<double> features = features_in.read();
        const double truth                  = ground_truth_in.read();

        // 2. inference
        const double pred = predictor_->predict(features);

        // 3. drive outputs
        prediction_out.write(pred);
        abs_error_out .write(std::abs(pred - truth));
        ready_out     .write(true);   // RF is instantaneous, always ready
    }

private:
    std::unique_ptr<ONNXRFPredictor> predictor_;
    double                           ts_;
};

#endif // RF_ESTIMATOR_TDF_H