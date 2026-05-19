#ifndef RF_ESTIMATOR_TLM_TDF_H
#define RF_ESTIMATOR_TLM_TDF_H

/******************************************************************************
 * @file    rf_estimator_tlm_tdf.h
 * @brief   Random Forest estimator bridging TLM-2.0 -> SystemC-AMS TDF.
 *
 * Why two modules?
 * ----------------
 * SystemC-AMS enforces that an sca_tdf::sca_module may only contain
 * sca_tdf ports (sca_in / sca_out / sc_in / sc_out).  A TLM socket
 * (tlm_utils::simple_target_socket) is a plain sc_port and is therefore
 * rejected at elaboration with:
 *
 *   "A sca_tdf::sca_module can contain sca_tdf ports only"
 *
 * The solution is to separate the two roles:
 *
 *   RF_TLM_Target   — plain sc_module
 *                     owns the TLM socket, runs ONNX inference in
 *                     b_transport, writes results into a shared Bridge.
 *
 *   RF_TDF_Source   — sca_tdf::sca_module
 *                     owns the four sca_out ports, reads from the same
 *                     Bridge every TDF tick and forwards the values.
 *
 *   RF_Estimator_TLM_TDF — thin wrapper that owns both sub-modules,
 *                     exposes the socket and the sca_out ports as
 *                     public references, and keeps the public API
 *                     identical to the original single-module design
 *                     so main.cpp needs no changes.
 *
 * Bridge correctness
 * ------------------
 * SystemC processes are cooperatively scheduled (no real concurrency),
 * so a plain struct with no locking is sufficient.  The TDF tick reads
 * the most recent values written by b_transport — "last write wins",
 * the natural semantics for an analog observer.
 *****************************************************************************/

#include "feature_vector.h"
#include "ground_truth_ext.h"
#include "onnx_rf_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>
#include <tlm.h>
#include <tlm_utils/simple_target_socket.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

// =============================================================================
// Bridge — plain shared state, no locking needed (cooperative scheduling)
// =============================================================================
struct RF_Bridge
{
    double pred      = 0.0;
    double truth     = 0.0;
    double abs_err   = 0.0;
    bool   valid     = false;
};

// =============================================================================
// RF_TLM_Target — sc_module that owns the TLM socket
// =============================================================================
class RF_TLM_Target : public sc_core::sc_module
{
public:
    tlm_utils::simple_target_socket<RF_TLM_Target> socket;

    RF_TLM_Target(sc_core::sc_module_name          name,
                  std::unique_ptr<ONNXRFPredictor> predictor,
                  RF_Bridge&                        bridge)
      : sc_core::sc_module(name),
        socket("socket"),
        predictor_(std::move(predictor)),
        bridge_(bridge)
    {
        socket.register_b_transport(this, &RF_TLM_Target::b_transport);
    }

    std::size_t num_received() const { return num_received_; }

    ONNXRFPredictor* predictor() const { return predictor_.get(); }

private:
    void b_transport(tlm::tlm_generic_payload& trans,
                     sc_core::sc_time&         delay)
    {
        (void)delay;

        if (trans.get_command() != tlm::TLM_WRITE_COMMAND)
        {
            trans.set_response_status(tlm::TLM_COMMAND_ERROR_RESPONSE);
            return;
        }

        const unsigned char* raw = trans.get_data_ptr();
        const unsigned int   len = trans.get_data_length();
        const unsigned int   expected =
            static_cast<unsigned int>(rfsim::kNumFeatures * sizeof(float));

        if (!raw || len != expected)
        {
            std::cerr << "[RF_TLM] bad payload: len=" << len
                      << " (expected " << expected << ")\n";
            trans.set_response_status(tlm::TLM_BURST_ERROR_RESPONSE);
            return;
        }

        const float* fbuf = reinterpret_cast<const float*>(raw);
        std::vector<double> features(rfsim::kNumFeatures);
        for (std::size_t i = 0; i < rfsim::kNumFeatures; ++i)
            features[i] = static_cast<double>(fbuf[i]);

        double truth     = 0.0;
        bool   has_truth = false;
        if (auto* gt = trans.get_extension<rfsim::GroundTruthExt>())
        {
            truth     = gt->value;
            has_truth = true;
        }

        const double pred = predictor_->predict(features);

        bridge_.pred    = pred;
        bridge_.truth   = truth;
        bridge_.abs_err = has_truth ? std::abs(pred - truth) : 0.0;
        bridge_.valid   = true;
        ++num_received_;

        trans.set_response_status(tlm::TLM_OK_RESPONSE);
    }

    std::unique_ptr<ONNXRFPredictor> predictor_;
    RF_Bridge&                       bridge_;
    std::size_t                      num_received_ = 0;
};

// =============================================================================
// RF_TDF_Source — sca_tdf::sca_module that owns only sca_out ports
// =============================================================================
SCA_TDF_MODULE(RF_TDF_Source)
{
public:
    sca_tdf::sca_out<double>  prediction_out;
    sca_tdf::sca_out<double>  ground_truth_out;
    sca_tdf::sca_out<double>  abs_error_out;
    sca_tdf::sca_out<bool>    ready_out;

    RF_TDF_Source(sc_core::sc_module_name name,
                  RF_Bridge&              bridge,
                  double                  timestep_seconds)
      : sca_module(name),
        prediction_out  ("prediction_out"),
        ground_truth_out("ground_truth_out"),
        abs_error_out   ("abs_error_out"),
        ready_out       ("ready_out"),
        bridge_(bridge),
        ts_(timestep_seconds)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[RF_TDF] TDF source active, timestep=" << ts_ << " s\n";
    }

    void processing() override
    {
        prediction_out  .write(bridge_.pred);
        ground_truth_out.write(bridge_.truth);
        abs_error_out   .write(bridge_.abs_err);
        ready_out       .write(bridge_.valid);
    }

private:
    RF_Bridge& bridge_;
    double     ts_;
};

// =============================================================================
// RF_Estimator_TLM_TDF — facade that owns both sub-modules.
// Public interface is identical to the original single-module design;
// main.cpp requires zero changes.
// =============================================================================
class RF_Estimator_TLM_TDF : public sc_core::sc_module
{
public:
    // Expose the socket and the four TDF output ports as references so
    // main.cpp can bind them exactly as before.
    tlm_utils::simple_target_socket<RF_TLM_Target>& socket;

    sca_tdf::sca_out<double>& prediction_out;
    sca_tdf::sca_out<double>& ground_truth_out;
    sca_tdf::sca_out<double>& abs_error_out;
    sca_tdf::sca_out<bool>&   ready_out;

    RF_Estimator_TLM_TDF(sc_core::sc_module_name          name,
                         std::unique_ptr<ONNXRFPredictor> predictor,
                         double                           timestep_seconds)
      : sc_core::sc_module(name),
        // sub-modules
        tlm_target_(sc_core::sc_module_name("tlm_target"),
                    std::move(predictor),
                    bridge_),
        tdf_source_(sc_core::sc_module_name("tdf_source"),
                    bridge_,
                    timestep_seconds),
        // reference aliases
        socket          (tlm_target_.socket),
        prediction_out  (tdf_source_.prediction_out),
        ground_truth_out(tdf_source_.ground_truth_out),
        abs_error_out   (tdf_source_.abs_error_out),
        ready_out       (tdf_source_.ready_out)
    {
        std::cout << "[RF_Estimator] TLM target + TDF source instantiated\n";
        if (tlm_target_.predictor())
            std::cout << "[RF_Estimator] predictor has "
                      << tlm_target_.predictor()->num_features()
                      << " features, TDF timestep=" << timestep_seconds << " s\n";
    }

    std::size_t num_received() const { return tlm_target_.num_received(); }

private:
    RF_Bridge        bridge_;       // shared state between the two sub-modules
    RF_TLM_Target    tlm_target_;
    RF_TDF_Source    tdf_source_;
};

#endif // RF_ESTIMATOR_TLM_TDF_H