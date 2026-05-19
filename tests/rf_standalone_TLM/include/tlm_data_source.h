#ifndef TLM_DATA_SOURCE_H
#define TLM_DATA_SOURCE_H

/******************************************************************************
 * @file    tlm_data_source.h
 * @brief   TLM-2.0 initiator that streams the test set as a sequence of
 *          b_transport calls.
 *
 * Per-transaction layout
 * ----------------------
 *   payload->data_ptr    : pointer to a row of 11 float32 (= 44 bytes)
 *   payload->data_length : 44
 *   payload->command     : TLM_WRITE_COMMAND   (initiator pushes data)
 *   payload->address     : sample index (useful for debugging / VCD)
 *   payload->extension<GroundTruthExt> : optional ground truth in Watts
 *
 * Timing
 * ------
 * The initiator sleeps `period_seconds` between transactions, mimicking
 * the 10-min sampling rate of the Tetuan dataset (default 600 s).
 *
 * Lifecycle
 * ---------
 * Runs in an SC_THREAD. When the test set is exhausted it calls sc_stop()
 * to terminate the simulation cleanly.
 *
 * Memory
 * ------
 * One generic_payload + one GroundTruthExt are allocated per transaction
 * and freed after b_transport returns. The data buffer is owned by the
 * initiator (member feature_buf_) and re-used across calls — TLM allows
 * the target to read it during the call and forbids retaining the pointer
 * afterwards, so re-using the buffer is safe.
 *****************************************************************************/

#include "csv_loader.h"
#include "feature_vector.h"
#include "ground_truth_ext.h"

#include <systemc.h>
#include <tlm.h>
#include <tlm_utils/simple_initiator_socket.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>

class TLM_DataSource
    : public sc_core::sc_module
{
public:
    // Initiator socket — uses the standard 32-bit, 32-bit width.
    tlm_utils::simple_initiator_socket<TLM_DataSource> socket;

    // ------------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------------
    TLM_DataSource(sc_core::sc_module_name name,
                   std::vector<TestSample> samples,
                   double                  period_seconds)
      : sc_core::sc_module(name),
        socket("socket"),
        samples_(std::move(samples)),
        period_(period_seconds, sc_core::SC_SEC),
        feature_buf_(rfsim::kNumFeatures, 0.0f)
    {
        SC_HAS_PROCESS(TLM_DataSource);
        SC_THREAD(run);
    }

private:
    // ------------------------------------------------------------------------
    // Driver thread
    // ------------------------------------------------------------------------
    void run()
    {
        std::cout << "[TLM_DataSource] starting; "
                  << samples_.size() << " samples to push, period="
                  << period_ << "\n";

        for (std::size_t idx = 0; idx < samples_.size(); ++idx)
        {
            // Wait one period before each transaction (gives the target
            // simulation time to advance and predict).
            wait(period_);

            send_one(idx);
        }

        std::cout << "[TLM_DataSource] done — stopping simulation\n";
        sc_core::sc_stop();
    }

    // ------------------------------------------------------------------------
    // Build and dispatch a single TLM transaction.
    // ------------------------------------------------------------------------
    void send_one(std::size_t idx)
    {
        const TestSample& s = samples_[idx];

        // Pack 11 doubles into the float32 data buffer. We use float to keep
        // the byte count predictable and to match what an actual ADC / sensor
        // bus would do.
        for (std::size_t i = 0; i < rfsim::kNumFeatures && i < s.features.size(); ++i)
        {
            feature_buf_[i] = static_cast<float>(s.features[i]);
        }

        tlm::tlm_generic_payload trans;
        trans.set_command(tlm::TLM_WRITE_COMMAND);
        trans.set_address(static_cast<sc_dt::uint64>(idx));
        trans.set_data_ptr(reinterpret_cast<unsigned char*>(feature_buf_.data()));
        trans.set_data_length(static_cast<unsigned int>(
            feature_buf_.size() * sizeof(float)));
        trans.set_streaming_width(static_cast<unsigned int>(
            feature_buf_.size() * sizeof(float)));
        trans.set_byte_enable_ptr(nullptr);
        trans.set_dmi_allowed(false);
        trans.set_response_status(tlm::TLM_INCOMPLETE_RESPONSE);

        // Attach ground truth as an extension. set_extension takes ownership
        // and frees it when the payload goes out of scope (well, when its
        // extensions are explicitly released — we call free_all_extensions
        // before destruction).
        auto* gt = new rfsim::GroundTruthExt(s.ground_truth);
        trans.set_extension(gt);

        sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
        socket->b_transport(trans, delay);

        if (trans.get_response_status() != tlm::TLM_OK_RESPONSE)
        {
            std::cerr << "[TLM_DataSource] target rejected sample " << idx
                      << " (status=" << trans.get_response_string() << ")\n";
        }

        // Free any extensions that were attached to the payload.
        trans.free_all_extensions();
    }

    // ------------------------------------------------------------------------
    // State
    // ------------------------------------------------------------------------
    std::vector<TestSample>  samples_;
    sc_core::sc_time         period_;
    std::vector<float>       feature_buf_;   // re-used per transaction
};

#endif // TLM_DATA_SOURCE_H
