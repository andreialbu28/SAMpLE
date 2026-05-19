#ifndef AMS_DATA_SOURCE_H
#define AMS_DATA_SOURCE_H

/******************************************************************************
 * @file    ams_data_source.h
 * @brief   Pure SystemC-AMS data source: streams the test set onto TDF
 *          signals, one sample per processing() tick.
 *
 * Replaces the former TLM_DataSource: no TLM payload, no extension, no
 * b_transport. The whole pipeline is now a single TDF cluster:
 *
 *      [AMS_DataSource]    sca_out<FeatureVector>  features_out
 *                          sca_out<double>         ground_truth_out
 *                          sca_out<bool>           valid_out
 *           |
 *           v
 *      [RF_Estimator_TDF]  reads the three signals, runs ONNX, writes
 *                          prediction / ground_truth / abs_error / ready
 *           |
 *           v
 *      [Sink_TDF]          logs CSV, prints MAE / RMSE / R^2
 *
 * Why FeatureVector and not std::vector<double>?
 * ----------------------------------------------
 * SystemC-AMS instantiates a tracing helper for every sca_signal<T>
 * which calls `ostr << value`. There is no std::operator<< for vectors,
 * and adding one in namespace std is UB. FeatureVector is a fixed-size
 * struct in our own namespace with an ADL-visible operator<<, so the
 * tracing helper compiles cleanly. See feature_vector.h for the full
 * rationale.
 *
 * Lifecycle
 * ---------
 * On every TDF tick the module reads the next sample. When the test set
 * is exhausted it keeps writing the last sample with valid=false (so the
 * sink's "repeated" detection works) and calls sc_stop() to terminate
 * the simulation cleanly.
 *****************************************************************************/

#include "csv_loader.h"
#include "feature_vector.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <utility>
#include <vector>

SCA_TDF_MODULE(AMS_DataSource)
{
public:
    sca_tdf::sca_out<rfsim::FeatureVector> features_out;
    sca_tdf::sca_out<double>               ground_truth_out;
    sca_tdf::sca_out<bool>                 valid_out;

    AMS_DataSource(sc_core::sc_module_name name,
                   std::vector<TestSample> samples,
                   double                  timestep_seconds)
      : sca_module(name),
        features_out    ("features_out"),
        ground_truth_out("ground_truth_out"),
        valid_out       ("valid_out"),
        samples_(std::move(samples)),
        ts_(timestep_seconds)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        // SystemC-AMS LRM 4.1.1.5.16: TDF output ports may only be
        // written from inside processing(). Any port priming has to
        // happen on the very first processing() call instead.
        std::cout << "[AMS_DataSource] starting; "
                  << samples_.size() << " samples, timestep="
                  << ts_ << " s\n";
    }

    void processing() override
    {
        if (idx_ >= samples_.size())
        {
            // Past the end: keep the last value, flag invalid, and stop.
            // We write the *last* sample (not zeros) so any downstream
            // "repeated tick" detection still classifies post-end ticks
            // consistently with mid-stream repeats.
            valid_out.write(false);

            if (!stopped_)
            {
                std::cout << "[AMS_DataSource] all " << samples_.size()
                          << " samples sent — stopping simulation\n";
                stopped_ = true;
                sc_core::sc_stop();
            }
            return;
        }

        const TestSample& s = samples_[idx_];

        // Pack the sample into a FeatureVector. CSVLoader gives us the
        // doubles in the order requested via FEATURE_COLS, so direct copy
        // by index is correct.
        rfsim::FeatureVector fv{};
        const std::size_t n = std::min(s.features.size(), rfsim::kNumFeatures);
        for (std::size_t i = 0; i < n; ++i)
            fv[i] = s.features[i];

        features_out    .write(fv);
        ground_truth_out.write(s.ground_truth);
        valid_out       .write(true);

        ++idx_;
    }

    std::size_t num_sent() const { return idx_; }

private:
    std::vector<TestSample> samples_;
    double                  ts_;
    std::size_t             idx_     = 0;
    bool                    stopped_ = false;
};

#endif // AMS_DATA_SOURCE_H