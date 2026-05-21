#ifndef AMS_DATA_SOURCE_H
#define AMS_DATA_SOURCE_H

/******************************************************************************
 * @file    ams_data_source.h
 * @brief   Dataset-agnostic TDF data source.
 *
 * Changes from the original:
 *   - Uses mlsim::FeatureVector (runtime-sized) instead of rfsim::FeatureVector
 *   - n_features passed at construction; no compile-time constant
 *   - [V-SRC-1] Tick-rate consistency check in end_of_simulation():
 *               verifies total_ticks == samples.size() + 1 (the stop tick).
 *               Mismatches indicate a TDF scheduling bug.
 *   - [V-SRC-2] Feature vector size check per tick (debug builds):
 *               warns if sample.features.size() != n_features_
 ******************************************************************************/

#include "csv_loader.h"
#include "feature_vector.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cstddef>
#include <iostream>
#include <utility>
#include <vector>

namespace mlsim
{

SCA_TDF_MODULE(AMS_DataSource)
{
public:
    sca_tdf::sca_out<mlsim::FeatureVector> features_out;
    sca_tdf::sca_out<double>               ground_truth_out;
    sca_tdf::sca_out<bool>                 valid_out;

    AMS_DataSource(sc_core::sc_module_name name,
                   std::vector<TestSample> samples,
                   std::size_t             n_features,
                   double                  timestep_seconds)
      : sca_module(name),
        features_out    ("features_out"),
        ground_truth_out("ground_truth_out"),
        valid_out       ("valid_out"),
        samples_   (std::move(samples)),
        n_features_(n_features),
        ts_        (timestep_seconds)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[AMS_DataSource] " << samples_.size()
                  << " samples, n_features=" << n_features_
                  << ", timestep=" << ts_ << " s\n";

        // Pre-allocate the sentinel FeatureVector (all-zero, size n_features)
        // written on post-end ticks so the sink can detect "repeated" correctly.
        sentinel_fv_ = mlsim::FeatureVector(n_features_);
    }

    void processing() override
    {
        ++total_ticks_;

        if (idx_ >= samples_.size())
        {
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

        // [V-SRC-2] Size check (warn once per mismatch)
        if (s.features.size() != n_features_)
        {
            if (!size_warn_printed_)
            {
                std::cerr << "[AMS_DataSource] [V-SRC-2] ⚠ sample " << idx_
                          << " has " << s.features.size()
                          << " features, expected " << n_features_
                          << " — check CSV vs feature names list\n";
                size_warn_printed_ = true;
            }
        }

        // Pack into runtime-sized FeatureVector
        mlsim::FeatureVector fv(n_features_);
        const std::size_t n = std::min(s.features.size(), n_features_);
        for (std::size_t i = 0; i < n; ++i)
            fv[i] = s.features[i];

        features_out    .write(fv);
        ground_truth_out.write(s.ground_truth);
        valid_out       .write(true);

        ++idx_;
    }

    void end_of_simulation() override
    {
        // [V-SRC-1] Tick-rate consistency check
        // Expected: one tick per sample + one final stop tick
        const std::size_t expected = samples_.size() + 1;
        if (total_ticks_ != expected)
        {
            std::cerr << "[AMS_DataSource] [V-SRC-1] ⚠ tick mismatch: "
                      << "expected " << expected << " ticks, "
                      << "got " << total_ticks_
                      << " — possible TDF scheduling issue\n";
        }
        else
        {
            std::cout << "[AMS_DataSource] [V-SRC-1] tick count OK: "
                      << total_ticks_ << " ticks for "
                      << samples_.size() << " samples\n";
        }
    }

    std::size_t num_sent()    const noexcept { return idx_; }
    std::size_t total_ticks() const noexcept { return total_ticks_; }

private:
    std::vector<TestSample>  samples_;
    std::size_t              n_features_;
    double                   ts_;

    mlsim::FeatureVector     sentinel_fv_;

    std::size_t idx_               = 0;
    std::size_t total_ticks_       = 0;
    bool        stopped_           = false;
    bool        size_warn_printed_ = false;
};

} // namespace mlsim

#endif // AMS_DATA_SOURCE_H