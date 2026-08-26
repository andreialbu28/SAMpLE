#ifndef AMS_DATA_SOURCE_H
#define AMS_DATA_SOURCE_H

#include "csv_loader.h"
#include "feature_vector.h"
#include "online_config.h"

#include <systemc-ams.h>
#include <systemc.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

SCA_TDF_MODULE(AMS_DataSource)
{
public:
    sca_tdf::sca_out<rfsim::FeatureVector> features_out;
    sca_tdf::sca_out<double>               ground_truth_out;
    sca_tdf::sca_out<bool>                 valid_out;
    sca_tdf::sca_out<bool>                 is_forecast_out;   // NEW

    AMS_DataSource(sc_core::sc_module_name name,
                   std::vector<TestSample> samples,
                   double                  timestep_seconds,
                   ForecastCfg             fc = ForecastCfg{})
      : features_out("features_out"),
        ground_truth_out("ground_truth_out"),
        valid_out("valid_out"),
        is_forecast_out("is_forecast_out"),
        samples_(std::move(samples)),
        ts_(timestep_seconds),
        fc_(fc)
    {}

    void set_attributes() override {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override {
        std::cout << "[AMS_DataSource] " << samples_.size() << " test samples";
        if (fc_.enabled)
            std::cout << " + " << fc_.horizon_steps << " forecast steps"
                      << " (mode=" << fc_.feature_mode << ")";
        std::cout << ", timestep=" << ts_ << " s\n";
    }

    void processing() override {
        const std::size_t N = samples_.size();

        // ── Phase 1: real test set ───────────────────────────────────────
        if (idx_ < N) {
            const TestSample& s = samples_[idx_];
            features_out    .write(pack(s.features));
            ground_truth_out.write(s.ground_truth);
            valid_out       .write(true);
            is_forecast_out .write(false);
            ++idx_;
            return;
        }

        // ── Phase 2: forecast horizon ────────────────────────────────────
        if (fc_.enabled &&
            fc_idx_ < static_cast<std::size_t>(fc_.horizon_steps)) {
            features_out    .write(synth_features(fc_idx_));
            ground_truth_out.write(std::nan(""));   // no ground truth ahead
            valid_out       .write(true);
            is_forecast_out .write(true);
            ++fc_idx_;
            return;
        }

        // ── Done ─────────────────────────────────────────────────────────
        features_out    .write(pack(samples_.back().features));
        ground_truth_out.write(std::nan(""));
        valid_out       .write(false);
        is_forecast_out .write(false);
        if (!stopped_) {
            std::cout << "[AMS_DataSource] streamed " << idx_
                      << " test + " << fc_idx_ << " forecast — stopping\n";
            stopped_ = true;
            sc_core::sc_stop();
        }
    }

    std::size_t num_sent()     const { return idx_;    }
    std::size_t num_forecast() const { return fc_idx_; }

private:
    rfsim::FeatureVector pack(const std::vector<double>& f) const {
        rfsim::FeatureVector fv{};
        const std::size_t n = std::min(f.size(), rfsim::kNumFeatures);
        for (std::size_t i = 0; i < n; ++i) fv[i] = f[i];
        return fv;
    }

    // Seasonal-naive replay of exogenous inputs one week back.
    rfsim::FeatureVector synth_features(std::size_t j) const {
        const long N   = static_cast<long>(samples_.size());
        const long src = N + static_cast<long>(j) - fc_.weekly_lag;
        if (fc_.feature_mode == "seasonal_replay" && src >= 0 && src < N)
            return pack(samples_[static_cast<std::size_t>(src)].features);
        return pack(samples_.back().features);   // hold-last fallback
    }

    std::vector<TestSample> samples_;
    double                  ts_;
    ForecastCfg             fc_;
    std::size_t             idx_     = 0;
    std::size_t             fc_idx_  = 0;
    bool                    stopped_ = false;
};

#endif // AMS_DATA_SOURCE_H