#ifndef SAMPLE_TDF_CSV_SOURCE_H
#define SAMPLE_TDF_CSV_SOURCE_H

/**
 * @file  csv_source.h
 * @brief TDF source replaying a dataset, one row per activation.
 *
 * Writes the feature vector and the ground truth of each row. After the last
 * row it can keep running for `forecast.horizon_steps` activations without
 * ground truth (NaN). Mode "seasonal_replay" cycles over the inputs of the
 * last `replay_lag` rows (one week by default), so the exogenous features keep
 * their seasonality for any horizon; mode "hold_last" repeats the last row.
 * The simulation is stopped with sc_stop() on the last activation, after all
 * modules of the cluster have processed it.
 */

#include "../core/config.h"
#include "../core/csv.h"
#include "../core/feature_vector.h"

#include <systemc-ams.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sample {

class CsvSource : public sca_tdf::sca_module
{
public:
    sca_tdf::sca_out<FeatureVector> features;
    sca_tdf::sca_out<double>        ground_truth;

    CsvSource(sc_core::sc_module_name nm, std::vector<Sample> rows, double period_sec,
              ForecastConfig forecast = ForecastConfig(), bool stop_at_end = true)
        : sca_tdf::sca_module(nm), features("features"), ground_truth("ground_truth"),
          rows_(std::move(rows)), period_(period_sec), fc_(std::move(forecast)), stop_(stop_at_end)
    {
        if (rows_.empty()) throw std::runtime_error(std::string(name()) + ": no rows to stream");
        if (period_ <= 0.0) throw std::runtime_error(std::string(name()) + ": period_sec must be > 0");
        if (fc_.replay_lag <= 0) fc_.replay_lag = static_cast<int>(7.0 * 86400.0 / period_ + 0.5);
    }

    /** Build from the `dataset` and `simulation` sections of a config. */
    CsvSource(sc_core::sc_module_name nm, const Config& cfg)
        : CsvSource(nm, CsvReader::load(cfg.dataset.csv_path, cfg.feature_names(),
                                        cfg.dataset.target_col, cfg.simulation.max_samples),
                    cfg.simulation.period_sec, cfg.simulation.forecast)
    {}

    std::size_t rows()      const { return rows_.size(); }
    std::size_t streamed()  const { return idx_; }
    std::size_t forecasts() const { return fc_idx_; }

protected:
    void set_attributes() override { set_timestep(period_, sc_core::SC_SEC); }

    void processing() override
    {
        const std::size_t N = rows_.size();
        if (idx_ < N) {
            features.write(FeatureVector(rows_[idx_].features));
            ground_truth.write(rows_[idx_].target);
            ++idx_;
        } else {
            const std::size_t lag = std::min(N, static_cast<std::size_t>(fc_.replay_lag));
            const std::size_t src = fc_.mode == "seasonal_replay"
                                        ? N - lag + fc_idx_ % lag    // cycle over the last `lag` rows
                                        : N - 1;
            features.write(FeatureVector(rows_[src].features));
            ground_truth.write(std::numeric_limits<double>::quiet_NaN());
            ++fc_idx_;
        }
        const bool done = idx_ == N && fc_idx_ >= static_cast<std::size_t>(std::max(0, fc_.horizon_steps));
        if (done && stop_ && !stopped_) {
            stopped_ = true;
            sc_core::sc_stop();
        }
    }

private:
    std::vector<Sample> rows_;
    double              period_;
    ForecastConfig      fc_;
    bool                stop_;
    std::size_t         idx_ = 0, fc_idx_ = 0;
    bool                stopped_ = false;
};

} // namespace sample

#endif // SAMPLE_TDF_CSV_SOURCE_H
