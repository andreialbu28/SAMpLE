#ifndef AMS_DATA_SOURCE_H
#define AMS_DATA_SOURCE_H

/******************************************************************************
 * @file    ams_data_source.h
 * @brief   Pure SystemC-AMS data source: streams the test set onto TDF
 *          signals, one sample per processing() tick.
 *
 * Pipeline (no TLM, single TDF cluster):
 *
 *      [AMS_DataSource]    sca_out<FeatureVector> features_out
 *                          sca_out<double>        truth_power_out
 *                          sca_out<double>        truth_status_out
 *                          sca_out<bool>          valid_out
 *           |
 *           v
 *      [LSTM_Estimator_TDF]  reads the four signals, accumulates a window,
 *                            runs ONNX, writes power / status predictions
 *                            and ready flag
 *           |
 *           v
 *      [Sink_TDF]          logs CSV, prints power MAE / RMSE / R^2 +
 *                          status accuracy / F1
 *
 * Lifecycle
 * ---------
 * On every TDF tick the module reads the next sample. When the test set
 * is exhausted it keeps writing the last sample with valid=false (so the
 * sink's "repeated" detection works) and calls sc_stop() to terminate
 * the simulation cleanly.
 *
 * Note on ground-truth alignment:
 * The estimator predicts sample N+1 from the window ending at sample N.
 * The data source does NOT do that alignment — it just streams every row
 * faithfully. The estimator handles the one-step shift internally by
 * comparing the prediction it produced at tick T to the truth it reads
 * at tick T+1. This matches a real-world streaming inference setup.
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
    sca_tdf::sca_out<double>               truth_power_out;
    sca_tdf::sca_out<double>               truth_status_out;
    sca_tdf::sca_out<bool>                 valid_out;

    AMS_DataSource(sc_core::sc_module_name name,
                   std::vector<TestSample> samples,
                   double                  timestep_seconds)
      : sca_module(name),
        features_out    ("features_out"),
        truth_power_out ("truth_power_out"),
        truth_status_out("truth_status_out"),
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
            // Past the end: keep last value, flag invalid, then stop.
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

        // Pack the sample into a FeatureVector.
        rfsim::FeatureVector fv{};
        const std::size_t n = std::min(s.features.size(), rfsim::kNumFeatures);
        for (std::size_t i = 0; i < n; ++i)
            fv[i] = s.features[i];

        features_out    .write(fv);
        truth_power_out .write(s.truth_power);
        truth_status_out.write(s.truth_status);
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