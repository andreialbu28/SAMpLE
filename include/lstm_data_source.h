#ifndef LSTM_DATA_SOURCE_H
#define LSTM_DATA_SOURCE_H

/******************************************************************************
 * @file    lstm_data_source.h
 * @brief   TDF data source for the LSTM pipeline.
 *
 * Mirrors AMS_DataSource exactly, but uses LSTMFeatureVector on the
 * features_out port. Window accumulation (SEQ_LEN = 24) is handled
 * entirely inside ONNXLSTMPredictor, not here.
 *****************************************************************************/

#include "csv_loader.h"
#include "lstm_feature_vector.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <utility>
#include <vector>

SCA_TDF_MODULE(LSTM_DataSource)
{
public:
    sca_tdf::sca_out<lstmsim::LSTMFeatureVector> features_out;
    sca_tdf::sca_out<double>                     ground_truth_out;
    sca_tdf::sca_out<bool>                       valid_out;

    LSTM_DataSource(sc_core::sc_module_name name,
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
        std::cout << "[LSTM_DataSource] starting; "
                  << samples_.size() << " samples, timestep="
                  << ts_ << " s\n";
    }

    void processing() override
    {
        if (idx_ >= samples_.size())
        {
            valid_out.write(false);
            if (!stopped_)
            {
                std::cout << "[LSTM_DataSource] all " << samples_.size()
                          << " samples sent — stopping simulation\n";
                stopped_ = true;
                sc_core::sc_stop();
            }
            return;
        }

        const TestSample& s = samples_[idx_];

        lstmsim::LSTMFeatureVector fv{};
        const std::size_t n =
            std::min(s.features.size(), lstmsim::kNumFeatures);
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

#endif // LSTM_DATA_SOURCE_H