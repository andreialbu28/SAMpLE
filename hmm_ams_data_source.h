#ifndef HMM_AMS_DATA_SOURCE_H
#define HMM_AMS_DATA_SOURCE_H

/******************************************************************************
 * @file    hmm_ams_data_source.h
 * @brief   SystemC-AMS TDF data source for the HMM online-learning pipeline.
 *
 * Mirrors AMS_DataSource from the RF pipeline, but carries
 *   (status_string, power_W)
 * instead of a FeatureVector.  The string is encoded as an integer index
 * on the TDF bus and decoded in the estimator module — TDF signals must
 * be numeric types.
 *
 * Encoding: state_id is the row index into the state_names vector that is
 * shared between source and estimator at construction time.  A value of -1
 * signals "no data" (post-stream padding).
 *
 * Lifecycle
 * ---------
 * Same as AMS_DataSource: when the dataset is exhausted we write
 * valid=false for one more tick so downstream modules can detect
 * end-of-stream, then call sc_stop().
 *****************************************************************************/

#include <systemc-ams.h>
#include "systemc.h"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

struct HMMSample
{
    std::string state;   // e.g. "Available"
    double      power;   // watts
};

SCA_TDF_MODULE(HMM_AMS_DataSource)
{
public:
    sca_tdf::sca_out<int>    state_id_out;   // index into shared state_names
    sca_tdf::sca_out<double> power_out;      // raw power observation
    sca_tdf::sca_out<bool>   valid_out;

    HMM_AMS_DataSource(sc_core::sc_module_name        name,
                       std::vector<HMMSample>         samples,
                       const std::vector<std::string>& state_names,
                       double                          timestep_sec)
        : sca_module      (name),
          state_id_out    ("state_id_out"),
          power_out       ("power_out"),
          valid_out       ("valid_out"),
          samples_        (std::move(samples)),
          ts_             (timestep_sec)
    {
        // Build lookup from state name → integer id
        for (std::size_t i = 0; i < state_names.size(); ++i)
            name_to_id_[state_names[i]] = static_cast<int>(i);
    }

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[HMM_AMS_DataSource] " << samples_.size()
                  << " samples, timestep=" << ts_ << " s\n";
    }

    void processing() override
    {
        if (idx_ >= samples_.size())
        {
            valid_out   .write(false);
            state_id_out.write(-1);
            power_out   .write(0.0);
            if (!stopped_)
            {
                std::cout << "[HMM_AMS_DataSource] all " << samples_.size()
                          << " samples sent — stopping simulation\n";
                stopped_ = true;
                sc_core::sc_stop();
            }
            return;
        }

        const HMMSample& s = samples_[idx_];

        int id = -1;
        auto it = name_to_id_.find(s.state);
        if (it != name_to_id_.end()) id = it->second;

        state_id_out.write(id);
        power_out   .write(s.power);
        valid_out   .write(true);

        ++idx_;
    }

    std::size_t num_sent() const { return idx_; }

private:
    std::vector<HMMSample>        samples_;
    std::map<std::string, int>    name_to_id_;
    double                        ts_;
    std::size_t                   idx_     = 0;
    bool                          stopped_ = false;
};

#endif // HMM_AMS_DATA_SOURCE_H