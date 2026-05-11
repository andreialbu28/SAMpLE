#ifndef HMM_ESTIMATOR_TDF_H
#define HMM_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    hmm_estimator_tdf.h
 * @brief   Online HMM estimator as a single SystemC-AMS TDF module.
 *
 * Mirrors RF_Estimator_TDF but uses the sliding-window online Baum-Welch
 * engine instead of a static ONNX model.
 *
 * On every valid TDF tick the module does three things (in order):
 *   1. PREDICT  – call hmm.predict(current_state) → estimated_power
 *   2. PUSH     – call hmm.push_sample(current_state, observed_power)
 *   3. RETRAIN  – call hmm.retrain_if_due()  (no-op most ticks)
 *
 * Predict-before-push is intentional: it keeps the semantics of a
 * genuine online predictor that must commit its guess before seeing
 * the ground truth, just like the RF estimator must commit before it
 * is retrained.
 *
 * Outputs
 * -------
 *   predicted_power_out   – HMM estimate (W)
 *   observed_power_out    – pass-through of the raw measurement (W)
 *   abs_error_out         – |predicted – observed| (W)
 *   next_state_id_out     – argmax(A[current]) = most-likely next state id
 *   retrained_out         – true on the tick a Baum-Welch pass fired
 *   ready_out             – true when a fresh (non-padding) sample was processed
 *****************************************************************************/

#include "hmm_online_engine.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

SCA_TDF_MODULE(HMM_Estimator_TDF)
{
public:
    // ---- inputs (from HMM_AMS_DataSource) -----------------------------------
    sca_tdf::sca_in<int>    state_id_in;
    sca_tdf::sca_in<double> power_in;
    sca_tdf::sca_in<bool>   valid_in;

    // ---- outputs (to HMM_Sink_TDF) ------------------------------------------
    sca_tdf::sca_out<double> predicted_power_out;
    sca_tdf::sca_out<double> observed_power_out;
    sca_tdf::sca_out<double> abs_error_out;
    sca_tdf::sca_out<int>    next_state_id_out;
    sca_tdf::sca_out<bool>   retrained_out;
    sca_tdf::sca_out<bool>   ready_out;

    HMM_Estimator_TDF(sc_core::sc_module_name          name,
                      std::unique_ptr<HMMOnlineEngine>  engine,
                      const std::vector<std::string>&   state_names,
                      double                            timestep_sec)
        : sca_module          (name),
          state_id_in         ("state_id_in"),
          power_in            ("power_in"),
          valid_in            ("valid_in"),
          predicted_power_out ("predicted_power_out"),
          observed_power_out  ("observed_power_out"),
          abs_error_out       ("abs_error_out"),
          next_state_id_out   ("next_state_id_out"),
          retrained_out       ("retrained_out"),
          ready_out           ("ready_out"),
          engine_             (std::move(engine)),
          state_names_        (state_names),
          ts_                 (timestep_sec)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[HMM_Estimator_TDF] online HMM estimator active, "
                  << "timestep=" << ts_ << " s, "
                  << state_names_.size() << " known states\n";
    }

    void processing() override
    {
        const int    sid   = state_id_in.read();
        const double power = power_in   .read();
        const bool   valid = valid_in   .read();

        if (!valid || sid < 0 || sid >= static_cast<int>(state_names_.size()))
        {
            // Padding tick: replay last outputs, mark not ready
            predicted_power_out.write(last_pred_);
            observed_power_out .write(last_obs_);
            abs_error_out      .write(last_err_);
            next_state_id_out  .write(last_next_sid_);
            retrained_out      .write(false);
            ready_out          .write(false);
            return;
        }

        const std::string& state = state_names_[sid];

        // 1. PREDICT (commit before seeing truth)
        const double pred = engine_->predict(state);

        // 2. PUSH ground truth
        engine_->push_sample(state, power);

        // 3. RETRAIN if window is full enough
        const bool retrained = engine_->retrain_if_due();

        // 4. Next-state prediction
        const std::string next_state = engine_->predict_next_state(state);
        int next_sid = sid; // default: stay
        for (int i = 0; i < static_cast<int>(state_names_.size()); ++i)
            if (state_names_[i] == next_state) { next_sid = i; break; }

        const double err = std::abs(pred - power);

        last_pred_     = pred;
        last_obs_      = power;
        last_err_      = err;
        last_next_sid_ = next_sid;

        predicted_power_out.write(pred);
        observed_power_out .write(power);
        abs_error_out      .write(err);
        next_state_id_out  .write(next_sid);
        retrained_out      .write(retrained);
        ready_out          .write(true);

        ++num_processed_;
    }

    std::size_t num_processed()  const { return num_processed_; }
    int         retrain_count()  const { return engine_ ? engine_->retrain_count() : 0; }

private:
    std::unique_ptr<HMMOnlineEngine> engine_;
    std::vector<std::string>         state_names_;
    double                           ts_;

    // Replayed on invalid ticks
    double last_pred_     = 0.0;
    double last_obs_      = 0.0;
    double last_err_      = 0.0;
    int    last_next_sid_ = 0;

    std::size_t num_processed_ = 0;
};

#endif // HMM_ESTIMATOR_TDF_H