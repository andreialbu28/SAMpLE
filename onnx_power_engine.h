#ifndef ONNX_POWER_ENGINE_H
#define ONNX_POWER_ENGINE_H

/******************************************************************************
 * @file    onnx_power_engine.h
 * @brief   LSTM-based power predictor backed by ONNX Runtime.
 *
 * Architecture overview
 * ---------------------
 * An LSTM is trained offline in PyTorch (see train_lstm.py) on the DVCOn
 * CSV and exported to ONNX.  At runtime the engine keeps a sliding window
 * of the last `seq_len` (state_id, power) pairs and runs a single ONNX
 * forward pass on every TDF tick to produce a scalar power prediction.
 *
 * Model inputs  (shapes match the exported ONNX)
 * -----------------------------------------------
 *   state_ids   int64  [1, seq_len]   – integer state indices
 *   powers      float  [1, seq_len]   – observed power values (W), z-scored
 *
 * Model output
 * ------------
 *   pred_power  float  [1]            – predicted power for the NEXT step,
 *                                       in the original (W) scale (the model
 *                                       internally un-z-scores its output)
 *
 * Fallback
 * --------
 * Until the sliding window has been filled for the first time the engine
 * returns the per-state exponential moving average so the TDF sink always
 * receives a finite value.
 *
 * Dependencies
 * ------------
 *   onnxruntime >= 1.17  (header-only API via onnxruntime_cxx_api.h)
 *   Link: -lonnxruntime
 *
 * Usage in sc_main
 * ----------------
 *   ONNXPowerEngine::Config cfg;
 *   cfg.model_path = "power_lstm.onnx";
 *   cfg.seq_len    = 16;
 *   cfg.power_mean = 1.035f;   // from training set statistics
 *   cfg.power_std  = 0.070f;
 *   auto engine = std::make_unique<ONNXPowerEngine>(state_names, cfg);
 *   // pass to HMM_Estimator_TDF as unique_ptr<IPowerEngine>
 *****************************************************************************/

#include "power_engine_base.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct ONNXPowerConfig
{
    std::string model_path  = "power_lstm.onnx";
    int         seq_len     = 16;     // look-back window fed to the LSTM
    float       power_mean  = 1.035f; // training-set mean used for z-scoring
    float       power_std   = 0.070f; // training-set std
    double      ema_alpha   = 0.05;   // EMA decay for the warm-up fallback
};

class ONNXPowerEngine : public IPowerEngine
{
public:
    using Config = ONNXPowerConfig;

    ONNXPowerEngine(const std::vector<std::string>& state_names,
                    Config cfg = Config())
        : cfg_         (cfg),
          env_         (ORT_LOGGING_LEVEL_WARNING, "onnx_power"),
          session_     (env_, cfg.model_path.c_str(), make_session_opts()),
          mem_info_    (Ort::MemoryInfo::CreateCpu(
                            OrtAllocatorType::OrtArenaAllocator,
                            OrtMemType::OrtMemTypeDefault))
    {
        // Build state → integer index map
        for (int i = 0; i < static_cast<int>(state_names.size()); ++i)
            state_index_[state_names[i]] = i;

        n_states_ = static_cast<int>(state_names.size());

        // Pre-fill sliding window with zeros (state 0, power = mean)
        state_buf_.assign(cfg_.seq_len, 0);
        power_buf_.assign(cfg_.seq_len, cfg_.power_mean);

        std::cout << "[ONNXPowerEngine] loaded " << cfg_.model_path
                  << "  seq_len=" << cfg_.seq_len
                  << "  states=" << n_states_ << "\n";
    }

    // -------------------------------------------------------------------------
    // IPowerEngine interface
    // -------------------------------------------------------------------------

    /**
     * Run one LSTM forward pass and return the predicted next-step power.
     * Called BEFORE push_sample so the model predicts without seeing truth.
     */
    double predict(const std::string& state) override
    {
        // Fall back to EMA until we have at least seq_len real observations
        if (real_samples_ < cfg_.seq_len)
        {
            auto it = ema_.find(state);
            return (it != ema_.end()) ? it->second : cfg_.power_mean;
        }

        // ---- Build input tensors ----
        // state_ids: [1, seq_len]  int64
        // powers:    [1, seq_len]  float (z-scored)
        std::vector<int64_t> ids (state_buf_.begin(), state_buf_.end());
        std::vector<float>   pwr (cfg_.seq_len);
        for (int i = 0; i < cfg_.seq_len; ++i)
            pwr[i] = (power_buf_[i] - cfg_.power_mean) / cfg_.power_std;

        const std::array<int64_t,2> shape2d = { 1, cfg_.seq_len };
        const std::array<int64_t,1> shape1d = { 1 };

        Ort::Value t_ids = Ort::Value::CreateTensor<int64_t>(
            mem_info_, ids.data(), ids.size(),
            shape2d.data(), shape2d.size());

        Ort::Value t_pwr = Ort::Value::CreateTensor<float>(
            mem_info_, pwr.data(), pwr.size(),
            shape2d.data(), shape2d.size());

        // ---- Run inference ----
        std::array<const char*, 2> in_names  = { "state_ids", "powers" };
        std::array<const char*, 1> out_names = { "pred_power" };

        std::vector<Ort::Value> inputs;
        inputs.push_back(std::move(t_ids));
        inputs.push_back(std::move(t_pwr));

        auto outputs = session_.Run(
            Ort::RunOptions{ nullptr },
            in_names.data(),  inputs.data(),  inputs.size(),
            out_names.data(), out_names.size());

        // pred_power is already in W (model un-z-scores internally)
        const float raw = outputs[0].GetTensorData<float>()[0];
        last_pred_ = static_cast<double>(raw);
        return last_pred_;
    }

    /**
     * Slide the window forward and update the per-state EMA.
     */
    void push_sample(const std::string& state, double power) override
    {
        const int sid = state_index(state);

        // Shift sliding window
        state_buf_.pop_front();
        power_buf_.pop_front();
        state_buf_.push_back(sid);
        power_buf_.push_back(static_cast<float>(power));

        // Update EMA for warm-up fallback
        auto& v = ema_[state];
        if (real_samples_ == 0) v = power;
        else v = cfg_.ema_alpha * power + (1.0 - cfg_.ema_alpha) * v;

        ++real_samples_;
    }

    /**
     * No-op: the ONNX model is static.  Returns false unconditionally.
     * To support online fine-tuning you would export a new .onnx here.
     */
    bool retrain_if_due() override { return false; }

    /**
     * The LSTM has no explicit transition matrix so we return the current
     * state (i.e. predict "stay").  A second ONNX model trained for state
     * classification could replace this stub.
     */
    std::string predict_next_state(const std::string& current) const override
    {
        return current;
    }

    int retrain_count() const override { return 0; }

    // Diagnostics
    int    real_samples()    const { return real_samples_; }
    double last_prediction() const { return last_pred_; }

private:
    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    static Ort::SessionOptions make_session_opts()
    {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);   // deterministic for TDF tick-by-tick
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        return opts;
    }

    int state_index(const std::string& s) const
    {
        auto it = state_index_.find(s);
        if (it != state_index_.end()) return it->second;
        // Unknown state at runtime: map to 0 (shouldn't happen if training
        // and inference share the same state_names vector)
        std::cerr << "[ONNXPowerEngine] unknown state at runtime: " << s
                  << " — mapped to 0\n";
        return 0;
    }

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------
    Config cfg_;
    int    n_states_;

    // ONNX Runtime objects (construction order matters)
    Ort::Env         env_;
    Ort::Session     session_;
    Ort::MemoryInfo  mem_info_;

    // Sliding window (deque gives O(1) push_back / pop_front)
    std::deque<int64_t> state_buf_;
    std::deque<float>   power_buf_;

    // Per-state EMA for the warm-up fallback
    std::map<std::string, double> ema_;

    std::map<std::string, int> state_index_;
    int    real_samples_ = 0;
    double last_pred_    = 0.0;
};

#endif // ONNX_POWER_ENGINE_H