#ifndef LSTM_ONNX_PREDICTOR_H
#define LSTM_ONNX_PREDICTOR_H

/******************************************************************************
 * @file    lstm_onnx_predictor.h
 * @brief   Runtime wrapper around an ONNX-exported multi-task LSTM.
 *
 * Responsibilities
 * ----------------
 *  - Load the ONNX file via ONNX Runtime
 *  - Cache input/output tensor names
 *  - Apply per-feature StandardScaler normalisation on the raw window
 *  - Run inference (single sample at a time, batch size 1)
 *  - Denormalise the power-domain prediction (Δpower or absolute power)
 *  - Apply sigmoid + threshold to the status logit
 *
 * What this class does NOT do
 * ---------------------------
 * It does NOT reconstruct ABSOLUTE power from a Δpower prediction. That
 * step requires the most recent observed power sample, which is part of
 * the data stream owned by the estimator (LSTM_Estimator_TDF), not the
 * predictor. The predictor returns a power-domain delta in Watts and
 * lets the caller close the loop. This keeps the predictor stateless
 * across calls (apart from cached scaling buffers) and easy to unit-test.
 *
 * Design notes
 * ------------
 * Framework-agnostic: depends only on ONNX Runtime + the C++ stdlib.
 *
 * The ONNX graph produced by train_lstm.py has signature:
 *     input    "input"          float[batch, W, F]
 *     output 0 "dpower_out"     float[batch, 1]   (scaled Δpower in v2;
 *                                                  scaled absolute power
 *                                                  in v1 / "absolute_power"
 *                                                  models)
 *     output 1 "status_logit"   float[batch, 1]   (raw logit, sigmoid here)
 *
 * Both shapes use a dynamic batch axis; we always feed batch=1 because the
 * SystemC-AMS data path is one-window-per-tick.
 *
 * Output ORDER, not name, is what we rely on. Output 0 is power-domain
 * (Δ or absolute), output 1 is status. The model output IS the same
 * tensor either way — what changes between the two training modes is how
 * the caller interprets the denormalised value.
 *****************************************************************************/

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class LSTMOnnxPredictor
{
public:
    struct Config
    {
        std::string onnx_path;          // .../lstm_model.onnx
        std::string norm_mean_path;     // .../lstm_norm_mean.txt   (per-feature)
        std::string norm_std_path;      // .../lstm_norm_std.txt    (per-feature)
        double      target_mean = 0.0;  // power scaler mean
        double      target_std  = 1.0;  // power scaler std
        int         window_size = 32;   // must match training-time WINDOW_SIZE
        int         n_threads   = 1;    // ORT intra-op threads
    };

    struct Prediction
    {
        // Power-domain output of the model, denormalised to Watts.
        // Interpretation depends on the training mode (see Config::is_delta):
        //   - if is_delta=true  : this is Δpower in Watts; the caller adds
        //                         the most recently observed absolute power
        //                         to get an absolute-power prediction.
        //   - if is_delta=false : this is the absolute predicted power in W.
        // The predictor itself is agnostic; it just denormalises.
        double power_domain_W;
        double status_prob;      // sigmoid(logit) in [0,1]
        double status_class;     // 0.0 or 1.0 (>= 0.5 threshold)
    };

    /**
     * @brief Construct + load. Throws std::runtime_error on failure.
     *
     * Constructor-throws-on-failure is the right idiom: a predictor without
     * a loaded session is unusable; the user should never see a half-
     * initialised object.
     */
    explicit LSTMOnnxPredictor(const Config& cfg)
        : env_(ORT_LOGGING_LEVEL_WARNING, "lstm_predictor"),
          window_size_(cfg.window_size)
    {
        if (window_size_ <= 0)
            throw std::runtime_error("window_size must be > 0");

        // 1) Load scaler params
        feature_mean_ = read_vector(cfg.norm_mean_path);
        feature_std_  = read_vector(cfg.norm_std_path);

        if (feature_mean_.size() != feature_std_.size() ||
            feature_mean_.empty())
        {
            throw std::runtime_error(
                "Inconsistent or empty normalisation files");
        }
        num_features_ = static_cast<int>(feature_mean_.size());
        target_mean_  = cfg.target_mean;
        target_std_   = cfg.target_std;

        // Guard: zero std would blow up the division
        for (size_t i = 0; i < feature_std_.size(); ++i)
            if (feature_std_[i] == 0.0) feature_std_[i] = 1.0;
        if (target_std_ == 0.0) target_std_ = 1.0;

        // 2) Open ORT session
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(cfg.n_threads);
        opts.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        try
        {
            session_ = std::make_unique<Ort::Session>(
                env_, cfg.onnx_path.c_str(), opts);
        }
        catch (const Ort::Exception& e)
        {
            throw std::runtime_error(
                std::string("ORT failed to load model: ") + e.what());
        }

        // 3) Cache I/O names. AllocatedStringPtr's deleter is not default-
        //    constructible in ORT 1.20, so we copy out of the temporary
        //    immediately into std::string members.
        {
            Ort::AllocatorWithDefaultOptions alloc;
            in_name_str_ = session_->GetInputNameAllocated(0, alloc).get();

            const size_t n_out = session_->GetOutputCount();
            if (n_out != 2)
            {
                throw std::runtime_error(
                    "LSTM model must have exactly 2 outputs (power, status); got " +
                    std::to_string(n_out));
            }
            out0_name_str_ = session_->GetOutputNameAllocated(0, alloc).get();
            out1_name_str_ = session_->GetOutputNameAllocated(1, alloc).get();
        }
        in_name_   = in_name_str_  .c_str();
        out0_name_ = out0_name_str_.c_str();
        out1_name_ = out1_name_str_.c_str();

        // 4) Pre-size the scratch buffer that holds [1, W, F] flattened
        //    in row-major order.
        scaled_buf_.resize(static_cast<size_t>(window_size_) *
                           static_cast<size_t>(num_features_));

        std::cout << "[LSTMOnnxPredictor] loaded " << cfg.onnx_path << "\n"
                  << "  features in     : " << num_features_ << "\n"
                  << "  window size     : " << window_size_  << "\n"
                  << "  input  name     : " << in_name_      << "\n"
                  << "  output[0] name  : " << out0_name_    << " (power)\n"
                  << "  output[1] name  : " << out1_name_    << " (status logit)\n"
                  << "  target mean (P) : " << target_mean_  << "\n"
                  << "  target std  (P) : " << target_std_   << "\n";
    }

    int num_features() const { return num_features_; }
    int window_size () const { return window_size_;  }

    /**
     * @brief Predict next-step power and status from a window of raw samples.
     *
     * @param window  Window in row-major order, length W*F. Sample t at
     *                offset t*F; feature f at sample t at offset t*F + f.
     *                RAW (un-normalised) values; this method scales them.
     * @return prediction struct (power in Watts, status_prob, status_class)
     *
     * On size mismatch a warning is printed and the previous prediction
     * (or {0,0,0} on first call) is returned.
     */
    Prediction predict(const std::vector<double>& window)
    {
        const size_t expected = static_cast<size_t>(window_size_) *
                                static_cast<size_t>(num_features_);
        if (window.size() != expected)
        {
            std::cerr << "[LSTMOnnxPredictor] expected window of "
                      << expected << " values (W*F = "
                      << window_size_ << "*" << num_features_
                      << "), got " << window.size()
                      << " — returning last prediction\n";
            return last_;
        }

        // 1) Normalise into the float buffer (ORT expects float32).
        //    The same per-feature scaler is applied to every timestep.
        for (int t = 0; t < window_size_; ++t)
        {
            for (int f = 0; f < num_features_; ++f)
            {
                const size_t off = static_cast<size_t>(t) *
                                   static_cast<size_t>(num_features_) +
                                   static_cast<size_t>(f);
                scaled_buf_[off] = static_cast<float>(
                    (window[off] - feature_mean_[f]) / feature_std_[f]);
            }
        }

        // 2) Build input tensor [1, W, F]
        const std::array<int64_t, 3> shape{
            1,
            static_cast<int64_t>(window_size_),
            static_cast<int64_t>(num_features_)};
        auto mem = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem,
            scaled_buf_.data(),
            scaled_buf_.size(),
            shape.data(),
            shape.size());

        // 3) Run
        const char* in_names [] = { in_name_  };
        const char* out_names[] = { out0_name_, out1_name_ };

        try
        {
            auto outputs = session_->Run(
                Ort::RunOptions{nullptr},
                in_names,  &input_tensor, 1,
                out_names, 2);

            const float* p_data = outputs[0].GetTensorData<float>();
            const float* s_data = outputs[1].GetTensorData<float>();

            const double y_scaled = static_cast<double>(p_data[0]);
            // Denormalisation in the training-time target's units.
            // For delta-power models this is Δpower in Watts; for absolute-
            // power models this is the absolute prediction in Watts. The
            // predictor doesn't care which.
            const double power_domain_W = y_scaled * target_std_ + target_mean_;
            const double logit          = static_cast<double>(s_data[0]);
            const double prob           = sigmoid(logit);

            last_.power_domain_W = power_domain_W;
            last_.status_prob    = prob;
            last_.status_class   = (prob >= 0.5) ? 1.0 : 0.0;
            return last_;
        }
        catch (const Ort::Exception& e)
        {
            std::cerr << "[LSTMOnnxPredictor] inference error: "
                      << e.what() << "\n";
            return last_;
        }
    }

private:
    static std::vector<double> read_vector(const std::string& path)
    {
        std::ifstream f(path);
        if (!f.is_open())
            throw std::runtime_error("cannot open " + path);
        std::vector<double> out;
        double v;
        while (f >> v) out.push_back(v);
        return out;
    }

    static double sigmoid(double x)
    {
        // Numerically stable two-branch form
        if (x >= 0.0)
        {
            const double z = std::exp(-x);
            return 1.0 / (1.0 + z);
        }
        else
        {
            const double z = std::exp(x);
            return z / (1.0 + z);
        }
    }

    // ORT state
    Ort::Env                       env_;
    std::unique_ptr<Ort::Session>  session_;

    std::string                    in_name_str_;
    std::string                    out0_name_str_;
    std::string                    out1_name_str_;
    const char*                    in_name_   = nullptr;
    const char*                    out0_name_ = nullptr;
    const char*                    out1_name_ = nullptr;

    // Normalisation
    std::vector<double> feature_mean_;
    std::vector<double> feature_std_;
    double              target_mean_ = 0.0;
    double              target_std_  = 1.0;

    int                 num_features_ = 0;
    int                 window_size_  = 0;

    // Hot-path scratch buffer (avoid per-call allocation)
    std::vector<float>  scaled_buf_;
    Prediction          last_{0.0, 0.0, 0.0};
};

#endif // LSTM_ONNX_PREDICTOR_H