#ifndef ONNX_PREDICTOR_H
#define ONNX_PREDICTOR_H

/******************************************************************************
 * @file    onnx_predictor.h
 * @brief   Model-agnostic ONNX Runtime wrapper.
 *
 * Replaces onnx_rf_predictor.h — identical logic, three additions:
 *
 *   [V-ONNX-1] Input shape check after session load:
 *               verifies that the ONNX model expects exactly n_features
 *               inputs. Catches mismatch between model and feature set.
 *
 *   [V-ONNX-2] First-inference dry-run:
 *               runs a single zero-vector inference at construction time.
 *               Confirms the model is callable before the simulation starts.
 *               Returns the dummy output so the caller can sanity-check range.
 *
 *   [V-ONNX-3] Per-prediction output range check:
 *               if target_min / target_max are provided in Config, warns
 *               whenever a prediction is outside [target_min, target_max].
 *               Catches denormalisation bugs or model overflow silently.
 *
 * Everything else is unchanged from the original ONNXRFPredictor:
 *   - StandardScaler normalisation on input
 *   - Batch size 1 (one sample per TDF tick)
 *   - Graceful error handling on the hot path (no throws in predict())
 *   - Minimal heap allocation (scratch buffer pre-allocated)
 ******************************************************************************/

#include "norm_params.h"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mlsim
{

class ONNXPredictor
{
public:
    struct Config
    {
        std::string onnx_path;

        // Normalisation — filled from NormParams
        std::vector<double> feature_mean;
        std::vector<double> feature_std;
        double              target_mean = 0.0;
        double              target_std  = 1.0;

        // [V-ONNX-3] optional prediction range check
        // Set to finite values to enable out-of-range warnings.
        double target_min = -std::numeric_limits<double>::infinity();
        double target_max =  std::numeric_limits<double>::infinity();

        int n_threads = 1;
    };

    /**
     * Construct, load, and validate. Throws std::runtime_error on failure.
     * Runs a dry-run inference [V-ONNX-2] and prints the result.
     */
    explicit ONNXPredictor(const Config& cfg)
        : env_(ORT_LOGGING_LEVEL_WARNING, "ml_predictor"),
          feature_mean_(cfg.feature_mean),
          feature_std_ (cfg.feature_std),
          target_mean_ (cfg.target_mean),
          target_std_  (cfg.target_std),
          target_min_  (cfg.target_min),
          target_max_  (cfg.target_max)
    {
        if (feature_mean_.size() != feature_std_.size() ||
            feature_mean_.empty())
            throw std::runtime_error(
                "[ONNXPredictor] inconsistent or empty normalisation params");

        num_features_ = static_cast<int>(feature_mean_.size());

        // Guard: zero std
        for (auto& s : feature_std_)
            if (s == 0.0) s = 1.0;
        if (target_std_ == 0.0) target_std_ = 1.0;

        scaled_buf_.resize(static_cast<std::size_t>(num_features_));

        // Open ORT session
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(cfg.n_threads);
        opts.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        try {
            session_ = std::make_unique<Ort::Session>(
                env_, cfg.onnx_path.c_str(), opts);
        } catch (const Ort::Exception& e) {
            throw std::runtime_error(
                std::string("[ONNXPredictor] ORT load failed: ") + e.what());
        }

        // Cache I/O names
        {
            Ort::AllocatorWithDefaultOptions alloc;
            in_name_str_  = session_->GetInputNameAllocated (0, alloc).get();
            out_name_str_ = session_->GetOutputNameAllocated(0, alloc).get();
        }
        in_name_  = in_name_str_.c_str();
        out_name_ = out_name_str_.c_str();

        std::cout << "[ONNXPredictor] loaded: " << cfg.onnx_path    << "\n"
                  << "  input name    : " << in_name_               << "\n"
                  << "  output name   : " << out_name_              << "\n"
                  << "  num_features  : " << num_features_          << "\n"
                  << "  target mean   : " << target_mean_           << "\n"
                  << "  target std    : " << target_std_            << "\n";

        // [V-ONNX-1] Input shape check
        validate_input_shape();

        // [V-ONNX-2] Dry-run with a zero vector
        dry_run();
    }

    int num_features() const noexcept { return num_features_; }

    /**
     * Predict for a single raw (un-normalised) feature vector.
     * Never throws — returns last_pred_ on error.
     */
    double predict(const std::vector<double>& raw_features)
    {
        if (static_cast<int>(raw_features.size()) != num_features_)
        {
            std::cerr << "[ONNXPredictor] size mismatch: expected "
                      << num_features_ << " got " << raw_features.size()
                      << " — returning last value\n";
            return last_pred_;
        }

        // Normalise → float32
        for (int i = 0; i < num_features_; ++i)
            scaled_buf_[i] = static_cast<float>(
                (raw_features[i] - feature_mean_[i]) / feature_std_[i]);

        const double result = run_inference();

        // [V-ONNX-3] Range check
        if (result < target_min_ || result > target_max_)
        {
            ++out_of_range_count_;
            if (out_of_range_count_ <= 5)   // suppress after first 5
                std::cerr << "[ONNXPredictor] ⚠ prediction " << result
                          << " outside [" << target_min_ << ", "
                          << target_max_ << "] — sample #"
                          << (num_received_ + 1) << "\n";
        }

        ++num_received_;
        last_pred_ = result;
        return result;
    }

    std::size_t num_received()      const noexcept { return num_received_; }
    std::size_t out_of_range_count()const noexcept { return out_of_range_count_; }

private:
    // ------------------------------------------------------------------
    // [V-ONNX-1] Input shape validation
    // ------------------------------------------------------------------
    void validate_input_shape()
    {
        const auto type_info = session_->GetInputTypeInfo(0);
        const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        const auto shape = tensor_info.GetShape();

        // Expected shape: [batch, n_features] — batch may be -1 (dynamic)
        if (shape.size() < 2)
        {
            std::cerr << "[ONNXPredictor] [V-ONNX-1] ⚠ unexpected input rank "
                      << shape.size() << " (expected 2)\n";
            return;
        }

        const int64_t model_features = shape[1];
        if (model_features != -1 &&   // -1 = dynamic axis
            model_features != static_cast<int64_t>(num_features_))
        {
            throw std::runtime_error(
                "[ONNXPredictor] [V-ONNX-1] FATAL: ONNX model expects " +
                std::to_string(model_features) +
                " features but norm files declare " +
                std::to_string(num_features_) +
                " — model and feature set are out of sync");
        }

        std::cout << "[ONNXPredictor] [V-ONNX-1] input shape OK: ["
                  << (shape[0] == -1 ? "dyn" : std::to_string(shape[0]))
                  << ", " << num_features_ << "]\n";
    }

    // ------------------------------------------------------------------
    // [V-ONNX-2] Dry-run inference
    // ------------------------------------------------------------------
    void dry_run()
    {
        std::fill(scaled_buf_.begin(), scaled_buf_.end(), 0.0f);
        const double dummy = run_inference();
        std::cout << "[ONNXPredictor] [V-ONNX-2] dry-run output (normalised=0): "
                  << dummy << "\n";

        if (!std::isfinite(dummy))
            throw std::runtime_error(
                "[ONNXPredictor] [V-ONNX-2] FATAL: dry-run produced non-finite output "
                + std::to_string(dummy) + " — check model export");

        std::cout << "[ONNXPredictor] [V-ONNX-2] dry-run OK — model is callable\n";
    }

    // ------------------------------------------------------------------
    // Core inference — scaled_buf_ must be filled before calling
    // ------------------------------------------------------------------
    double run_inference()
    {
        const std::array<int64_t, 2> shape{1, num_features_};
        auto mem = Ort::MemoryInfo::CreateCpu(
            OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem,
            scaled_buf_.data(),
            scaled_buf_.size(),
            shape.data(),
            shape.size());

        const char* in_names [] = { in_name_  };
        const char* out_names[] = { out_name_ };

        try {
            auto outputs = session_->Run(
                Ort::RunOptions{nullptr},
                in_names,  &input_tensor, 1,
                out_names, 1);

            const float* out_data = outputs[0].GetTensorData<float>();
            const double y_scaled = static_cast<double>(out_data[0]);
            return y_scaled * target_std_ + target_mean_;
        } catch (const Ort::Exception& e) {
            std::cerr << "[ONNXPredictor] inference error: " << e.what() << "\n";
            return last_pred_;
        }
    }

    // ORT state
    Ort::Env                       env_;
    std::unique_ptr<Ort::Session>  session_;
    std::string                    in_name_str_;
    std::string                    out_name_str_;
    const char*                    in_name_  = nullptr;
    const char*                    out_name_ = nullptr;

    // Normalisation
    std::vector<double> feature_mean_;
    std::vector<double> feature_std_;
    double              target_mean_  = 0.0;
    double              target_std_   = 1.0;
    double              target_min_;
    double              target_max_;

    int                num_features_ = 0;
    std::vector<float> scaled_buf_;

    // State
    double      last_pred_         = 0.0;
    std::size_t num_received_      = 0;
    std::size_t out_of_range_count_= 0;
};

} // namespace mlsim

#endif // ONNX_PREDICTOR_H