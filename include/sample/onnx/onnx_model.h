#ifndef SAMPLE_ONNX_ONNX_MODEL_H
#define SAMPLE_ONNX_ONNX_MODEL_H

/**
 * @file  onnx_model.h
 * @brief IMLModel implementation that runs an ONNX graph through ONNX Runtime.
 *
 * Accepted graph inputs (one float tensor, batch dimension may be dynamic):
 *   [batch, F]          tabular models (ARX, RF, XGBoost, ...) → window = 1
 *   [batch, W, F]       sequence models (LSTM, TCN, ...)       → window = W
 * The output is read as one float per batch item.
 *
 * Every feature vector is standardised with the training statistics before
 * inference ((x - mean) / std) and the output is de-standardised
 * (y * target_std + target_mean): the ONNX graph sees exactly what it was
 * trained on.
 *
 * Load-time checks (from the SAMpLE methodology):
 *   [V-ONNX-1] the input width of the graph equals the configured feature count;
 *   [V-ONNX-2] a dry run on a zero vector returns a finite value.
 */

#include "norm_params.h"
#include "../core/ml_model.h"

#include <onnxruntime_cxx_api.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {
namespace onnx {

struct OnnxModelOptions
{
    std::string         onnx_path;
    std::vector<double> feature_mean, feature_std;   ///< size F
    double              target_mean = 0.0, target_std = 1.0;
    int                 window_size = 0;              ///< needed only if the graph's W is dynamic
    int                 num_threads = 1;
    std::string         label;                        ///< e.g. "rf"
};

class OnnxModel : public IMLModel
{
public:
    explicit OnnxModel(const OnnxModelOptions& o)
        : env_(ORT_LOGGING_LEVEL_WARNING, "sample"),
          mean_(o.feature_mean), std_(o.feature_std),
          target_mean_(o.target_mean), target_std_(o.target_std == 0.0 ? 1.0 : o.target_std),
          path_(o.onnx_path), label_(o.label)
    {
        for (double& s : std_) if (s == 0.0) s = 1.0;

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(o.num_threads);
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
        try {
            session_.reset(new Ort::Session(env_, o.onnx_path.c_str(), opts));
        } catch (const Ort::Exception& e) {
            throw std::runtime_error("ONNX Runtime cannot load " + o.onnx_path + ": " + e.what());
        }

        Ort::AllocatorWithDefaultOptions alloc;
        in_name_  = session_->GetInputNameAllocated(0, alloc).get();
        out_name_ = session_->GetOutputNameAllocated(0, alloc).get();

        // [V-ONNX-1] input shape
        const std::vector<int64_t> shape =
            session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (shape.size() == 2) {
            window_ = 1;
            width_  = shape[1];
        } else if (shape.size() == 3) {
            width_  = shape[2];
            window_ = shape[1] > 0 ? static_cast<std::size_t>(shape[1])
                                   : static_cast<std::size_t>(o.window_size);
            if (window_ == 0)
                throw std::runtime_error("[V-ONNX-1] " + path_ + " has a dynamic sequence "
                                         "length: set model.window_size");
        } else {
            throw std::runtime_error("[V-ONNX-1] " + path_ + ": unsupported input rank " +
                                     std::to_string(shape.size()) + " (expected 2 or 3)");
        }
        if (width_ != static_cast<int64_t>(mean_.size()))
            throw std::runtime_error("[V-ONNX-1] " + path_ + " expects " + std::to_string(width_) +
                                     " features but the normalisation files have " +
                                     std::to_string(mean_.size()));

        buffer_.assign(window_ * mean_.size(), 0.0f);
        input_shape_ = window_ == 1 && shape.size() == 2
                           ? std::vector<int64_t>{1, width_}
                           : std::vector<int64_t>{1, static_cast<int64_t>(window_), width_};

        // [V-ONNX-2] dry run on a zero vector
        const double dry = run();
        if (!std::isfinite(dry))
            throw std::runtime_error("[V-ONNX-2] dry run of " + path_ + " returned a non-finite value");

        std::cout << "[sample::onnx] loaded " << path_ << "  (input [" << (window_ > 1 || shape.size() == 3
                     ? "1, " + std::to_string(window_) + ", " : "1, ") << width_ << "], dry run OK)\n";
    }

    std::size_t required_window_size() const override { return window_; }
    std::size_t num_features() const override { return mean_.size(); }

    double predict(const Window& window) override
    {
        const std::size_t F = mean_.size();
        if (window.size() != window_)
            throw std::runtime_error("OnnxModel: window of " + std::to_string(window.size()) +
                                     " vectors, expected " + std::to_string(window_));
        for (std::size_t t = 0; t < window_; ++t) {
            const FeatureVector& fv = window[t];
            if (fv.size() != F)
                throw std::runtime_error("OnnxModel: feature vector of size " + std::to_string(fv.size()) +
                                         ", expected " + std::to_string(F));
            for (std::size_t i = 0; i < F; ++i)
                buffer_[t * F + i] = static_cast<float>((fv[i] - mean_[i]) / std_[i]);
        }
        return run();
    }

    std::string name() const override
    {
        const std::size_t slash = path_.find_last_of('/');
        const std::string file = slash == std::string::npos ? path_ : path_.substr(slash + 1);
        return label_.empty() ? "ONNX " + file : "ONNX " + label_ + " (" + file + ")";
    }

private:
    double run()
    {
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value input = Ort::Value::CreateTensor<float>(
            mem, buffer_.data(), buffer_.size(), input_shape_.data(), input_shape_.size());
        const char* in_names[]  = {in_name_.c_str()};
        const char* out_names[] = {out_name_.c_str()};
        std::vector<Ort::Value> out =
            session_->Run(Ort::RunOptions{nullptr}, in_names, &input, 1, out_names, 1);
        const double y = static_cast<double>(out[0].GetTensorData<float>()[0]);
        return y * target_std_ + target_mean_;
    }

    Ort::Env                      env_;
    std::unique_ptr<Ort::Session> session_;
    std::string                   in_name_, out_name_;
    std::vector<double>           mean_, std_;
    double                        target_mean_, target_std_;
    std::size_t                   window_ = 1;
    int64_t                       width_  = 0;
    std::vector<float>            buffer_;
    std::vector<int64_t>          input_shape_;
    std::string                   path_, label_;
};

} // namespace onnx
} // namespace sample

#endif // SAMPLE_ONNX_ONNX_MODEL_H
