#ifndef ONNX_RF_PREDICTOR_H
#define ONNX_RF_PREDICTOR_H

/******************************************************************************
 * @file    onnx_rf_predictor.h
 * @brief   Runtime wrapper around the ONNX-exported Random Forest.
 *
 * Implements IPredictor (base_predictor.h).
 *
 * For single-step models like RF, the push/ready/predict contract works as:
 *   push(raw)    — stores the feature vector internally
 *   ready()      — always true after the first push()
 *   predict()    — normalises, runs ORT, denormalises, returns Watts
 *
 * ONNX graph signature (skl2onnx, zipmap=False, opset 13):
 *   input  "float_input"   float[1, 11]
 *   output "variable"      float[1, 1]
 *
 * Normalisation files (written by train_rf.py):
 *   rf_norm_mean.txt    — 11 feature means, one per line
 *   rf_norm_std.txt     — 11 feature stds,  one per line
 *   rf_target_mean.txt  — single scalar
 *   rf_target_std.txt   — single scalar
 *****************************************************************************/

#include "base_predictor.h"

#include <onnxruntime_cxx_api.h>

#include <array>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class ONNXRFPredictor : public IPredictor
{
public:
    struct Config
    {
        std::string onnx_path;
        std::string norm_mean_path;
        std::string norm_std_path;
        double      target_mean = 0.0;
        double      target_std  = 1.0;
        int         n_threads   = 1;
    };

    explicit ONNXRFPredictor(const Config& cfg)
        : env_(ORT_LOGGING_LEVEL_WARNING, "rf_predictor")
    {
        feature_mean_ = read_vector(cfg.norm_mean_path);
        feature_std_  = read_vector(cfg.norm_std_path);

        if (feature_mean_.size() != feature_std_.size() ||
            feature_mean_.empty())
            throw std::runtime_error("Inconsistent or empty normalisation files");

        num_features_ = static_cast<int>(feature_mean_.size());
        target_mean_  = cfg.target_mean;
        target_std_   = cfg.target_std;

        for (auto& v : feature_std_)
            if (v == 0.0) v = 1.0;
        if (target_std_ == 0.0) target_std_ = 1.0;

        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(cfg.n_threads);
        opts.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
        try {
            session_ = std::make_unique<Ort::Session>(
                env_, cfg.onnx_path.c_str(), opts);
        } catch (const Ort::Exception& e) {
            throw std::runtime_error(
                std::string("ORT failed to load RF model: ") + e.what());
        }

        {
            Ort::AllocatorWithDefaultOptions alloc;
            in_name_str_  = session_->GetInputNameAllocated (0, alloc).get();
            out_name_str_ = session_->GetOutputNameAllocated(0, alloc).get();
        }
        in_name_  = in_name_str_.c_str();
        out_name_ = out_name_str_.c_str();

        std::cout << "[ONNXRFPredictor] loaded " << cfg.onnx_path << "\n"
                  << "  features    : " << num_features_ << "\n"
                  << "  input name  : " << in_name_  << "\n"
                  << "  output name : " << out_name_ << "\n"
                  << "  target mean : " << target_mean_ << "\n"
                  << "  target std  : " << target_std_  << "\n";
    }

    // ── IPredictor interface ────────────────────────────────────────────────

    void push(const std::vector<double>& raw) override
    {
        if (static_cast<int>(raw.size()) != num_features_)
        {
            std::cerr << "[ONNXRFPredictor] push: expected "
                      << num_features_ << " features, got "
                      << raw.size() << " — ignored\n";
            return;
        }
        pending_ = raw;
        has_pending_ = true;
    }

    bool ready() const override { return has_pending_; }

    double predict() override
    {
        if (!has_pending_)
        {
            std::cerr << "[ONNXRFPredictor] predict() called without push() — "
                         "returning last\n";
            return last_pred_;
        }

        scaled_buf_.resize(static_cast<std::size_t>(num_features_));
        for (int i = 0; i < num_features_; ++i)
            scaled_buf_[i] = static_cast<float>(
                (pending_[static_cast<std::size_t>(i)]
                 - feature_mean_[static_cast<std::size_t>(i)])
                / feature_std_[static_cast<std::size_t>(i)]);

        const std::array<int64_t, 2> shape{1, num_features_};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            mem, scaled_buf_.data(), scaled_buf_.size(),
            shape.data(), shape.size());

        const char* in_names [] = { in_name_  };
        const char* out_names[] = { out_name_ };

        try {
            auto outputs = session_->Run(
                Ort::RunOptions{nullptr},
                in_names, &input_tensor, 1,
                out_names, 1);

            const double y_scaled =
                static_cast<double>(outputs[0].GetTensorData<float>()[0]);
            last_pred_ = y_scaled * target_std_ + target_mean_;
        } catch (const Ort::Exception& e) {
            std::cerr << "[ONNXRFPredictor] inference error: "
                      << e.what() << "\n";
        }
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return num_features_; }

    std::string backend_name() const override { return "RF"; }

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

    Ort::Env                      env_;
    std::unique_ptr<Ort::Session> session_;
    std::string                   in_name_str_, out_name_str_;
    const char*                   in_name_  = nullptr;
    const char*                   out_name_ = nullptr;

    std::vector<double> feature_mean_, feature_std_;
    double              target_mean_ = 0.0, target_std_ = 1.0;
    int                 num_features_ = 0;

    std::vector<double> pending_;
    bool                has_pending_ = false;
    std::vector<float>  scaled_buf_;
    double              last_pred_ = 0.0;
};

#endif // ONNX_RF_PREDICTOR_H