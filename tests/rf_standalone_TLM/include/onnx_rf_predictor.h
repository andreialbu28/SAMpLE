#ifndef ONNX_RF_PREDICTOR_H
#define ONNX_RF_PREDICTOR_H

/******************************************************************************
 * @file    onnx_rf_predictor.h
 * @brief   Runtime wrapper around an ONNX-exported Random Forest.
 *
 * Responsibilities
 * ----------------
 *  - Load the ONNX file via ONNX Runtime
 *  - Cache input/output tensor names
 *  - Apply StandardScaler normalisation on the raw feature vector
 *  - Run inference (single sample at a time, batch size 1)
 *  - Denormalise the prediction back to Watts
 *
 * Design notes
 * ------------
 * This class is intentionally framework-agnostic. It does not depend on
 * SystemC or SystemC-AMS — it can be unit-tested standalone with plain
 * std::vector<double> in / out. The TDF module just owns one of these.
 *
 * The ONNX graph produced by skl2onnx (with zipmap=False) has signature:
 *     input  "float_input"   float[1, 11]
 *     output "variable"      float[1, 1]
 *
 * Both shapes use a dynamic batch axis (None at export); we always feed
 * a batch of 1 because the SystemC-AMS data path is one-sample-per-tick.
 *****************************************************************************/

#include <onnxruntime_cxx_api.h>

#include <array>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

class ONNXRFPredictor
{
public:
    struct Config
    {
        std::string onnx_path;          // .../rf_model.onnx
        std::string norm_mean_path;     // .../rf_norm_mean.txt   (per-feature)
        std::string norm_std_path;      // .../rf_norm_std.txt    (per-feature)
        double      target_mean = 0.0;  // y scaler mean
        double      target_std  = 1.0;  // y scaler std
        int         n_threads   = 1;    // ORT intra-op threads
    };

    /**
     * @brief Construct + load. Throws std::runtime_error on failure.
     *
     * Constructor-throws-on-failure is the right idiom here because a
     * predictor without a loaded session is unusable; the user should
     * never see a half-initialised object.
     */
    explicit ONNXRFPredictor(const Config& cfg)
        : env_(ORT_LOGGING_LEVEL_WARNING, "rf_predictor")
    {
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
        {
            if (feature_std_[i] == 0.0) feature_std_[i] = 1.0;
        }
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

        // 3) Cache I/O names as std::string.
        //    AllocatedStringPtr's deleter (Ort::detail::AllocatedFree) is NOT
        //    default-constructible in ORT 1.20, so it cannot be stored as a
        //    class member (default-construction is required for member
        //    initialisation before the constructor body runs).
        //    Solution: copy the C-string into a std::string immediately and
        //    let the temporary AllocatedStringPtr destroy itself.
        {
            Ort::AllocatorWithDefaultOptions alloc;
            in_name_str_  = session_->GetInputNameAllocated (0, alloc).get();
            out_name_str_ = session_->GetOutputNameAllocated(0, alloc).get();
        }
        in_name_  = in_name_str_.c_str();
        out_name_ = out_name_str_.c_str();

        std::cout << "[ONNXRFPredictor] loaded " << cfg.onnx_path << "\n"
                  << "  features in : " << num_features_ << "\n"
                  << "  input  name : " << in_name_  << "\n"
                  << "  output name : " << out_name_ << "\n"
                  << "  target mean : " << target_mean_ << "\n"
                  << "  target std  : " << target_std_  << "\n";
    }

    int num_features() const { return num_features_; }

    /**
     * @brief Predict zone-1 power for a single raw feature vector.
     *
     * @param raw_features  RAW (un-normalised) feature values, length == num_features().
     * @return prediction in Watts (already denormalised).
     *
     * On size mismatch a warning is printed and the previous prediction
     * (or 0 on first call) is returned. We don't throw here because the
     * call sits on the SystemC-AMS hot path; aborting the simulation on a
     * single bad sample would be obnoxious.
     */
    double predict(const std::vector<double>& raw_features)
    {
        if (static_cast<int>(raw_features.size()) != num_features_)
        {
            std::cerr << "[ONNXRFPredictor] expected " << num_features_
                      << " features, got " << raw_features.size()
                      << " — returning last value\n";
            return last_pred_;
        }

        // 1) Normalise into a float buffer (ORT expects float32)
        scaled_buf_.resize(static_cast<size_t>(num_features_));
        for (int i = 0; i < num_features_; ++i)
        {
            scaled_buf_[i] = static_cast<float>(
                (raw_features[i] - feature_mean_[i]) / feature_std_[i]);
        }

        // 2) Build input tensor (shape [1, F])
        const std::array<int64_t, 2> shape{1, num_features_};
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
        const char* out_names[] = { out_name_ };

        try
        {
            auto outputs = session_->Run(
                Ort::RunOptions{nullptr},
                in_names,  &input_tensor, 1,
                out_names, 1);

            const float* out_data = outputs[0].GetTensorData<float>();
            const double y_scaled = static_cast<double>(out_data[0]);
            last_pred_ = y_scaled * target_std_ + target_mean_;
            return last_pred_;
        }
        catch (const Ort::Exception& e)
        {
            std::cerr << "[ONNXRFPredictor] inference error: "
                      << e.what() << "\n";
            return last_pred_;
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

    // ORT state
    Ort::Env                       env_;
    std::unique_ptr<Ort::Session>  session_;
    // Store I/O names as std::string (trivially default-constructible).
    // We copy out of the temporary AllocatedStringPtr in the constructor;
    // in_name_ / out_name_ point into these strings for the lifetime of
    // the object and are stable because we never mutate the strings after
    // construction.
    std::string                    in_name_str_;
    std::string                    out_name_str_;
    const char*                    in_name_  = nullptr;
    const char*                    out_name_ = nullptr;

    // Normalisation
    std::vector<double> feature_mean_;
    std::vector<double> feature_std_;
    double              target_mean_ = 0.0;
    double              target_std_  = 1.0;

    int                 num_features_ = 0;

    // Hot-path scratch buffer (avoid per-call allocation)
    std::vector<float>  scaled_buf_;
    double              last_pred_ = 0.0;
};

#endif // ONNX_RF_PREDICTOR_H