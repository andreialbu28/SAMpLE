#ifndef RANDOM_FOREST_MODEL_H
#define RANDOM_FOREST_MODEL_H

/******************************************************************************
 * @file    random_forest_model.h
 * @brief   Random Forest (ONNX) as an IMLModel implementation.
 *
 * The Random Forest is trained externally by train_rf.py (sklearn) and
 * exported to ONNX via skl2onnx. This adapter loads the ONNX file at
 * construction time and wraps inference in the IMLModel API.
 *
 * Key differences from HMMModel / LinearRegressionModel
 * -------------------------------------------------------
 *   supports_training() -> false   (pre-trained, ONNX only)
 *   requires_window()   -> false   (instantaneous: window_size = 1)
 *   num_features_in()   -> 11      (matches train_rf.py FEATURE_COLS)
 *
 * ONNX graph signature produced by skl2onnx
 * ------------------------------------------
 *   input  name : "float_input"   shape [N, 11]  dtype float32
 *   output name : "variable"      shape [N, 1]   dtype float32
 *
 *   The output is a StandardScaler-normalised prediction.
 *   Pass rf_target_mean.txt / rf_target_std.txt to the constructor
 *   for automatic denormalisation inside predict().
 *
 * ModelParams keys (all optional — defaults match train_rf.py)
 * ------------------------------------------------------------
 *   "onnx_path"     (string) path to rf_model.onnx
 *   "norm_mean_path"(string) path to rf_norm_mean.txt   (feature means)
 *   "norm_std_path" (string) path to rf_norm_std.txt    (feature stds)
 *   "target_mean"   (double) target denorm mean (or read from file)
 *   "target_std"    (double) target denorm std  (or read from file)
 *   "n_threads"     (int)    ORT intra-op threads (default 1)
 *
 * Integration into the TDF wrapper
 * ----------------------------------
 * Because window_size=1 the MLEstimator_TDF sliding window degenerates
 * to a single sample — no changes to the TDF code are needed.
 * The port limitation (scalar feature_in) STILL applies; you need to
 * extend feature_in to a vector port to feed all 11 features.
 * See notes in ml_estimator_tdf.h.
 *****************************************************************************/

#include "core/i_ml_model.h"

#include <onnxruntime_cxx_api.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

class RandomForestModel : public IMLModel
{
public:
    // -------------------------------------------------------------------------
    // Construction / destruction
    // -------------------------------------------------------------------------

    RandomForestModel() = default;
    ~RandomForestModel() override = default;

    // -------------------------------------------------------------------------
    // IMLModel interface — lifecycle
    // -------------------------------------------------------------------------

    /**
     * @brief Not supported: the RF is trained externally via train_rf.py.
     *        Call load() (or use the ModelParams onnx_path) instead.
     */
    bool train(const Dataset& /*data*/, const ModelParams& /*params*/) override
    {
        std::cerr << "[RF] train() not supported. "
                  << "Run train_rf.py to produce rf_model.onnx, "
                  << "then call load() or set onnx_path in ModelParams.\n";
        return false;
    }

    /**
     * @brief Load ONNX model and normalisation parameters from disk.
     *
     * Reads ModelParams for paths; falls back to hard-coded defaults
     * that match train_rf.py output directory structure.
     */
    bool load(const std::string& /*unused_path*/) override
    {
        // Path already set via ModelParams in the constructor helper below.
        // This override exists to satisfy IMLModel; use init(params) instead.
        return ready_;
    }

    // =========================================================================
    // Convenience initialiser — call this from sc_main after construction.
    // =========================================================================

    /**
     * @brief Initialise from ModelParams.
     *
     * @param params  Must contain "onnx_path". Other keys are optional.
     * @return true on success.
     *
     * Example:
     *   ModelParams p;
     *   p.set_string("onnx_path",      "rf_output/rf_model.onnx");
     *   p.set_string("norm_mean_path", "rf_output/rf_norm_mean.txt");
     *   p.set_string("norm_std_path",  "rf_output/rf_norm_std.txt");
     *   p.set_double("target_mean",    26000.0);
     *   p.set_double("target_std",      5000.0);
     *   auto rf = std::make_unique<RandomForestModel>();
     *   rf->init(p);
     */
    bool init(const ModelParams& params)
    {
        // --- paths -----------------------------------------------------------
        const std::string onnx_path =
            params.get_string("onnx_path", "rf_output/rf_model.onnx");
        const std::string mean_path =
            params.get_string("norm_mean_path", "rf_output/rf_norm_mean.txt");
        const std::string std_path =
            params.get_string("norm_std_path",  "rf_output/rf_norm_std.txt");

        // --- normalisation params -------------------------------------------
        if (params.has("target_mean"))
            target_mean_ = params.get_double("target_mean", 0.0);
        if (params.has("target_std"))
            target_std_  = params.get_double("target_std",  1.0);

        // Optionally load from files
        {
            double tm, ts;
            if (load_scalar("rf_output/rf_target_mean.txt", tm)) target_mean_ = tm;
            if (load_scalar("rf_output/rf_target_std.txt",  ts)) target_std_  = ts;
        }

        // Load feature normalisation vectors
        if (!load_vector(mean_path, feature_mean_))
        {
            std::cerr << "[RF] Could not load feature means from " << mean_path << ".\n";
            return false;
        }
        if (!load_vector(std_path, feature_std_))
        {
            std::cerr << "[RF] Could not load feature stds from " << std_path << ".\n";
            return false;
        }

        num_features_ = static_cast<int>(feature_mean_.size());

        // --- ORT session ----------------------------------------------------
        const int n_threads = params.get_int("n_threads", 1);

        try
        {
            Ort::SessionOptions opts;
            opts.SetIntraOpNumThreads(n_threads);
            opts.SetGraphOptimizationLevel(
                GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

            session_ = std::make_unique<Ort::Session>(
                env_, onnx_path.c_str(), opts);

            Ort::AllocatorWithDefaultOptions alloc;
            // Cache input/output names
            input_name_buf_  = session_->GetInputNameAllocated (0, alloc);
            output_name_buf_ = session_->GetOutputNameAllocated(0, alloc);
            input_name_  = input_name_buf_.get();
            output_name_ = output_name_buf_.get();

            std::cout << "[RF] Loaded ONNX model: " << onnx_path << "\n"
                      << "[RF]   features : " << num_features_ << "\n"
                      << "[RF]   input    : " << input_name_  << "\n"
                      << "[RF]   output   : " << output_name_ << "\n"
                      << "[RF]   target   : mean=" << target_mean_
                      << "  std=" << target_std_ << "\n";

            ready_ = true;
        }
        catch (const Ort::Exception& e)
        {
            std::cerr << "[RF] ORT error loading " << onnx_path
                      << ": " << e.what() << "\n";
            return false;
        }

        return true;
    }

    // -------------------------------------------------------------------------
    // IMLModel interface — inference
    // -------------------------------------------------------------------------

    bool is_ready() const override { return ready_; }

    /**
     * @brief Predict Zone-1 power for one time step.
     *
     * @param input  Shape [1][11]: one row, 11 features, already in the
     *               same scale as training data.
     *               The adapter normalises internally using rf_norm_mean/std.
     * @return { predicted_power_W } (denormalised back to Watts).
     */
    std::vector<double> predict(
        const std::vector<std::vector<double>>& input) override
    {
        if (!ready_)
        {
            std::cerr << "[RF] predict() called before init().\n";
            return {};
        }
        if (input.size() != 1 || static_cast<int>(input[0].size()) != num_features_)
        {
            std::cerr << "[RF] Expected input [1][" << num_features_
                      << "], got [" << input.size() << "]["
                      << (input.empty() ? 0 : input[0].size()) << "].\n";
            return {};
        }

        // --- normalise features ---------------------------------------------
        std::vector<float> x_norm(num_features_);
        for (int i = 0; i < num_features_; ++i)
            x_norm[i] = static_cast<float>(
                (input[0][i] - feature_mean_[i]) / feature_std_[i]);

        // --- ORT inference --------------------------------------------------
        try
        {
            const std::array<int64_t, 2> shape{1, num_features_};
            auto mem = Ort::MemoryInfo::CreateCpu(
                OrtArenaAllocator, OrtMemTypeDefault);

            Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
                mem,
                x_norm.data(), x_norm.size(),
                shape.data(),  shape.size());

            const char* in_names[]  = { input_name_  };
            const char* out_names[] = { output_name_ };

            auto results = session_->Run(
                Ort::RunOptions{nullptr},
                in_names,  &in_tensor, 1,
                out_names, 1);

            // skl2onnx with zipmap=False returns float[N, 1] or float[N]
            const float* out_ptr = results[0].GetTensorData<float>();

            // --- denormalise ------------------------------------------------
            double pred_scaled = static_cast<double>(out_ptr[0]);
            double pred_watts  = pred_scaled * target_std_ + target_mean_;

            return { pred_watts };
        }
        catch (const Ort::Exception& e)
        {
            std::cerr << "[RF] ORT inference error: " << e.what() << "\n";
            return {};
        }
    }

    // -------------------------------------------------------------------------
    // Capability flags
    // -------------------------------------------------------------------------

    bool        supports_training()    const override { return false; }
    bool        requires_window()      const override { return false; }
    int         required_window_size() const override { return 1;     }
    int         num_features_in()      const override { return num_features_; }
    int         num_outputs()          const override { return 1; }
    std::string name()                 const override { return "RandomForest-ONNX"; }

    // -------------------------------------------------------------------------
    // save() — not applicable
    // -------------------------------------------------------------------------

    bool save(const std::string& /*path*/) const override
    {
        std::cerr << "[RF] save() not implemented — use train_rf.py to retrain.\n";
        return false;
    }

private:
    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    static bool load_vector(const std::string& path, std::vector<double>& out)
    {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        double v;
        while (f >> v) out.push_back(v);
        return !out.empty();
    }

    static bool load_scalar(const std::string& path, double& out)
    {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        f >> out;
        return true;
    }

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------

    Ort::Env                          env_{ ORT_LOGGING_LEVEL_WARNING, "RF" };
    std::unique_ptr<Ort::Session>     session_;

    Ort::AllocatedStringPtr           input_name_buf_{ nullptr, Ort::AllocatorWithDefaultOptions{} };
    Ort::AllocatedStringPtr           output_name_buf_{ nullptr, Ort::AllocatorWithDefaultOptions{} };
    const char*                       input_name_  = nullptr;
    const char*                       output_name_ = nullptr;

    std::vector<double>               feature_mean_;
    std::vector<double>               feature_std_;
    double                            target_mean_ = 0.0;
    double                            target_std_  = 1.0;
    int                               num_features_ = 11;
    bool                              ready_        = false;
};

#endif // RANDOM_FOREST_MODEL_H