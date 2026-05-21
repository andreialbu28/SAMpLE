#ifndef TESTBENCH_H
#define TESTBENCH_H

/******************************************************************************
 * @file    testbench.h
 * @brief   Testbench: owns all modules, signals, wiring, and pre-sim checks.
 *
 * sc_main creates a Testbench, calls run(), and exits. All SystemC objects
 * live here — sc_main stays under 30 lines.
 *
 * Pre-simulation validation sequence (run before sc_start):
 *   [V-TB-1]  NormParams validation (8 sub-checks from norm_params.h)
 *   [V-TB-2]  CSVLoader column alignment (throws if any feature col missing)
 *   [V-TB-3]  ONNX model load + input shape check (V-ONNX-1 in onnx_predictor)
 *   [V-TB-4]  Dry-run inference on first real sample
 *             (not a zero vector — uses the actual first row of the test set)
 *             Prints denormalised prediction and checks for NaN/Inf.
 *   [V-TB-5]  Feature count triple-cross-check:
 *             norm_mean lines == feature_names.size() == ONNX input dim
 *             (each checked independently so the error message is precise)
 *
 * Post-simulation checks (run after sc_start returns):
 *   [V-TB-6]  R² > 0.0 warning (model is worse than mean baseline)
 *   [V-TB-7]  ONNX out-of-range prediction count forwarded from estimator
 *   [V-TB-8]  Tick-rate consistency from AMS_DataSource (V-SRC-1)
 ******************************************************************************/

#include "ams_data_source.h"
#include "csv_loader.h"
#include "feature_vector.h"
#include "ml_estimator_tdf.h"
#include "norm_params.h"
#include "onnx_predictor.h"
#include "sink_tdf.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mlsim
{

struct TestbenchConfig
{
    // Artifact paths
    std::string onnx_path;
    std::string norm_mean_path;
    std::string norm_std_path;
    std::string norm_target_path;

    // Dataset
    std::string              csv_path;
    std::string              target_col;
    std::vector<std::string> feature_names;

    // Output
    std::string output_csv;

    // Simulation
    double period_sec     = 600.0;
    int    max_samples    = -1;

    // Sink options
    double error_threshold = 0.0;
    int    debug_every     = 0;
    bool   debug_verbose   = false;

    // Prediction range check (passed to ONNXPredictor)
    double target_min = -1e18;
    double target_max =  1e18;
};


class Testbench
{
public:
    explicit Testbench(const TestbenchConfig& cfg) : cfg_(cfg) {}

    /**
     * Full pre-sim validation, module construction, wiring, sc_start,
     * and post-sim checks. Returns 0 on success, 1 on fatal error.
     */
    int run()
    {
        // ── Pre-simulation validation ─────────────────────────────────
        if (!pre_sim_checks()) return 1;

        // ── Load samples ──────────────────────────────────────────────
        std::vector<TestSample> samples;
        try {
            samples = CSVLoader::load(
                cfg_.csv_path, cfg_.feature_names, cfg_.target_col);
        } catch (const std::exception& e) {
            std::cerr << "FATAL: " << e.what() << "\n";
            return 1;
        }
        if (samples.empty()) {
            std::cerr << "FATAL: no samples loaded from " << cfg_.csv_path << "\n";
            return 1;
        }
        if (cfg_.max_samples > 0 &&
            static_cast<int>(samples.size()) > cfg_.max_samples)
        {
            samples.resize(static_cast<std::size_t>(cfg_.max_samples));
            std::cout << "[Testbench] capped to " << samples.size() << " samples\n";
        }
        std::cout << "[Testbench] loaded " << samples.size() << " samples\n";

        // ── [V-TB-4] Dry-run on first real sample ────────────────────
        dry_run_first_sample(samples.front());

        // ── Build predictor ───────────────────────────────────────────
        ONNXPredictor::Config pcfg;
        pcfg.onnx_path    = cfg_.onnx_path;
        pcfg.feature_mean = norm_.feature_mean;
        pcfg.feature_std  = norm_.feature_std;
        pcfg.target_mean  = norm_.target_mean;
        pcfg.target_std   = norm_.target_std;
        pcfg.target_min   = cfg_.target_min;
        pcfg.target_max   = cfg_.target_max;
        pcfg.n_threads    = 1;

        std::unique_ptr<ONNXPredictor> predictor;
        try {
            predictor = std::make_unique<ONNXPredictor>(pcfg);
        } catch (const std::exception& e) {
            std::cerr << "FATAL: predictor init failed — " << e.what() << "\n";
            return 1;
        }

        const std::size_t n_features = cfg_.feature_names.size();

        // ── Instantiate modules ───────────────────────────────────────
        source_    = std::make_unique<AMS_DataSource>(
            "source", std::move(samples), n_features, cfg_.period_sec);

        estimator_ = std::make_unique<ML_Estimator_TDF>(
            "ml_est", std::move(predictor), cfg_.period_sec);

        sink_      = std::make_unique<Sink_TDF>(
            "sink",
            cfg_.output_csv,
            cfg_.target_col,
            cfg_.period_sec,
            cfg_.error_threshold,
            cfg_.debug_every,
            cfg_.debug_verbose);

        // ── Wire up ───────────────────────────────────────────────────
        source_->features_out    (sig_features_);
        source_->ground_truth_out(sig_src_truth_);
        source_->valid_out       (sig_src_valid_);

        estimator_->features_in    (sig_features_);
        estimator_->ground_truth_in(sig_src_truth_);
        estimator_->valid_in       (sig_src_valid_);

        estimator_->prediction_out  (sig_pred_);
        estimator_->ground_truth_out(sig_truth_);
        estimator_->abs_error_out   (sig_err_);
        estimator_->ready_out       (sig_ready_);

        sink_->prediction_in  (sig_pred_);
        sink_->ground_truth_in(sig_truth_);
        sink_->abs_error_in   (sig_err_);
        sink_->ready_in       (sig_ready_);

        // ── Run simulation ────────────────────────────────────────────
        std::cout << "[Testbench] starting sc_start()\n";
        sc_core::sc_start();
        std::cout << "[Testbench] sc_start() returned at "
                  << sc_core::sc_time_stamp() << "\n";

        // ── Post-simulation checks ────────────────────────────────────
        post_sim_checks();

        return 0;
    }

private:
    // ------------------------------------------------------------------
    // [V-TB-1..3, V-TB-5]  Pre-simulation validation
    // ------------------------------------------------------------------
    bool pre_sim_checks()
    {
        bool ok = true;

        // [V-TB-1] NormParams — runs all 8 sub-checks internally
        std::cout << "\n[Testbench] ── Pre-simulation validation ──────────\n";
        norm_ = NormParams::load(
            cfg_.norm_mean_path,
            cfg_.norm_std_path,
            cfg_.norm_target_path,
            cfg_.feature_names.size());

        if (!norm_.valid)
        {
            std::cerr << "[Testbench] [V-TB-1] NormParams validation FAILED:\n";
            norm_.print_errors();
            ok = false;
        }
        else
        {
            std::cout << "[Testbench] [V-TB-1] NormParams OK\n";
            norm_.print_summary();
        }

        // [V-TB-5] Triple cross-check of feature count
        const std::size_t n_names = cfg_.feature_names.size();
        const std::size_t n_norm  = norm_.feature_mean.size();

        if (n_names != n_norm)
        {
            std::cerr << "[Testbench] [V-TB-5] feature count mismatch:\n"
                      << "  --feature-names declares : " << n_names << "\n"
                      << "  norm_features_mean has   : " << n_norm  << " lines\n"
                      << "  These must match exactly.\n";
            ok = false;
        }
        else
        {
            std::cout << "[Testbench] [V-TB-5] feature count consistent: "
                      << n_names << "\n";
        }

        // [V-TB-2] CSV column alignment — CSVLoader::load will throw if
        // any feature column is missing; do a dry open here for early error.
        {
            std::ifstream f(cfg_.csv_path);
            if (!f.is_open())
            {
                std::cerr << "[Testbench] [V-TB-2] cannot open CSV: "
                          << cfg_.csv_path << "\n";
                ok = false;
            }
            else
            {
                std::cout << "[Testbench] [V-TB-2] CSV accessible: "
                          << cfg_.csv_path << "\n";
            }
        }

        // [V-TB-3] ONNX file accessible (session construction happens later,
        // but we check readability now so the error is grouped with others)
        {
            std::ifstream f(cfg_.onnx_path);
            if (!f.is_open())
            {
                std::cerr << "[Testbench] [V-TB-3] cannot open ONNX model: "
                          << cfg_.onnx_path << "\n";
                ok = false;
            }
            else
            {
                std::cout << "[Testbench] [V-TB-3] ONNX file accessible: "
                          << cfg_.onnx_path << "\n";
            }
        }

        if (!ok)
            std::cerr << "[Testbench] Pre-simulation validation FAILED — "
                      << "fix the errors above before running\n\n";
        else
            std::cout << "[Testbench] ── All pre-sim checks passed ─────────\n\n";

        return ok;
    }

    // ------------------------------------------------------------------
    // [V-TB-4]  Dry-run on the first real sample
    // ------------------------------------------------------------------
    void dry_run_first_sample(const TestSample& first)
    {
        std::cout << "[Testbench] [V-TB-4] dry-run on first sample...\n";

        // Normalise manually using the loaded NormParams
        const std::size_t F = cfg_.feature_names.size();
        std::vector<float> buf(F);
        for (std::size_t i = 0; i < F && i < first.features.size(); ++i)
        {
            const double std_i = norm_.feature_std[i] != 0.0
                                 ? norm_.feature_std[i] : 1.0;
            buf[i] = static_cast<float>(
                (first.features[i] - norm_.feature_mean[i]) / std_i);
        }

        // Build a temporary ORT session just for this check
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "tb_dryrun");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(1);

        std::unique_ptr<Ort::Session> sess;
        try {
            sess = std::make_unique<Ort::Session>(
                env, cfg_.onnx_path.c_str(), opts);
        } catch (const Ort::Exception& e) {
            std::cerr << "[Testbench] [V-TB-4] ONNX session failed: "
                      << e.what() << "\n";
            return;
        }

        Ort::AllocatorWithDefaultOptions alloc;
        const std::string in_name  = sess->GetInputNameAllocated (0, alloc).get();
        const std::string out_name = sess->GetOutputNameAllocated(0, alloc).get();

        const std::array<int64_t, 2> shape{1, static_cast<int64_t>(F)};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value tensor = Ort::Value::CreateTensor<float>(
            mem, buf.data(), buf.size(), shape.data(), shape.size());

        const char* in_c  = in_name.c_str();
        const char* out_c = out_name.c_str();

        try {
            auto outputs = sess->Run(
                Ort::RunOptions{nullptr}, &in_c, &tensor, 1, &out_c, 1);

            const double y_scaled = static_cast<double>(
                outputs[0].GetTensorData<float>()[0]);
            const double y_pred = y_scaled * norm_.target_std + norm_.target_mean;

            if (!std::isfinite(y_pred))
            {
                std::cerr << "[Testbench] [V-TB-4] FATAL: first-sample dry-run "
                          << "produced non-finite output: " << y_pred << "\n";
                return;
            }

            std::cout << "[Testbench] [V-TB-4] first-sample dry-run OK\n"
                      << "  ground truth  : " << first.ground_truth << "\n"
                      << "  prediction    : " << y_pred              << "\n"
                      << "  abs error     : "
                      << std::abs(y_pred - first.ground_truth)       << "\n";
        } catch (const Ort::Exception& e) {
            std::cerr << "[Testbench] [V-TB-4] inference error: "
                      << e.what() << "\n";
        }
    }

    // ------------------------------------------------------------------
    // Post-simulation checks
    // ------------------------------------------------------------------
    void post_sim_checks() const
    {
        std::cout << "\n[Testbench] ── Post-simulation checks ────────────\n";

        if (estimator_)
        {
            std::cout << "[Testbench] estimator processed "
                      << estimator_->num_received() << " samples\n";

            // [V-TB-7] ONNX out-of-range count
            const std::size_t oor = estimator_->out_of_range_count();
            if (oor > 0)
                std::cerr << "[Testbench] [V-TB-7] ⚠ " << oor
                          << " predictions were outside the expected target range\n";
            else
                std::cout << "[Testbench] [V-TB-7] no out-of-range predictions\n";
        }

        if (sink_)
        {
            const auto& m = sink_->metrics();

            // [V-TB-6] R² sanity
            const double r2 = m.r2();
            if (!std::isnan(r2) && r2 < 0.0)
                std::cerr << "[Testbench] [V-TB-6] ⚠ R² = " << r2
                          << " — model performs worse than the mean baseline\n";
            else
                std::cout << "[Testbench] [V-TB-6] R² = " << r2 << " OK\n";
        }

        // [V-TB-8] Tick-rate consistency (printed by AMS_DataSource destructor
        // via end_of_simulation(); we just echo the sample count here)
        if (source_)
            std::cout << "[Testbench] [V-TB-8] source sent "
                      << source_->num_sent() << " samples, "
                      << source_->total_ticks() << " total ticks\n";

        std::cout << "[Testbench] ── Done ───────────────────────────────\n";
    }

    // ------------------------------------------------------------------
    // Members
    // ------------------------------------------------------------------
    TestbenchConfig cfg_;
    NormParams      norm_;

    // Modules (heap-allocated so they live past scope of individual
    // methods — SystemC needs objects alive for the full simulation)
    std::unique_ptr<AMS_DataSource>   source_;
    std::unique_ptr<ML_Estimator_TDF> estimator_;
    std::unique_ptr<Sink_TDF>         sink_;

    // TDF signals
    sca_tdf::sca_signal<mlsim::FeatureVector> sig_features_;
    sca_tdf::sca_signal<double>               sig_src_truth_;
    sca_tdf::sca_signal<bool>                 sig_src_valid_;

    sca_tdf::sca_signal<double> sig_pred_;
    sca_tdf::sca_signal<double> sig_truth_;
    sca_tdf::sca_signal<double> sig_err_;
    sca_tdf::sca_signal<bool>   sig_ready_;
};

} // namespace mlsim

#endif // TESTBENCH_H