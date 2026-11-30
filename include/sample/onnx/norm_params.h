#ifndef SAMPLE_ONNX_NORM_PARAMS_H
#define SAMPLE_ONNX_NORM_PARAMS_H

/******************************************************************************
 * @file    norm_params.h
 * @brief   Loading and runtime validation of normalisation parameters.
 *
 * Reads the three artifact files produced by TrainingExporter:
 *   norm_features_mean.txt    one value per line, length == n_features
 *   norm_features_std.txt     one value per line, length == n_features
 *   norm_target_params.txt    two lines: mean\nstd
 *
 * Runtime validation checks (all 8 are performed, not just the first fail):
 *   [V1] Files exist and are readable
 *   [V2] feature_mean and feature_std have the same length
 *   [V3] feature count matches the declared n_features (from the config)
 *   [V4] No feature_std == 0 (would cause division by zero at inference)
 *   [V5] No NaN or Inf in means or stds
 *   [V6] target_std > 0
 *   [V7] No NaN or Inf in target params
 *   [V8] feature_std values are all positive (negative std is nonsensical)
 *
 * On any failure NormParams::valid == false and errors contains the list.
 * The caller (OnnxBackend) decides whether to abort or continue.
 ******************************************************************************/

#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {
namespace onnx
{

struct NormParams
{
    std::vector<double> feature_mean;
    std::vector<double> feature_std;
    double              target_mean = 0.0;
    double              target_std  = 1.0;

    bool                valid  = false;
    std::vector<std::string> errors;

    // ------------------------------------------------------------------
    // Factory
    // ------------------------------------------------------------------

    /**
     * Load from the three artifact files.
     * @param mean_path     norm_features_mean.txt
     * @param std_path      norm_features_std.txt
     * @param target_path   norm_target_params.txt
     * @param n_features    expected feature count (from the configured feature names)
     */
    static NormParams load(
        const std::string& mean_path,
        const std::string& std_path,
        const std::string& target_path,
        std::size_t        n_features)
    {
        NormParams p;

        // [V1] read files
        bool ok = true;
        ok &= p.read_vector(mean_path,   p.feature_mean, "feature_mean");
        ok &= p.read_vector(std_path,    p.feature_std,  "feature_std");
        ok &= p.read_target(target_path);

        if (!ok) return p;  // cannot validate further without data

        // [V2] same length
        if (p.feature_mean.size() != p.feature_std.size())
        {
            p.errors.push_back(
                "[V2] feature_mean has " +
                std::to_string(p.feature_mean.size()) +
                " entries but feature_std has " +
                std::to_string(p.feature_std.size()) + " — files are inconsistent");
        }

        // [V3] matches declared n_features
        if (p.feature_mean.size() != n_features)
        {
            p.errors.push_back(
                "[V3] norm files have " +
                std::to_string(p.feature_mean.size()) +
                " features but the config declares " +
                std::to_string(n_features) +
                " — feature names list and artifacts are out of sync");
        }

        // [V4] no zero std
        for (std::size_t i = 0; i < p.feature_std.size(); ++i)
        {
            if (p.feature_std[i] == 0.0)
                p.errors.push_back(
                    "[V4] feature_std[" + std::to_string(i) +
                    "] == 0 — constant feature will cause division by zero");
        }

        // [V5] no NaN/Inf in feature params
        for (std::size_t i = 0; i < p.feature_mean.size(); ++i)
        {
            if (!std::isfinite(p.feature_mean[i]))
                p.errors.push_back(
                    "[V5] feature_mean[" + std::to_string(i) + "] is non-finite");
            if (!std::isfinite(p.feature_std[i]))
                p.errors.push_back(
                    "[V5] feature_std[" + std::to_string(i) + "] is non-finite");
        }

        // [V6] target_std > 0
        if (p.target_std <= 0.0)
            p.errors.push_back(
                "[V6] target_std = " + std::to_string(p.target_std) +
                " — must be > 0");

        // [V7] no NaN/Inf in target params
        if (!std::isfinite(p.target_mean))
            p.errors.push_back("[V7] target_mean is non-finite");
        if (!std::isfinite(p.target_std))
            p.errors.push_back("[V7] target_std is non-finite");

        // [V8] all feature_std positive
        for (std::size_t i = 0; i < p.feature_std.size(); ++i)
        {
            if (p.feature_std[i] < 0.0)
                p.errors.push_back(
                    "[V8] feature_std[" + std::to_string(i) +
                    "] = " + std::to_string(p.feature_std[i]) +
                    " — negative std is nonsensical");
        }

        p.valid = p.errors.empty();
        return p;
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    void print_summary() const
    {
        std::cout << "[NormParams] feature_mean size : " << feature_mean.size() << "\n"
                  << "[NormParams] feature_std  size : " << feature_std.size()  << "\n"
                  << "[NormParams] target_mean       : " << target_mean          << "\n"
                  << "[NormParams] target_std        : " << target_std           << "\n";

        // Print zero-std warnings even if overall valid
        for (std::size_t i = 0; i < feature_std.size(); ++i)
        {
            if (feature_std[i] < 1e-6)
                std::cout << "[NormParams] ⚠ feature_std[" << i
                          << "] = " << feature_std[i] << " (near zero)\n";
        }
    }

    void print_errors() const
    {
        for (const auto& e : errors)
            std::cerr << "[NormParams] ERROR " << e << "\n";
    }

private:
    bool read_vector(const std::string& path,
                     std::vector<double>& out,
                     const std::string& label)
    {
        std::ifstream f(path);
        if (!f.is_open())
        {
            errors.push_back("[V1] cannot open " + label + " file: " + path);
            return false;
        }
        double v;
        while (f >> v) out.push_back(v);
        if (out.empty())
        {
            errors.push_back("[V1] " + label + " file is empty: " + path);
            return false;
        }
        return true;
    }

    bool read_target(const std::string& path)
    {
        std::ifstream f(path);
        if (!f.is_open())
        {
            errors.push_back("[V1] cannot open target params file: " + path);
            return false;
        }
        if (!(f >> target_mean >> target_std))
        {
            errors.push_back("[V1] target params file malformed: " + path);
            return false;
        }
        return true;
    }
};

} // namespace onnx
} // namespace sample

#endif // SAMPLE_ONNX_NORM_PARAMS_H
