#ifndef SAMPLE_ONNX_ONNX_BACKEND_H
#define SAMPLE_ONNX_ONNX_BACKEND_H

/**
 * @file  onnx_backend.h
 * @brief The "onnx" backend: models trained outside SAMpLE, run by ONNX Runtime.
 *
 * A deployment artefact is a directory (model.artifacts_dir) with:
 *   <model>.onnx              the graph — `model.onnx_path`, or the only *.onnx file
 *   norm_features_mean.txt    one value per feature        (model.norm_mean_path)
 *   norm_features_std.txt     one value per feature        (model.norm_std_path)
 *   norm_target_params.txt    target mean and std          (model.norm_target_path)
 *   feature_names.txt         input column order           (dataset.feature_names_file)
 *
 * sample_ml.artifact.write_artifact() (Python) creates one from any ONNX
 * model; sample_ml.training produces one for every model it trains.
 */

#include "../core/ml_backend.h"
#include "norm_params.h"
#include "onnx_model.h"

#include <dirent.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {
namespace onnx {

class OnnxBackend : public IMLBackend
{
public:
    std::unique_ptr<IMLModel> create(const Config& cfg,
                                     const std::vector<std::string>& feature_names) override
    {
        const ModelConfig& m = cfg.model;
        const std::string dir = m.artifacts_dir.empty() ? std::string(".") : m.artifacts_dir;
        auto in_dir = [&](const std::string& explicit_path, const std::string& file) {
            return explicit_path.empty() ? dir + "/" + file : explicit_path;
        };

        OnnxModelOptions o;
        o.onnx_path   = m.onnx_path.empty() ? find_onnx(dir) : m.onnx_path;
        o.window_size = m.window_size;
        o.num_threads = m.num_threads;
        o.label       = m.type;

        // [V1..V8] normalisation files
        const NormParams np = NormParams::load(in_dir(m.norm_mean_path, "norm_features_mean.txt"),
                                               in_dir(m.norm_std_path, "norm_features_std.txt"),
                                               in_dir(m.norm_target_path, "norm_target_params.txt"),
                                               feature_names.size());
        if (!np.valid) {
            std::string msg = "onnx backend: invalid normalisation parameters";
            for (const auto& e : np.errors) msg += "\n  " + e;
            throw std::runtime_error(msg);
        }
        o.feature_mean = np.feature_mean;
        o.feature_std  = np.feature_std;
        o.target_mean  = np.target_mean;
        o.target_std   = np.target_std;

        // V-ONNX-1 (input width == feature count) and V-ONNX-2 (dry run) run here
        return std::unique_ptr<IMLModel>(new OnnxModel(o));
    }

    std::string name() const override { return "onnx"; }

private:
    static std::string find_onnx(const std::string& dir)
    {
        std::vector<std::string> found;
        if (DIR* d = ::opendir(dir.c_str())) {
            while (dirent* e = ::readdir(d)) {
                const std::string f = e->d_name;
                if (f.size() > 5 && f.compare(f.size() - 5, 5, ".onnx") == 0) found.push_back(f);
            }
            ::closedir(d);
        }
        if (found.size() != 1)
            throw std::runtime_error("onnx backend: expected exactly one *.onnx file in " + dir +
                                     " (found " + std::to_string(found.size()) + "); set model.onnx_path");
        return dir + "/" + found.front();
    }
};

} // namespace onnx
} // namespace sample

#endif // SAMPLE_ONNX_ONNX_BACKEND_H
