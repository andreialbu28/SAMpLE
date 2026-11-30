#ifndef SAMPLE_CORE_CONFIG_H
#define SAMPLE_CORE_CONFIG_H

/**
 * @file  config.h
 * @brief The SAMpLE JSON configuration: five sections, all keys optional.
 *
 * {
 *   "model":      { "backend": "online" | "onnx", "type": "...", "params": {...},
 *                   "artifacts_dir": "...", "onnx_path": "...", "window_size": 0,
 *                   "norm_mean_path": "...", "norm_std_path": "...", "norm_target_path": "..." },
 *   "dataset":    { "csv_path": "...", "target_col": "...", "train_csv": "...",
 *                   "feature_names": [...], "feature_names_file": "..." },
 *   "simulation": { "period_sec": 600 (0 = inherit), "max_samples": -1, "output_csv": "...",
 *                   "forecast": { "horizon_steps": 0, "mode": "seasonal_replay", "replay_lag": 0 } },
 *   "validation": { "error_threshold": 0, "target_min": null, "target_max": null },
 *   "debug":      { "every_n_samples": 0, "verbose": false }
 * }
 *
 * Relative paths are resolved against the directory of the config file, so a
 * config and the files it references can be moved together.
 */

#include "json.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {

struct ModelConfig
{
    std::string backend = "online";   ///< "online" (native C++) or "onnx"
    std::string type;                 ///< online learner name, or the ONNX model family (informative)
    json::Value params;               ///< backend/learner specific hyper-parameters

    // ONNX backend (empty paths are derived from artifacts_dir)
    std::string artifacts_dir;
    std::string onnx_path;
    std::string norm_mean_path;
    std::string norm_std_path;
    std::string norm_target_path;
    int         window_size = 0;      ///< 0 = take it from the ONNX input shape
    int         num_threads = 1;
};

struct DatasetConfig
{
    std::string              csv_path;            ///< stream replayed during simulation
    std::string              target_col;
    std::vector<std::string> feature_names;       ///< inline list ...
    std::string              feature_names_file;  ///< ... or one name per line
    std::string              train_csv;           ///< optional warm-up set for online learners
};

struct ForecastConfig
{
    int         horizon_steps = 0;                ///< extra ticks without ground truth
    std::string mode          = "seasonal_replay";///< or "hold_last"
    int         replay_lag    = 0;                ///< 0 = one week of ticks
};

struct SimulationConfig
{
    double         period_sec  = 0.0;   ///< TDF timestep; 0 = inherit it from the cluster
    long           max_samples = -1;
    std::string    output_csv;
    ForecastConfig forecast;
};

struct ValidationConfig
{
    double error_threshold = 0.0;   ///< 0 = disabled
    double target_min = -std::numeric_limits<double>::infinity();
    double target_max =  std::numeric_limits<double>::infinity();
};

struct DebugConfig
{
    int  every_n_samples = 0;       ///< print running metrics every N scored samples (0 = never)
    bool verbose         = false;   ///< print every tick
};

struct Config
{
    ModelConfig      model;
    DatasetConfig    dataset;
    SimulationConfig simulation;
    ValidationConfig validation;
    DebugConfig      debug;
    std::string      base_dir = ".";

    /**
     * Load a config file. `overrides` are "section.key=value" strings applied
     * before interpretation (value is parsed as JSON, or taken as a string).
     */
    static Config load(const std::string& path,
                       const std::vector<std::string>& overrides = {})
    {
        json::Value root = json::parse_file(path);
        for (const auto& o : overrides) apply_override(root, o);
        const std::size_t slash = path.find_last_of('/');
        return from_json(root, slash == std::string::npos ? "." : path.substr(0, slash));
    }

    static Config from_json(const json::Value& root, const std::string& base_dir = ".")
    {
        Config c;
        c.base_dir = base_dir;
        const json::Value& m = root["model"];
        c.model.backend          = m.get("backend", c.model.backend);
        c.model.type             = m.get("type", c.model.type);
        c.model.params           = m["params"];
        c.model.artifacts_dir    = c.path(m.get("artifacts_dir", ""));
        c.model.onnx_path        = c.path(m.get("onnx_path", ""));
        c.model.norm_mean_path   = c.path(m.get("norm_mean_path", ""));
        c.model.norm_std_path    = c.path(m.get("norm_std_path", ""));
        c.model.norm_target_path = c.path(m.get("norm_target_path", ""));
        c.model.window_size      = m.get("window_size", c.model.window_size);
        c.model.num_threads      = m.get("num_threads", c.model.num_threads);

        const json::Value& d = root["dataset"];
        c.dataset.csv_path           = c.path(d.get("csv_path", ""));
        c.dataset.target_col         = d.get("target_col", "");
        c.dataset.feature_names_file = c.path(d.get("feature_names_file", ""));
        c.dataset.train_csv          = c.path(d.get("train_csv", ""));
        if (d["feature_names"].is_array())
            for (const auto& v : d["feature_names"].as_array())
                c.dataset.feature_names.push_back(v.as_string());

        const json::Value& s = root["simulation"];
        c.simulation.period_sec  = s.get("period_sec", c.simulation.period_sec);
        c.simulation.max_samples = static_cast<long>(s.get("max_samples", -1.0));
        c.simulation.output_csv  = c.path(s.get("output_csv", ""));
        const json::Value& f = s["forecast"];
        c.simulation.forecast.horizon_steps = f.get("horizon_steps", 0);
        c.simulation.forecast.mode          = f.get("mode", c.simulation.forecast.mode);
        c.simulation.forecast.replay_lag    = f.get("replay_lag", 0);

        const json::Value& v = root["validation"];
        c.validation.error_threshold = v.get("error_threshold", 0.0);
        c.validation.target_min      = v.get("target_min", c.validation.target_min);
        c.validation.target_max      = v.get("target_max", c.validation.target_max);

        const json::Value& g = root["debug"];
        c.debug.every_n_samples = g.get("every_n_samples", 0);
        c.debug.verbose         = g.get("verbose", false);
        return c;
    }

    /** Feature names: the file wins over the inline list. */
    std::vector<std::string> feature_names() const
    {
        if (dataset.feature_names_file.empty()) return dataset.feature_names;
        std::ifstream f(dataset.feature_names_file);
        if (!f) throw std::runtime_error("cannot open feature_names_file: " + dataset.feature_names_file);
        std::vector<std::string> names;
        for (std::string line; std::getline(f, line);) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (!line.empty()) names.push_back(line);
        }
        return names;
    }

    /** Resolve a path relative to the config file (absolute paths pass through). */
    std::string path(const std::string& p) const
    {
        if (p.empty() || p[0] == '/' || base_dir.empty() || base_dir == ".") return p;
        return base_dir + "/" + p;
    }

    void print(std::ostream& os = std::cout) const
    {
        os << "  model.backend        : " << model.backend << "\n"
           << "  model.type           : " << (model.type.empty() ? "(default)" : model.type) << "\n";
        if (model.backend == "onnx")
            os << "  model.artifacts_dir  : " << model.artifacts_dir << "\n";
        os << "  dataset.csv_path     : " << dataset.csv_path << "\n"
           << "  dataset.target_col   : " << dataset.target_col << "\n";
        if (!dataset.train_csv.empty())
            os << "  dataset.train_csv    : " << dataset.train_csv << "\n";
        os << "  simulation.period_sec: " << simulation.period_sec << "\n"
           << "  simulation.output_csv: " << (simulation.output_csv.empty() ? "(none)" : simulation.output_csv) << "\n";
        if (simulation.forecast.horizon_steps > 0)
            os << "  forecast             : " << simulation.forecast.horizon_steps
               << " steps (" << simulation.forecast.mode << ")\n";
    }

    /** Apply "a.b.c=value" to a JSON tree. */
    static void apply_override(json::Value& root, const std::string& assignment)
    {
        const std::size_t eq = assignment.find('=');
        if (eq == std::string::npos || eq == 0)
            throw std::runtime_error("bad override '" + assignment + "' (expected section.key=value)");
        const std::string key = assignment.substr(0, eq);
        json::Value* node = &root;
        std::size_t start = 0;
        for (std::size_t dot; (dot = key.find('.', start)) != std::string::npos; start = dot + 1)
            node = &node->member(key.substr(start, dot - start));
        node->set(key.substr(start), json::parse_literal(assignment.substr(eq + 1)));
    }
};

} // namespace sample

#endif // SAMPLE_CORE_CONFIG_H
