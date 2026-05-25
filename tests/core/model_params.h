#ifndef MODEL_PARAMS_H
#define MODEL_PARAMS_H

/******************************************************************************
 * @file    model_params.h
 * @brief   Type-safe heterogeneous parameter dictionary for ML models.
 *
 * Each model has its own hyperparameters (HMM: num_bins, max_iter; ONNX:
 * onnx_path, window_size; LinReg: alpha, iters). A typed map<string, variant>
 * unifies them with a single API and serializes cleanly to YAML/JSON.
 *
 * Usage:
 *   ModelParams p;
 *   p.set_int("num_bins", 50);
 *   p.set_double("alpha", 0.01);
 *   p.set_string("onnx_path", "model.onnx");
 *
 *   int bins = p.get_int("num_bins", 50);  // 50 = default if missing
 *****************************************************************************/

#include <map>
#include <string>
#include <variant>
#include <iostream>

class ModelParams
{
public:
    using Value = std::variant<int, double, std::string, bool>;

    void set_int   (const std::string& k, int v)                { params_[k] = v; }
    void set_double(const std::string& k, double v)             { params_[k] = v; }
    void set_string(const std::string& k, const std::string& v) { params_[k] = v; }
    void set_bool  (const std::string& k, bool v)               { params_[k] = v; }

    int get_int(const std::string& k, int def = 0) const
    {
        auto it = params_.find(k);
        if (it == params_.end()) return def;
        if (auto* p = std::get_if<int>(&it->second)) return *p;
        std::cerr << "[ModelParams] '" << k << "' is not int; using default.\n";
        return def;
    }

    double get_double(const std::string& k, double def = 0.0) const
    {
        auto it = params_.find(k);
        if (it == params_.end()) return def;
        if (auto* p = std::get_if<double>(&it->second)) return *p;
        if (auto* p = std::get_if<int>(&it->second))    return static_cast<double>(*p);
        std::cerr << "[ModelParams] '" << k << "' is not numeric; using default.\n";
        return def;
    }

    std::string get_string(const std::string& k, const std::string& def = "") const
    {
        auto it = params_.find(k);
        if (it == params_.end()) return def;
        if (auto* p = std::get_if<std::string>(&it->second)) return *p;
        return def;
    }

    bool get_bool(const std::string& k, bool def = false) const
    {
        auto it = params_.find(k);
        if (it == params_.end()) return def;
        if (auto* p = std::get_if<bool>(&it->second)) return *p;
        return def;
    }

    bool has(const std::string& k) const { return params_.count(k) > 0; }

private:
    std::map<std::string, Value> params_;
};

#endif // MODEL_PARAMS_H