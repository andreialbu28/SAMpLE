#ifndef SAMPLE_CORE_ML_BACKEND_H
#define SAMPLE_CORE_ML_BACKEND_H

/**
 * @file  ml_backend.h
 * @brief IMLBackend — builds an IMLModel from the configuration.
 *
 * sample::MLModule creates its model in initialize() through the backend named
 * by `model.backend`. Two backends ship with SAMpLE:
 *
 *   "online"  native C++ learners trained during the simulation (online/)
 *   "onnx"    externally trained models executed by ONNX Runtime (onnx/)
 *
 * Further backends can be added at run time with BackendRegistry::add().
 */

#include "config.h"
#include "ml_model.h"

#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {

class IMLBackend
{
public:
    virtual ~IMLBackend() = default;

    /**
     * Build and validate the model. Throws std::runtime_error when the model
     * cannot be used (missing file, shape mismatch, failed dry run, ...).
     */
    virtual std::unique_ptr<IMLModel> create(const Config& cfg,
                                             const std::vector<std::string>& feature_names) = 0;

    virtual std::string name() const = 0;
};

/** Name → backend factory. Built-in backends register themselves on first use. */
class BackendRegistry
{
public:
    using Factory = std::function<std::unique_ptr<IMLBackend>()>;

    static BackendRegistry& instance()
    {
        static BackendRegistry r;
        return r;
    }

    void add(const std::string& name, Factory f) { factories_[name] = std::move(f); }
    bool has(const std::string& name) const { return factories_.count(name) != 0; }

    std::unique_ptr<IMLBackend> make(const std::string& name) const
    {
        const auto it = factories_.find(name);
        if (it == factories_.end()) {
            std::string known;
            for (const auto& kv : factories_) known += (known.empty() ? "" : ", ") + kv.first;
            throw std::runtime_error("unknown model.backend '" + name + "' (available: " + known + ")");
        }
        return it->second();
    }

    std::vector<std::string> names() const
    {
        std::vector<std::string> out;
        for (const auto& kv : factories_) out.push_back(kv.first);
        return out;
    }

private:
    BackendRegistry() = default;
    std::map<std::string, Factory> factories_;
};

} // namespace sample

#endif // SAMPLE_CORE_ML_BACKEND_H
