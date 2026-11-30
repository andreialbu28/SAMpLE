#ifndef SAMPLE_ONLINE_ONLINE_BACKEND_H
#define SAMPLE_ONLINE_ONLINE_BACKEND_H

/**
 * @file  online_backend.h
 * @brief The "online" backend: native C++ learners trained during simulation.
 *
 * Select a learner with `model.type` and tune it with `model.params`:
 *
 *   type        learner                                        params (defaults)
 *   ─────────   ────────────────────────────────────────────   ─────────────────────────────────────
 *   nlms_arx    NLMS-ARX                                       na=4 mu=0.5 norm_warmup=16
 *   ewrls_arx   exponentially-weighted RLS ARX  (default)      na=4 lambda=0.999 delta=0.01 norm_warmup=16
 *   hedge       Hedge ensemble of seasonal experts             eta=1.0 daily_lag=auto weekly_lag=auto
 *                                                              hour_sin_feature="hour_sin" hour_cos_feature="hour_cos"
 *   ghmm        Gaussian-HMM regimes with ARX experts          num_states=3 na=3 mu_step=0.4 norm_warmup=24
 *   ekf_mlp     MLP trained by an extended Kalman filter       hidden=8 P0=1 Rmeas=1 Qproc=1e-5 norm_warmup=16 seed=7
 *   krls_ald    kernel RLS with ALD sparsification             gamma=0.05 nu=0.1 m_max=60 norm_warmup=16
 *   gbt         online gradient-boosted stumps                 num_stumps=30 shrinkage=0.1 leaf_lr=0.05 norm_warmup=16 seed=12345
 *   gp          sliding-window Gaussian process                window=100 gamma=0.05 sigma_f=1 sigma_n=0.1 norm_warmup=16
 *
 * "auto" lags are derived from simulation.period_sec (one day / one week of ticks).
 * Custom learners: LearnerRegistry::instance().add("name", factory).
 */

#include "../core/ml_backend.h"
#include "learner.h"

#include "ekf_mlp.h"
#include "ewrls_arx.h"
#include "ghmm_regime.h"
#include "hedge_ensemble.h"
#include "krls_ald.h"
#include "nlms_arx.h"
#include "online_gbt.h"
#include "online_gp.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {
namespace online {

/** What a learner factory receives. */
struct LearnerContext
{
    const json::Value&       params;          ///< model.params (may be null)
    std::vector<std::string> feature_names;
    double                   period_sec;

    int feature_index(const std::string& name) const
    {
        const auto it = std::find(feature_names.begin(), feature_names.end(), name);
        if (it == feature_names.end())
            throw std::runtime_error("online learner needs feature '" + name +
                                     "' but it is not in dataset.feature_names");
        return static_cast<int>(it - feature_names.begin());
    }
    int num_features() const { return static_cast<int>(feature_names.size()); }
    int ticks_per_day() const { return static_cast<int>(86400.0 / period_sec + 0.5); }
};

class LearnerRegistry
{
public:
    using Factory = std::function<std::unique_ptr<ILearner>(const LearnerContext&)>;

    static LearnerRegistry& instance()
    {
        static LearnerRegistry r;
        return r;
    }

    void add(const std::string& type, Factory f) { factories_[type] = std::move(f); }
    bool has(const std::string& type) const { return factories_.count(type) != 0; }

    std::unique_ptr<ILearner> make(const std::string& type, const LearnerContext& ctx) const
    {
        const auto it = factories_.find(type);
        if (it == factories_.end()) {
            std::string known;
            for (const auto& kv : factories_) known += (known.empty() ? "" : ", ") + kv.first;
            throw std::runtime_error("unknown online learner '" + type + "' (available: " + known + ")");
        }
        return it->second(ctx);
    }

    std::vector<std::string> types() const
    {
        std::vector<std::string> out;
        for (const auto& kv : factories_) out.push_back(kv.first);
        return out;
    }

private:
    LearnerRegistry() { register_builtins(); }

    void register_builtins()
    {
        add("nlms_arx", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            return std::unique_ptr<ILearner>(new NLMSARX(
                c.num_features(), p.get("na", 4), p.get("mu", 0.5), p.get("norm_warmup", 16)));
        });
        add("ewrls_arx", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            return std::unique_ptr<ILearner>(new EWRLSARX(
                c.num_features(), p.get("na", 4), p.get("lambda", 0.999),
                p.get("delta", 1e-2), p.get("norm_warmup", 16)));
        });
        add("hedge", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            const int daily = p.get("daily_lag", c.ticks_per_day());
            return std::unique_ptr<ILearner>(new HedgeEnsemble(
                c.num_features(), p.get("eta", 1.0), daily, p.get("weekly_lag", 7 * daily),
                c.feature_index(p.get("hour_sin_feature", "hour_sin")),
                c.feature_index(p.get("hour_cos_feature", "hour_cos"))));
        });
        add("ghmm", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            return std::unique_ptr<ILearner>(new GHMMRegime(
                c.num_features(), p.get("num_states", 3), p.get("na", 3),
                p.get("mu_step", 0.4), p.get("norm_warmup", 24)));
        });
        add("ekf_mlp", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            return std::unique_ptr<ILearner>(new EKFMLP(
                c.num_features(), p.get("hidden", 8), p.get("P0", 1.0), p.get("Rmeas", 1.0),
                p.get("Qproc", 1e-5), p.get("norm_warmup", 16),
                static_cast<unsigned>(p.get("seed", 7))));
        });
        add("krls_ald", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            return std::unique_ptr<ILearner>(new KRLSALD(
                c.num_features(), p.get("gamma", 0.05), p.get("nu", 0.1),
                p.get("m_max", 60), p.get("norm_warmup", 16)));
        });
        add("gbt", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            return std::unique_ptr<ILearner>(new OnlineGBT(
                c.num_features(), p.get("num_stumps", 30), p.get("shrinkage", 0.1),
                p.get("leaf_lr", 0.05), p.get("norm_warmup", 16),
                static_cast<unsigned>(p.get("seed", 12345))));
        });
        add("gp", [](const LearnerContext& c) {
            const json::Value& p = c.params;
            return std::unique_ptr<ILearner>(new OnlineGP(
                c.num_features(), p.get("window", 100), p.get("gamma", 0.05),
                p.get("sigma_f", 1.0), p.get("sigma_n", 0.1), p.get("norm_warmup", 16)));
        });
    }

    std::map<std::string, Factory> factories_;
};

/** Adapts an ILearner to sample::IMLModel. */
class OnlineModel : public IMLModel
{
public:
    explicit OnlineModel(std::unique_ptr<ILearner> learner, std::size_t num_features)
        : learner_(std::move(learner)), num_features_(num_features) {}

    std::size_t required_window_size() const override { return 1; }

    double predict(const Window& window) override
    {
        learner_->push(window.back().values());
        return learner_->ready() ? learner_->predict()
                                 : std::numeric_limits<double>::quiet_NaN();
    }

    void        update(double target) override { learner_->update(target); }
    bool        supports_training() const override { return true; }
    bool        ready() const override { return learner_->ready(); }
    bool        is_autoregressive() const override { return learner_->is_autoregressive(); }
    std::size_t num_features() const override { return num_features_; }
    std::string name() const override { return learner_->backend_name(); }

    ILearner& learner() { return *learner_; }

private:
    std::unique_ptr<ILearner> learner_;
    std::size_t               num_features_;
};

class OnlineBackend : public IMLBackend
{
public:
    std::unique_ptr<IMLModel> create(const Config& cfg,
                                     const std::vector<std::string>& feature_names) override
    {
        if (feature_names.empty())
            throw std::runtime_error("online backend: dataset.feature_names is empty");
        const std::string type = cfg.model.type.empty() ? "ewrls_arx" : cfg.model.type;
        const LearnerContext ctx{cfg.model.params, feature_names, cfg.simulation.period_sec};
        return std::unique_ptr<IMLModel>(
            new OnlineModel(LearnerRegistry::instance().make(type, ctx), feature_names.size()));
    }
    std::string name() const override { return "online"; }
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_ONLINE_BACKEND_H
