#ifndef SAMPLE_ONLINE_ONLINE_GBT_H
#define SAMPLE_ONLINE_ONLINE_GBT_H

/******************************************************************************
 * @file    online_gbt_predictor.h
 * @brief   Online gradient-boosted regression stumps. NON-ARX, non-linear,
 *          non-parametric.
 *
 * No autoregressive structure
 * ---------------------------
 * Learns y = F(u) as a sum of shallow trees (depth-1 "stumps") on the 11
 * exogenous features only. No past target values are used as inputs.
 *
 * Online gradient boosting (Beygelzimer et al. style, simplified)
 * ---------------------------------------------------------------
 * The model holds an ensemble of T stumps, each with a feature index, a split
 * threshold, and two leaf values. On each sample:
 *
 *   1. Predict F(u) = base + sum_t shrinkage * stump_t(u).
 *   2. The boosting "pseudo-residual" for squared loss is r = y - F(u).
 *   3. Each stump is nudged toward the residual that remains after the stumps
 *      before it have contributed (sequential residual fitting, online).
 *   4. Split thresholds adapt online: each stump tracks per-side running means
 *      and periodically re-centres its threshold on the running feature median
 *      estimate (P^2-free: we use the running feature mean as a robust centre).
 *
 * This is a streaming approximation of gradient boosting: instead of building
 * each tree on a full residual dataset, every stump performs one online leaf
 * update per sample. It captures non-linear, threshold-style relationships
 * (e.g. "A/C load jumps when temperature crosses ~25 C").
 *
 * Cost per tick: O(T) — extremely light. T ~ 30 stumps by default.
 *
 * C++14 only.
 *****************************************************************************/

#include "learner.h"
#include "online_stats.h"

#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <vector>

namespace sample {
namespace online {


class OnlineGBT : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count (11) — the ONLY inputs
     * @param num_stumps    ensemble size T
     * @param shrinkage     learning rate (boosting step), e.g. 0.1
     * @param leaf_lr       online leaf-value EMA rate
     * @param norm_warmup   ticks to settle the online normaliser
     * @param seed          RNG seed for feature assignment
     */
    OnlineGBT(int    num_features,
                       int    num_stumps  = 30,
                       double shrinkage   = 0.1,
                       double leaf_lr     = 0.05,
                       int    norm_warmup = 16,
                       unsigned seed      = 12345u)
      : nu_(num_features),
        T_(static_cast<std::size_t>(num_stumps)),
        shrinkage_(shrinkage),
        leaf_lr_(leaf_lr),
        norm_warmup_(norm_warmup),
        u_stats_(static_cast<std::size_t>(num_features))
    {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> feat(0, num_features - 1);

        stumps_.resize(T_);
        for (std::size_t t = 0; t < T_; ++t)
        {
            stumps_[t].feature   = feat(rng);
            stumps_[t].threshold = 0.0;   // normalised feature → centre at 0
            stumps_[t].leaf_lo   = 0.0;
            stumps_[t].leaf_hi   = 0.0;
        }
        x_norm_.assign(static_cast<std::size_t>(num_features), 0.0);
    }

    // ── ILearner interface ───────────────────────────────────────────────
    void push(const std::vector<double>& raw) override
    {
        u_raw_ = raw;
        u_stats_.update(raw);
        u_stats_.normalise(raw, x_norm_);
        have_input_ = true;
    }

    bool ready() const override
    {
        return have_input_ && (u_stats_.count() >= static_cast<std::size_t>(norm_warmup_));
    }

    double predict() override
    {
        last_pred_ = y_stats_.denormalise(raw_score(x_norm_));
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_; }
    std::string backend_name() const override { return "Online-GBT"; }

    // ── online boosting update ─────────────────────────────────────────────
    void update(double y_true)
    {
        if (ready())
        {
            const double y_norm = y_stats_.normalise(y_true);

            // Sequential residual fitting: each stump fits the residual left
            // by the base + all stumps before it.
            double f = base_;
            double residual = y_norm - f;

            for (std::size_t t = 0; t < T_; ++t)
            {
                Stump& s = stumps_[t];
                const double xf   = x_norm_[static_cast<std::size_t>(s.feature)];
                const bool   hi   = (xf >= s.threshold);
                double&      leaf = hi ? s.leaf_hi : s.leaf_lo;

                // online leaf update toward shrinkage * residual
                const double target = shrinkage_ * residual;
                leaf += leaf_lr_ * (target - leaf);

                // adapt threshold toward the running mean of this feature
                // (normalised features have mean ~0, so this gently re-centres)
                s.threshold += 0.001 * (0.0 - s.threshold);

                // subtract this stump's contribution from the residual
                const double contrib = hi ? s.leaf_hi : s.leaf_lo;
                f        += contrib;
                residual  = y_norm - f;
            }

            // update base level (EMA of target)
            base_ += leaf_lr_ * (y_norm - base_);
        }
        y_stats_.update(y_true);
    }

    // ── diagnostics ────────────────────────────────────────────────────────
    std::size_t num_stumps() const { return T_; }

private:
    struct Stump
    {
        int    feature;
        double threshold;
        double leaf_lo;
        double leaf_hi;
    };

    double raw_score(const std::vector<double>& x) const
    {
        double f = base_;
        for (std::size_t t = 0; t < T_; ++t)
        {
            const Stump& s = stumps_[t];
            const double xf = x[static_cast<std::size_t>(s.feature)];
            f += (xf >= s.threshold) ? s.leaf_hi : s.leaf_lo;
        }
        return f;
    }

    int         nu_;
    std::size_t T_;
    double      shrinkage_;
    double      leaf_lr_;
    int         norm_warmup_;

    bool   have_input_ = false;
    double last_pred_  = 0.0;
    double base_       = 0.0;

    RunningScalar y_stats_;
    RunningVector u_stats_;

    std::vector<Stump>  stumps_;
    std::vector<double> u_raw_;
    std::vector<double> x_norm_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_ONLINE_GBT_H
