#ifndef SAMPLE_ONLINE_HEDGE_ENSEMBLE_H
#define SAMPLE_ONLINE_HEDGE_ENSEMBLE_H

/******************************************************************************
 * @file    hedge_ensemble_predictor.h
 * @brief   Online ensemble of cheap experts combined with the Hedge /
 *          exponentiated-gradient (EG) algorithm.
 *
 * Idea
 * ----
 * Rather than one parametric model, run several trivial "experts" and let an
 * online weighting algorithm decide who to trust. The weights adapt every
 * tick based on each expert's recent squared error, so the ensemble follows
 * whichever expert is currently best — naturally handling Tetuan's regime
 * changes (weekday/weekend, day/night, season).
 *
 * Experts (all O(1) per tick, all autoregressive or seasonal)
 * -----------------------------------------------------------
 *   E0  Persistence:        yhat = y(t-1)
 *   E1  Daily-seasonal:     yhat = y(t-144)      (144 ticks = 24h @ 10min)
 *   E2  Weekly-seasonal:    yhat = y(t-1008)     (1008 ticks = 7 days)
 *   E3  Drift/Holt trend:   yhat = level + slope (double-exponential smoothing)
 *   E4  Hour-of-day mean:   yhat = running mean of y bucketed by hour index
 *
 * Hedge update (after y(t) arrives)
 * ---------------------------------
 *   loss_k  = (yhat_k - y)^2   (normalised by running target variance)
 *   w_k    *= exp(-eta * loss_k)
 *   renormalise w so sum(w) = 1
 *
 * Final prediction = sum_k w_k * yhat_k   (convex combination, in Watts).
 *
 * The hour-of-day expert needs the hour index. We recover it from the two
 * cyclical features hour_sin (idx 5) and hour_cos (idx 6):
 *     hour = round( atan2(sin,cos)/(2pi) * 24 ) mod 24
 *
 * C++14 only.
 *****************************************************************************/

#include "learner.h"
#include "online_stats.h"

#include <cmath>
#include <cstddef>
#include <deque>
#include <string>
#include <vector>

namespace sample {
namespace online {


class HedgeEnsemble : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count (11)
     * @param eta           Hedge learning rate (> 0); 1.0 is a sane default
     * @param daily_lag     ticks per day   (Tetuan 10-min sampling → 144)
     * @param weekly_lag    ticks per week  (→ 1008)
     * @param hour_sin_idx  index of hour_sin in the feature vector (default 5)
     * @param hour_cos_idx  index of hour_cos in the feature vector (default 6)
     */
    HedgeEnsemble(int    num_features,
                           double eta          = 1.0,
                           int    daily_lag    = 144,
                           int    weekly_lag   = 1008,
                           int    hour_sin_idx = 5,
                           int    hour_cos_idx = 6)
      : nu_(num_features),
        eta_(eta),
        daily_lag_(daily_lag),
        weekly_lag_(weekly_lag),
        hsin_(hour_sin_idx),
        hcos_(hour_cos_idx),
        w_(kNumExperts, 1.0 / kNumExperts),
        yhat_(kNumExperts, 0.0),
        hour_sum_(24, 0.0),
        hour_cnt_(24, 0)
    {}

    bool is_autoregressive() const override { return true; }

    
    // ── ILearner interface ───────────────────────────────────────────────
    void push(const std::vector<double>& raw) override
    {
        u_raw_ = raw;
        cur_hour_ = recover_hour(raw);
        ++pushes_;
    }

    bool ready() const override
    {
        // need at least one past value + a little normaliser warm-up
        return (y_hist_.size() >= 1) && (y_stats_.count() >= 8);
    }

    double predict() override
    {
        compute_expert_predictions();
        double blend = 0.0;
        for (std::size_t k = 0; k < kNumExperts; ++k) blend += w_[k] * yhat_[k];
        last_pred_ = blend;
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_; }
    std::string backend_name() const override { return "Hedge-Ensemble"; }

    // ── online Hedge update ────────────────────────────────────────────────
    void update(double y_true)
    {
        // experts already populated by the predict() of this tick
        const double var = y_stats_.std() * y_stats_.std();
        const double scale = (var > 1e-9) ? var : 1e-9;

        double wsum = 0.0;
        for (std::size_t k = 0; k < kNumExperts; ++k)
        {
            const double diff = yhat_[k] - y_true;
            const double loss = (diff * diff) / scale;     // scale-free loss
            w_[k] *= std::exp(-eta_ * loss);
            if (w_[k] < kFloor) w_[k] = kFloor;             // avoid underflow
            wsum += w_[k];
        }
        for (std::size_t k = 0; k < kNumExperts; ++k) w_[k] /= wsum;

        // update Holt trend (E3) state
        update_holt(y_true);

        // update hour-of-day bucket mean (E4)
        if (cur_hour_ >= 0 && cur_hour_ < 24)
        {
            hour_sum_[static_cast<std::size_t>(cur_hour_)] += y_true;
            hour_cnt_[static_cast<std::size_t>(cur_hour_)] += 1;
        }

        // fold into history + normaliser
        y_stats_.update(y_true);
        y_hist_.push_front(y_true);
        const std::size_t cap = static_cast<std::size_t>(weekly_lag_) + 2;
        while (y_hist_.size() > cap) y_hist_.pop_back();
    }

    // ── diagnostics ────────────────────────────────────────────────────────
    const std::vector<double>& weights() const { return w_; }
    static std::size_t         num_experts()    { return kNumExperts; }

private:
    static constexpr std::size_t kNumExperts = 5;
    static constexpr double      kFloor      = 1e-12;

    double y_at(int lag) const   // lag>=1 → y(t-lag); fallback to most recent
    {
        const std::size_t i = static_cast<std::size_t>(lag - 1);
        if (i < y_hist_.size()) return y_hist_[i];
        if (!y_hist_.empty())   return y_hist_.back();
        return y_stats_.mean();
    }

    void compute_expert_predictions()
    {
        yhat_[0] = y_at(1);                 // persistence
        yhat_[1] = y_at(daily_lag_);        // daily seasonal
        yhat_[2] = y_at(weekly_lag_);       // weekly seasonal
        yhat_[3] = holt_init_ ? (level_ + slope_) : y_at(1);   // Holt trend
        yhat_[4] = hour_mean(cur_hour_);    // hour-of-day mean
    }

    double hour_mean(int h) const
    {
        if (h < 0 || h >= 24) return y_stats_.mean();
        const std::size_t i = static_cast<std::size_t>(h);
        if (hour_cnt_[i] == 0) return y_stats_.mean();
        return hour_sum_[i] / static_cast<double>(hour_cnt_[i]);
    }

    void update_holt(double y)
    {
        const double a = 0.2, b = 0.1;      // level / trend smoothing
        if (!holt_init_) { level_ = y; slope_ = 0.0; holt_init_ = true; return; }
        const double prev_level = level_;
        level_ = a * y + (1.0 - a) * (level_ + slope_);
        slope_ = b * (level_ - prev_level) + (1.0 - b) * slope_;
    }

    int recover_hour(const std::vector<double>& u) const
    {
        const std::size_t si = static_cast<std::size_t>(hsin_);
        const std::size_t ci = static_cast<std::size_t>(hcos_);
        if (si >= u.size() || ci >= u.size()) return -1;
        double ang = std::atan2(u[si], u[ci]);          // [-pi, pi]
        if (ang < 0) ang += 2.0 * M_PI;
        int h = static_cast<int>(std::lround(ang / (2.0 * M_PI) * 24.0)) % 24;
        return h;
    }

    int    nu_;
    double eta_;
    int    daily_lag_;
    int    weekly_lag_;
    int    hsin_;
    int    hcos_;

    double      last_pred_ = 0.0;
    std::size_t pushes_    = 0;
    int         cur_hour_  = -1;

    RunningScalar y_stats_;
    std::deque<double>   y_hist_;        // y_hist_[0] = y(t-1)

    std::vector<double>  w_;
    std::vector<double>  yhat_;
    std::vector<double>  u_raw_;

    // Holt trend state
    bool   holt_init_ = false;
    double level_     = 0.0;
    double slope_     = 0.0;

    // hour-of-day buckets
    std::vector<double>      hour_sum_;
    std::vector<std::size_t> hour_cnt_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_HEDGE_ENSEMBLE_H
