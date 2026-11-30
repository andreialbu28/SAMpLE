#ifndef SAMPLE_ONLINE_GHMM_REGIME_H
#define SAMPLE_ONLINE_GHMM_REGIME_H

/******************************************************************************
 * @file    ghmm_regime_predictor.h
 * @brief   Online Gaussian Hidden-Markov-Model regime predictor with a
 *          per-state linear ARX expert.
 *
 * Motivation
 * ----------
 * Tetuan power demand switches between latent regimes (e.g. low overnight,
 * morning ramp, midday A/C peak, evening peak). A single linear model
 * averages these; a regime-switching model keeps one cheap linear expert
 * per hidden state and lets an online HMM decide which is active.
 *
 * Components
 * ----------
 *  - S hidden states. Each state s owns:
 *       * a Gaussian emission over the *normalised target* y_n:  N(mu_s, var_s)
 *       * a linear ARX expert theta_s solved by per-state NLMS
 *  - A row-stochastic transition matrix A (S x S), updated online.
 *  - A forward "belief" vector b(t) = P(state = s | observations up to t),
 *    propagated by the standard HMM filter:
 *        pred_belief = A^T b
 *        b_s        ∝ pred_belief_s * N(y_n ; mu_s, var_s)
 *
 * Prediction (before y(t) is known)
 * ----------------------------------
 *   prior_s   = (A^T b)_s
 *   yhat_norm = sum_s prior_s * (theta_s^T phi)
 *   yhat      = denormalise(yhat_norm)
 *
 * Online learning (after y(t) arrives)
 * ------------------------------------
 *   1. compute responsibilities (posterior b given y_n)
 *   2. NLMS-update each theta_s with weight = b_s
 *   3. update each (mu_s, var_s) by belief-weighted Welford-style EMA
 *   4. update transition counts A using b(t-1) outer b(t), row-normalise
 *
 * This is an online / filtering approximation of Baum-Welch — no backward
 * pass, no full EM — so it stays O(S^2 + S*d) per tick. For S=3, d~16 that
 * is a few hundred flops: still a "light" model.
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


class GHMMRegime : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count (11)
     * @param num_states    hidden regimes S (3 is a good default for Tetuan)
     * @param na            autoregressive lags
     * @param mu_step       per-state NLMS step
     * @param norm_warmup   normaliser warm-up ticks
     */
    GHMMRegime(int    num_features,
                        int    num_states  = 3,
                        int    na          = 3,
                        double mu_step      = 0.4,
                        int    norm_warmup = 24)
      : nu_(num_features),
        S_(static_cast<std::size_t>(num_states)),
        na_(na),
        mu_(mu_step),
        norm_warmup_(norm_warmup),
        u_stats_(static_cast<std::size_t>(num_features))
    {
        dim_ = static_cast<std::size_t>(na_ + nu_ + 1);
        phi_.assign(dim_, 0.0);
        u_norm_.assign(static_cast<std::size_t>(nu_), 0.0);

        theta_.assign(S_, std::vector<double>(dim_, 0.0));
        mu_s_.assign(S_, 0.0);
        var_s_.assign(S_, 1.0);
        belief_.assign(S_, 1.0 / static_cast<double>(S_));
        prior_.assign(S_, 1.0 / static_cast<double>(S_));
        resp_.assign(S_, 0.0);

        // spread initial state means so states differentiate quickly
        for (std::size_t s = 0; s < S_; ++s)
            mu_s_[s] = -1.0 + 2.0 * (static_cast<double>(s) /
                                     std::max<std::size_t>(1, S_ - 1));

        // transition matrix: sticky diagonal
        A_.assign(S_ * S_, 0.0);
        for (std::size_t i = 0; i < S_; ++i)
            for (std::size_t j = 0; j < S_; ++j)
                A_[i * S_ + j] = (i == j) ? 0.9
                                          : 0.1 / static_cast<double>(S_ - 1);

        // transition counts (for online re-estimation), seeded with the prior
        Acount_.assign(S_ * S_, 1.0);
    }

    bool is_autoregressive() const override { return true; }

    
    // ── ILearner interface ───────────────────────────────────────────────
    void push(const std::vector<double>& raw) override
    {
        u_raw_ = raw;
        u_stats_.update(raw);
        rebuild_phi_ = true;
    }

    bool ready() const override
    {
        const std::size_t need =
            static_cast<std::size_t>(na_) + static_cast<std::size_t>(norm_warmup_);
        return (y_hist_.size() >= static_cast<std::size_t>(na_)) &&
               (y_stats_.count() >= need);
    }

    double predict() override
    {
        build_phi();

        // prior_s = (A^T belief)_s
        for (std::size_t s = 0; s < S_; ++s)
        {
            double acc = 0.0;
            for (std::size_t i = 0; i < S_; ++i) acc += A_[i * S_ + s] * belief_[i];
            prior_[s] = acc;
        }

        // belief-weighted blend of per-state linear predictions (norm space)
        double yhat_norm = 0.0;
        for (std::size_t s = 0; s < S_; ++s)
            yhat_norm += prior_[s] * dot(theta_[s], phi_);

        last_pred_ = y_stats_.denormalise(yhat_norm);
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_; }
    std::string backend_name() const override { return "GHMM-Regime"; }

    // ── online filtering + learning ────────────────────────────────────────
    void update(double y_true)
    {
        // Skip filtering/learning during warm-up; always fold stats + history.
        if (ready())
        {
            build_phi();
            const double y_norm = y_stats_.normalise(y_true);

            // 1. responsibilities: resp_s ∝ prior_s * N(y_norm; mu_s, var_s)
            double zsum = 0.0;
            for (std::size_t s = 0; s < S_; ++s)
            {
                const double g = gaussian(y_norm, mu_s_[s], var_s_[s]);
                resp_[s] = prior_[s] * g + 1e-300;
                zsum += resp_[s];
            }
            for (std::size_t s = 0; s < S_; ++s) resp_[s] /= zsum;

            // 2. per-state NLMS update, weighted by responsibility
            double pnorm2 = 0.0;
            for (std::size_t i = 0; i < dim_; ++i) pnorm2 += phi_[i] * phi_[i];
            const double base_gain = mu_ / (1e-6 + pnorm2);

            for (std::size_t s = 0; s < S_; ++s)
            {
                const double e = y_norm - dot(theta_[s], phi_);
                const double g = base_gain * resp_[s];
                for (std::size_t i = 0; i < dim_; ++i) theta_[s][i] += g * e * phi_[i];
            }

            // 3. emission updates (belief-weighted EMA)
            const double rate = 0.02;
            for (std::size_t s = 0; s < S_; ++s)
            {
                const double w = resp_[s];
                const double dmu = y_norm - mu_s_[s];
                mu_s_[s]  += rate * w * dmu;
                const double dv = dmu * dmu - var_s_[s];
                var_s_[s] += rate * w * dv;
                if (var_s_[s] < 1e-4) var_s_[s] = 1e-4;
            }

            // 4. transition counts from previous belief → current responsibilities
            if (have_prev_belief_)
            {
                for (std::size_t i = 0; i < S_; ++i)
                    for (std::size_t j = 0; j < S_; ++j)
                        Acount_[i * S_ + j] += prev_belief_[i] * resp_[j];
                for (std::size_t i = 0; i < S_; ++i)
                {
                    double rsum = 0.0;
                    for (std::size_t j = 0; j < S_; ++j) rsum += Acount_[i * S_ + j];
                    for (std::size_t j = 0; j < S_; ++j)
                        A_[i * S_ + j] = Acount_[i * S_ + j] / rsum;
                }
            }

            // advance belief
            prev_belief_      = belief_;
            belief_           = resp_;
            have_prev_belief_ = true;
        }

        // fold true value into history + normaliser
        y_stats_.update(y_true);
        y_hist_.push_front(y_true);
        while (y_hist_.size() > static_cast<std::size_t>(na_)) y_hist_.pop_back();

        rebuild_phi_ = true;
    }

    // ── diagnostics ────────────────────────────────────────────────────────
    std::size_t                num_states() const { return S_; }
    const std::vector<double>& belief()     const { return belief_; }

private:
    static double dot(const std::vector<double>& a, const std::vector<double>& b)
    {
        double s = 0.0;
        const std::size_t n = a.size();
        for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
        return s;
    }

    static double gaussian(double x, double mean, double var)
    {
        const double d = x - mean;
        return std::exp(-0.5 * d * d / var) / std::sqrt(2.0 * M_PI * var);
    }

    void build_phi()
    {
        if (!rebuild_phi_) return;
        std::size_t k = 0;
        for (int l = 0; l < na_; ++l)
        {
            const double y_lag = (static_cast<std::size_t>(l) < y_hist_.size())
                                 ? y_hist_[static_cast<std::size_t>(l)] : 0.0;
            phi_[k++] = (y_hist_.empty() ? 0.0 : y_stats_.normalise(y_lag));
        }
        u_stats_.normalise(u_raw_, u_norm_);
        for (int j = 0; j < nu_; ++j) phi_[k++] = u_norm_[static_cast<std::size_t>(j)];
        phi_[k++] = 1.0;
        rebuild_phi_ = false;
    }

    int         nu_;
    std::size_t S_;
    int         na_;
    double      mu_;
    int         norm_warmup_;

    std::size_t dim_         = 0;
    bool        rebuild_phi_ = true;
    double      last_pred_   = 0.0;

    RunningScalar y_stats_;
    RunningVector u_stats_;

    std::vector<std::vector<double>> theta_;   // S × dim
    std::vector<double>              mu_s_;     // S
    std::vector<double>              var_s_;    // S
    std::vector<double>              A_;        // S*S transition (row-stochastic)
    std::vector<double>              Acount_;   // S*S online counts
    std::vector<double>              belief_;   // S
    std::vector<double>              prev_belief_;
    std::vector<double>              prior_;    // S
    std::vector<double>              resp_;     // S
    bool                             have_prev_belief_ = false;

    std::vector<double> phi_;
    std::vector<double> u_raw_;
    std::vector<double> u_norm_;
    std::deque<double>  y_hist_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_GHMM_REGIME_H
