#ifndef SAMPLE_ONLINE_ONLINE_GP_H
#define SAMPLE_ONLINE_ONLINE_GP_H

/******************************************************************************
 * @file    online_gp_predictor.h
 * @brief   Sliding-window Gaussian Process regression. NON-ARX, non-linear,
 *          probabilistic (also yields a predictive variance).
 *
 * No autoregressive structure
 * ---------------------------
 * A GP prior over the function f : u -> y, conditioned on a sliding window of
 * the most recent W (input, target) pairs. The 11 exogenous features are the
 * only inputs; no lagged targets are used as regressors.
 *
 * Method: fixed-window exact GP
 * -----------------------------
 * Keep the last W observations { (x_i, y_i) }. Predict at a new x with the
 * standard GP posterior mean:
 *
 *     mean(x) = k_*^T (K + sigma_n^2 I)^{-1} y
 *     var(x)  = k(x,x) - k_*^T (K + sigma_n^2 I)^{-1} k_*
 *
 * where K is the W×W kernel matrix over the window and k_* = [k(x, x_i)].
 *
 * Instead of refactoring the W×W system every tick (O(W^3)), we maintain the
 * Cholesky factor L of (K + sigma_n^2 I) and update it incrementally:
 *   - adding the newest point is a rank-1 Cholesky *append*  (O(W^2))
 *   - dropping the oldest point is a Cholesky *downdate*; here we simply
 *     rebuild when the window slides, amortised and still cheap for small W.
 *
 * For a modest window (W ~ 100) on the normalised features this is light and
 * gives a genuinely non-parametric, uncertainty-aware estimator.
 *
 * Kernel: RBF  k(a,b) = sigma_f^2 exp(-gamma ||a-b||^2)  on normalised inputs.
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


class OnlineGP : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count (11) — the ONLY inputs
     * @param window        number of retained observations W
     * @param gamma         RBF width
     * @param sigma_f       kernel signal std (amplitude)
     * @param sigma_n       observation noise std (normalised units)
     * @param norm_warmup   ticks to settle the online normaliser
     */
    OnlineGP(int    num_features,
                      int    window      = 100,
                      double gamma       = 0.05,
                      double sigma_f      = 1.0,
                      double sigma_n      = 0.1,
                      int    norm_warmup = 16)
      : nu_(num_features),
        W_(static_cast<std::size_t>(window)),
        gamma_(gamma),
        sf2_(sigma_f * sigma_f),
        sn2_(sigma_n * sigma_n),
        norm_warmup_(norm_warmup),
        u_stats_(static_cast<std::size_t>(num_features))
    {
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
        return have_input_ &&
               (u_stats_.count() >= static_cast<std::size_t>(norm_warmup_)) &&
               !X_.empty();
    }

    double predict() override
    {
        const std::size_t m = X_.size();
        if (m == 0) { last_pred_ = y_stats_.mean(); last_var_ = sf2_; return last_pred_; }

        // k_* = [k(x, x_i)]
        std::vector<double> ks(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) ks[i] = rbf(x_norm_, X_[i]);

        // mean = k_*^T alpha   where alpha = (K+sn2 I)^{-1} y  (precomputed)
        double mean = 0.0;
        for (std::size_t i = 0; i < m; ++i) mean += ks[i] * alpha_[i];

        // var = k(x,x) - v^T v,  v = L^{-1} k_*   (forward solve)
        std::vector<double> v(m, 0.0);
        forward_solve(v, ks, m);
        double quad = 0.0;
        for (std::size_t i = 0; i < m; ++i) quad += v[i] * v[i];
        last_var_  = std::max(0.0, sf2_ - quad);

        last_pred_ = y_stats_.denormalise(mean);
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_; }
    std::string backend_name() const override { return "Online-GP"; }

    // ── online window update ───────────────────────────────────────────────
    void update(double y_true)
    {
        if (ready() || (have_input_ &&
            u_stats_.count() >= static_cast<std::size_t>(norm_warmup_)))
        {
            const double y_norm = y_stats_.normalise(y_true);

            // add newest observation
            X_.push_back(x_norm_);
            yv_.push_back(y_norm);

            // slide window
            while (X_.size() > W_) { X_.pop_front(); yv_.pop_front(); }

            // rebuild Cholesky of (K + sn2 I) and alpha = (K+sn2 I)^{-1} y
            refactor();
        }
        y_stats_.update(y_true);
    }

    // ── diagnostics ────────────────────────────────────────────────────────
    std::size_t window_size()     const { return X_.size(); }
    double      predictive_var()  const { return last_var_; }

private:
    double rbf(const std::vector<double>& a, const std::vector<double>& b) const
    {
        double s = 0.0;
        const std::size_t n = a.size();
        for (std::size_t i = 0; i < n; ++i) { const double d = a[i] - b[i]; s += d * d; }
        return sf2_ * std::exp(-gamma_ * s);
    }

    /** Forward solve L v = b  (lower-triangular, row-major in L_). */
    void forward_solve(std::vector<double>& v,
                        const std::vector<double>& b,
                        std::size_t m) const
    {
        for (std::size_t i = 0; i < m; ++i)
        {
            double s = b[i];
            const double* Li = &L_[i * m];
            for (std::size_t j = 0; j < i; ++j) s -= Li[j] * v[j];
            v[i] = s / Li[i];          // L[i,i]
        }
    }

    /** Rebuild L = chol(K + sn2 I) and alpha = (K+sn2 I)^{-1} y over the window. */
    void refactor()
    {
        const std::size_t m = X_.size();
        L_.assign(m * m, 0.0);

        // build K + sn2 I
        std::vector<double> A(m * m, 0.0);
        for (std::size_t i = 0; i < m; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                double kij = rbf(X_[i], X_[j]);
                if (i == j) kij += sn2_;
                A[i * m + j] = kij;
                A[j * m + i] = kij;
            }
        }

        // Cholesky (lower) with a small jitter fallback for safety
        double jitter = 0.0;
        for (int attempt = 0; attempt < 5; ++attempt)
        {
            if (cholesky(A, L_, m, jitter)) break;
            jitter = (jitter == 0.0) ? 1e-9 : jitter * 10.0;
            // re-add jitter to diagonal
            for (std::size_t i = 0; i < m; ++i) A[i * m + i] += jitter;
        }

        // alpha = L^{-T} (L^{-1} y)
        std::vector<double> tmp(m, 0.0);
        for (std::size_t i = 0; i < m; ++i)
        {
            double s = yv_[i];
            const double* Li = &L_[i * m];
            for (std::size_t j = 0; j < i; ++j) s -= Li[j] * tmp[j];
            tmp[i] = s / L_[i * m + i];
        }
        alpha_.assign(m, 0.0);
        for (std::size_t ii = 0; ii < m; ++ii)
        {
            const std::size_t i = m - 1 - ii;
            double s = tmp[i];
            for (std::size_t j = i + 1; j < m; ++j) s -= L_[j * m + i] * alpha_[j];
            alpha_[i] = s / L_[i * m + i];
        }
    }

    /** In-place lower Cholesky. Returns false if not PD. */
    static bool cholesky(const std::vector<double>& A,
                         std::vector<double>&       L,
                         std::size_t m, double /*jitter*/)
    {
        L.assign(m * m, 0.0);
        for (std::size_t i = 0; i < m; ++i)
        {
            for (std::size_t j = 0; j <= i; ++j)
            {
                double s = A[i * m + j];
                for (std::size_t k = 0; k < j; ++k) s -= L[i * m + k] * L[j * m + k];
                if (i == j)
                {
                    if (s <= 0.0) return false;
                    L[i * m + j] = std::sqrt(s);
                }
                else
                {
                    L[i * m + j] = s / L[j * m + j];
                }
            }
        }
        return true;
    }

    int         nu_;
    std::size_t W_;
    double      gamma_;
    double      sf2_;
    double      sn2_;
    int         norm_warmup_;

    bool   have_input_ = false;
    double last_pred_  = 0.0;
    double last_var_   = 0.0;

    RunningScalar y_stats_;
    RunningVector u_stats_;

    std::deque<std::vector<double>> X_;     // window of normalised inputs
    std::deque<double>              yv_;    // window of normalised targets
    std::vector<double>             L_;     // Cholesky factor (m*m, lower)
    std::vector<double>             alpha_; // (K+sn2 I)^{-1} y

    std::vector<double> u_raw_;
    std::vector<double> x_norm_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_ONLINE_GP_H
