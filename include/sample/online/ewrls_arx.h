#ifndef SAMPLE_ONLINE_EWRLS_ARX_H
#define SAMPLE_ONLINE_EWRLS_ARX_H

/******************************************************************************
 * @file    ewrls_arx_predictor.h
 * @brief   Exponentially-Weighted Recursive-Least-Squares ARX predictor.
 *
 * Same ARX regressor as NLMS, but solved with RLS and a forgetting factor
 * lambda < 1. RLS converges far faster than NLMS and the forgetting factor
 * lets the model track the slow seasonal drift in Tetuan power demand
 * (summer A/C vs winter heating) without ever retraining offline.
 *
 * Regressor (normalised)
 * ----------------------
 *   phi(t) = [ y_n(t-1)..y_n(t-na),  u_n(t)[0..nu-1],  1 ]   (d = na+nu+1)
 *
 * RLS recursion with forgetting (after y(t) arrives)
 * --------------------------------------------------
 *   e     = y_n(t) - theta^T phi
 *   k     = P phi / (lambda + phi^T P phi)
 *   theta = theta + k e
 *   P     = (P - k phi^T P) / lambda
 *
 * P is the d x d inverse-correlation matrix, initialised P = delta^-1 I.
 * Cost is O(d^2) per tick — for d ~ 16 this is ~256 mults, trivially light.
 *
 * C++14 only. Dense matrix stored row-major in a flat std::vector<double>.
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


class EWRLSARX : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count (11)
     * @param na            autoregressive lags of target
     * @param lambda        forgetting factor in (0,1]; 0.999 ≈ slow drift
     * @param delta         P-matrix init scale (P = I/delta); small = aggressive
     * @param norm_warmup   ticks to let the online normaliser settle
     */
    EWRLSARX(int    num_features,
                      int    na          = 4,
                      double lambda      = 0.999,
                      double delta       = 1e-2,
                      int    norm_warmup = 16)
      : nu_(num_features),
        na_(na),
        lambda_(lambda),
        delta_(delta),
        norm_warmup_(norm_warmup),
        u_stats_(static_cast<std::size_t>(num_features))
    {
        dim_ = static_cast<std::size_t>(na_ + nu_ + 1);
        theta_.assign(dim_, 0.0);
        phi_.assign(dim_, 0.0);
        u_norm_.assign(static_cast<std::size_t>(nu_), 0.0);
        Pk_.assign(dim_, 0.0);
        Pphi_.assign(dim_, 0.0);

        // P = (1/delta) I
        P_.assign(dim_ * dim_, 0.0);
        for (std::size_t i = 0; i < dim_; ++i) P_[i * dim_ + i] = 1.0 / delta_;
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
        double acc = 0.0;
        for (std::size_t i = 0; i < dim_; ++i) acc += theta_[i] * phi_[i];
        last_pred_ = y_stats_.denormalise(acc);
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_; }
    std::string backend_name() const override { return "EW-RLS-ARX"; }

    // ── online RLS update ──────────────────────────────────────────────────
    void update(double y_true)
    {
        // Skip the RLS step during warm-up (unsettled normaliser); always fold
        // the observation into history/normaliser.
        if (ready())
        {
            build_phi();
            const double y_norm = y_stats_.normalise(y_true);

            // Pphi = P * phi          (O(d^2))
            for (std::size_t i = 0; i < dim_; ++i)
            {
                double s = 0.0;
                const double* Prow = &P_[i * dim_];
                for (std::size_t j = 0; j < dim_; ++j) s += Prow[j] * phi_[j];
                Pphi_[i] = s;
            }

            // denom = lambda + phi^T P phi
            double denom = lambda_;
            for (std::size_t i = 0; i < dim_; ++i) denom += phi_[i] * Pphi_[i];

            // gain k = Pphi / denom
            for (std::size_t i = 0; i < dim_; ++i) Pk_[i] = Pphi_[i] / denom;

            // error and theta update
            double yhat = 0.0;
            for (std::size_t i = 0; i < dim_; ++i) yhat += theta_[i] * phi_[i];
            const double e = y_norm - yhat;
            for (std::size_t i = 0; i < dim_; ++i) theta_[i] += Pk_[i] * e;

            // P = (P - k (Pphi)^T) / lambda
            const double inv_lambda = 1.0 / lambda_;
            for (std::size_t i = 0; i < dim_; ++i)
            {
                const double ki = Pk_[i];
                double* Prow = &P_[i * dim_];
                for (std::size_t j = 0; j < dim_; ++j)
                    Prow[j] = (Prow[j] - ki * Pphi_[j]) * inv_lambda;
            }
        }

        // fold true value into history + normaliser
        y_stats_.update(y_true);
        y_hist_.push_front(y_true);
        while (y_hist_.size() > static_cast<std::size_t>(na_)) y_hist_.pop_back();

        rebuild_phi_ = true;
    }

    // ── diagnostics ────────────────────────────────────────────────────────
    const std::vector<double>& theta() const { return theta_; }
    std::size_t                dim()   const { return dim_; }

private:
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

    int    nu_;
    int    na_;
    double lambda_;
    double delta_;
    int    norm_warmup_;

    std::size_t dim_         = 0;
    bool        rebuild_phi_ = true;
    double      last_pred_   = 0.0;

    RunningScalar y_stats_;
    RunningVector u_stats_;

    std::vector<double> theta_;
    std::vector<double> phi_;
    std::vector<double> u_raw_;
    std::vector<double> u_norm_;
    std::vector<double> P_;       // d*d row-major
    std::vector<double> Pphi_;    // scratch
    std::vector<double> Pk_;      // scratch (gain)
    std::deque<double>  y_hist_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_EWRLS_ARX_H
