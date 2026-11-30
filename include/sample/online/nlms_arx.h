#ifndef SAMPLE_ONLINE_NLMS_ARX_H
#define SAMPLE_ONLINE_NLMS_ARX_H

/******************************************************************************
 * @file    nlms_arx_predictor.h
 * @brief   Online Normalized Least-Mean-Squares ARX predictor.
 *
 * The lightest of the online backends: O(d) work per tick (no covariance
 * matrix). A solid, numerically robust baseline for the Tetuan power signal.
 *
 * Model
 * -----
 * Autoregressive-with-exogenous-inputs (ARX) on the *normalised* signals:
 *
 *   yhat_norm(t) = theta^T phi(t)
 *
 *   phi(t) = [ y_n(t-1) .. y_n(t-na),          (na autoregressive lags)
 *              u_n(t)[0] .. u_n(t)[nu-1],       (nu exogenous features)
 *              1.0 ]                            (bias)
 *
 * where y_n / u_n are z-scored by the online RunningScalar / RunningVector.
 *
 * NLMS update (after the true y(t) arrives)
 * -----------------------------------------
 *   e        = y_n(t) - yhat_norm(t)
 *   theta   += (mu / (eps + ||phi||^2)) * e * phi
 *
 * The normalisation of the step by ||phi||^2 makes the learning rate
 * scale-invariant and is what gives NLMS its stability over plain LMS.
 *
 * Lifecycle (matches arx/rff estimators)
 * --------------------------------------
 *   push(u)        store exogenous features, fold into normaliser, build phi
 *   ready()        true once enough history + normaliser warm-up
 *   predict()      theta^T phi, denormalised to Watts
 *   update(y)      fold y into normaliser, NLMS step, push y into AR history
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


class NLMSARX : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count
     * @param na            number of autoregressive lags of the target
     * @param mu            NLMS step size in (0, 2); 0.5 is a safe default
     * @param norm_warmup   extra ticks to let the online normaliser settle
     */

    bool is_autoregressive() const override { return true; }

    
    NLMSARX(int    num_features,
                     int    na          = 4,
                     double mu          = 0.5,
                     int    norm_warmup = 16)
      : nu_(num_features),
        na_(na),
        mu_(mu),
        norm_warmup_(norm_warmup),
        y_stats_(),
        u_stats_(static_cast<std::size_t>(num_features))
    {
        dim_   = static_cast<std::size_t>(na_ + nu_ + 1);  // +1 bias
        theta_.assign(dim_, 0.0);
        phi_.assign(dim_, 0.0);
        u_norm_.assign(static_cast<std::size_t>(nu_), 0.0);
    }

    // ── ILearner interface ───────────────────────────────────────────────
    void push(const std::vector<double>& raw) override
    {
        u_raw_ = raw;
        u_stats_.update(raw);
        ++pushes_;
        rebuild_phi_ = true;     // phi must be recomputed before predict()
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
        last_pred_ = y_stats_.denormalise(acc);   // back to Watts
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_; }
    std::string backend_name() const override { return "NLMS-ARX"; }

    // ── online learning step ───────────────────────────────────────────────
    void update(double y_true)
    {
        // Apply the NLMS gradient step ONLY when the model is ready: during
        // warm-up the online normaliser is still settling and a step would be
        // computed against an unreliable z-score, which can diverge. We still
        // fold the observation into history/normaliser every tick.
        if (ready())
        {
            build_phi();
            const double y_norm    = y_stats_.normalise(y_true);
            double       yhat_norm = 0.0;
            for (std::size_t i = 0; i < dim_; ++i) yhat_norm += theta_[i] * phi_[i];

            const double e = y_norm - yhat_norm;

            double pnorm2 = 0.0;
            for (std::size_t i = 0; i < dim_; ++i) pnorm2 += phi_[i] * phi_[i];

            const double gain = mu_ / (kEps + pnorm2);
            for (std::size_t i = 0; i < dim_; ++i) theta_[i] += gain * e * phi_[i];
        }

        // fold the *true* value into history & normaliser for next tick
        y_stats_.update(y_true);
        y_hist_.push_front(y_true);
        while (y_hist_.size() > static_cast<std::size_t>(na_)) y_hist_.pop_back();

        rebuild_phi_ = true;
    }

    // ── diagnostics (parallels ARX theta()) ────────────────────────────────
    const std::vector<double>& theta() const { return theta_; }
    std::size_t                dim()   const { return dim_; }

private:
    void build_phi()
    {
        if (!rebuild_phi_) return;

        std::size_t k = 0;
        // autoregressive lags (normalised); zero-pad if history too short
        for (int l = 0; l < na_; ++l)
        {
            const double y_lag = (static_cast<std::size_t>(l) < y_hist_.size())
                                 ? y_hist_[static_cast<std::size_t>(l)] : 0.0;
            phi_[k++] = (y_hist_.empty() ? 0.0 : y_stats_.normalise(y_lag));
        }
        // exogenous features (normalised)
        u_stats_.normalise(u_raw_, u_norm_);
        for (int j = 0; j < nu_; ++j) phi_[k++] = u_norm_[static_cast<std::size_t>(j)];
        // bias
        phi_[k++] = 1.0;

        rebuild_phi_ = false;
    }

    static constexpr double kEps = 1e-6;

    int    nu_;
    int    na_;
    double mu_;
    int    norm_warmup_;

    std::size_t dim_         = 0;
    bool        rebuild_phi_ = true;
    double      last_pred_   = 0.0;
    std::size_t pushes_      = 0;

    RunningScalar y_stats_;
    RunningVector u_stats_;

    std::vector<double> theta_;
    std::vector<double> phi_;
    std::vector<double> u_raw_;
    std::vector<double> u_norm_;
    std::deque<double>  y_hist_;   // y_hist_[0] = y(t-1)
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_NLMS_ARX_H
