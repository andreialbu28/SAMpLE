#ifndef SAMPLE_ONLINE_KRLS_ALD_H
#define SAMPLE_ONLINE_KRLS_ALD_H

/******************************************************************************
 * @file    krls_ald_predictor.h
 * @brief   Kernel Recursive-Least-Squares with Approximate Linear Dependency
 *          sparsification. A NON-ARX, non-linear online regressor.
 *
 * No autoregressive structure
 * ---------------------------
 * Unlike the ARX family, this model does NOT use past target values y(t-k) as
 * regressors. It learns a non-linear map f : u(t) -> y(t) directly from the
 * 11 exogenous features (temperature, humidity, cyclical time encodings, …)
 * using an RBF kernel. The "memory" lives in a sparse dictionary of past
 * feature vectors, not in a lag window.
 *
 * Method (Engel et al., "The Kernel Recursive Least-Squares Algorithm", 2004)
 * ---------------------------------------------------------------------------
 *  - Maintain a dictionary D = { x_1 … x_m } of representative inputs.
 *  - For a new input x, compute the ALD test: how well k(x,·) is approximated
 *    by the span of the current dictionary. If the residual delta > nu, add x
 *    to the dictionary (grow the model); otherwise update the weights only.
 *  - Prediction: yhat = sum_j alpha_j k(x, x_j).
 *
 * This gives a non-linear kernel regressor whose size adapts to the data and
 * is bounded by the ALD threshold (no unbounded growth).
 *
 * Kernel: RBF  k(a,b) = exp(-gamma * ||a-b||^2)   on normalised features.
 *
 * Cost per tick: O(m^2) where m = dictionary size (kept small by ALD + a hard
 * cap m_max). For m ~ 50 this is a few thousand flops.
 *
 * C++14 only. All matrices stored row-major in flat std::vector<double>.
 *****************************************************************************/

#include "learner.h"
#include "online_stats.h"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace sample {
namespace online {


class KRLSALD : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count (11) — the ONLY inputs
     * @param gamma         RBF kernel width (1/(2 sigma^2)); ~0.5/num_features
     * @param nu            ALD threshold; larger = sparser dictionary
     * @param m_max         hard cap on dictionary size (oldest-pruned)
     * @param norm_warmup   ticks to settle the online normaliser
     */
    KRLSALD(int    num_features,
                     double gamma       = 0.05,
                     double nu          = 0.1,
                     int    m_max       = 60,
                     int    norm_warmup = 16)
      : nu_in_(num_features),
        gamma_(gamma),
        ald_nu_(nu),
        m_max_(static_cast<std::size_t>(m_max)),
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
        u_stats_.normalise(raw, x_norm_);   // current normalised input
        have_input_ = true;
    }

    bool ready() const override
    {
        return have_input_ && (u_stats_.count() >= static_cast<std::size_t>(norm_warmup_));
    }

    double predict() override
    {
        if (dict_.empty()) { last_pred_ = y_stats_.mean(); return last_pred_; }
        double acc = 0.0;
        for (std::size_t j = 0; j < dict_.size(); ++j)
            acc += alpha_[j] * rbf(x_norm_, dict_[j]);
        last_pred_ = y_stats_.denormalise(acc);
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_in_; }
    std::string backend_name() const override { return "KRLS-ALD"; }

    // ── online update ──────────────────────────────────────────────────────
    void update(double y_true)
    {
        if (ready())
        {
            const double y_norm = y_stats_.normalise(y_true);
            krls_step(x_norm_, y_norm);
        }
        y_stats_.update(y_true);
    }

    // ── diagnostics ────────────────────────────────────────────────────────
    std::size_t dict_size() const { return dict_.size(); }

private:
    double rbf(const std::vector<double>& a, const std::vector<double>& b) const
    {
        double s = 0.0;
        const std::size_t n = a.size();
        for (std::size_t i = 0; i < n; ++i) { const double d = a[i] - b[i]; s += d * d; }
        return std::exp(-gamma_ * s);
    }

    /** One KRLS-ALD step (Engel 2004), with a hard dictionary cap. */
    void krls_step(const std::vector<double>& x, double y)
    {
        const std::size_t m = dict_.size();

        // First sample: initialise dictionary with this point.
        if (m == 0)
        {
            dict_.push_back(x);
            const double k_xx = 1.0;             // rbf(x,x) = 1
            Kinv_.assign(1, 1.0 / k_xx);         // 1x1
            alpha_.assign(1, y / k_xx);
            P_.assign(1, 1.0);                   // ALD projection covariance
            return;
        }

        // k = [k(x, x_j)]_j   (m-vector)
        std::vector<double> k(m, 0.0);
        for (std::size_t j = 0; j < m; ++j) k[j] = rbf(x, dict_[j]);

        // a = Kinv * k     (ALD coefficients)
        std::vector<double> a(m, 0.0);
        for (std::size_t i = 0; i < m; ++i)
        {
            double s = 0.0;
            const double* Ki = &Kinv_[i * m];
            for (std::size_t j = 0; j < m; ++j) s += Ki[j] * k[j];
            a[i] = s;
        }

        // delta = k(x,x) - k^T a    (ALD residual)
        double kta = 0.0;
        for (std::size_t j = 0; j < m; ++j) kta += k[j] * a[j];
        const double delta = 1.0 - kta;          // k(x,x)=1 for RBF

        // current prediction error in normalised space
        double yhat = 0.0;
        for (std::size_t j = 0; j < m; ++j) yhat += alpha_[j] * k[j];
        const double err = y - yhat;

        if (delta > ald_nu_ && m < m_max_)
        {
            // ---- grow dictionary: x is approximately linearly independent ---
            grow(x, a, k, delta, err);
        }
        else
        {
            // ---- reduced update: keep dictionary, adjust alpha via P --------
            reduced_update(a, err, delta);
        }
    }

    void grow(const std::vector<double>& x,
              const std::vector<double>& a,
              const std::vector<double>& /*k*/,
              double delta, double err)
    {
        const std::size_t m = dict_.size();

        // Expand Kinv to (m+1)x(m+1) using the block-inverse update:
        //   Kinv_new = (1/delta) * [ delta*Kinv + a a^T   -a ;
        //                                  -a^T            1  ]
        std::vector<double> Knew((m + 1) * (m + 1), 0.0);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < m; ++j)
                Knew[i * (m + 1) + j] =
                    Kinv_[i * m + j] + a[i] * a[j] / delta;
        for (std::size_t i = 0; i < m; ++i)
        {
            Knew[i * (m + 1) + m] = -a[i] / delta;
            Knew[m * (m + 1) + i] = -a[i] / delta;
        }
        Knew[m * (m + 1) + m] = 1.0 / delta;
        Kinv_.swap(Knew);

        // Expand P (projection covariance) to (m+1)x(m+1): block-diagonal add.
        std::vector<double> Pnew((m + 1) * (m + 1), 0.0);
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < m; ++j)
                Pnew[i * (m + 1) + j] = P_[i * m + j];
        Pnew[m * (m + 1) + m] = 1.0;
        P_.swap(Pnew);

        // Update alpha: existing coeffs shift by -(a/delta)*err, new = err/delta
        for (std::size_t i = 0; i < m; ++i) alpha_[i] -= (a[i] / delta) * err;
        alpha_.push_back(err / delta);

        dict_.push_back(x);

        if (dict_.size() > m_max_) prune_oldest();
    }

    void reduced_update(const std::vector<double>& a, double err, double /*delta*/)
    {
        const std::size_t m = dict_.size();

        // q = P a / (1 + a^T P a)
        std::vector<double> Pa(m, 0.0);
        for (std::size_t i = 0; i < m; ++i)
        {
            double s = 0.0;
            const double* Pi = &P_[i * m];
            for (std::size_t j = 0; j < m; ++j) s += Pi[j] * a[j];
            Pa[i] = s;
        }
        double denom = 1.0;
        for (std::size_t i = 0; i < m; ++i) denom += a[i] * Pa[i];

        std::vector<double> q(m, 0.0);
        for (std::size_t i = 0; i < m; ++i) q[i] = Pa[i] / denom;

        // P <- P - q (P a)^T
        for (std::size_t i = 0; i < m; ++i)
        {
            double* Pi = &P_[i * m];
            for (std::size_t j = 0; j < m; ++j) Pi[j] -= q[i] * Pa[j];
        }

        // alpha <- alpha + Kinv * q * err
        for (std::size_t i = 0; i < m; ++i)
        {
            double s = 0.0;
            const double* Ki = &Kinv_[i * m];
            for (std::size_t j = 0; j < m; ++j) s += Ki[j] * q[j];
            alpha_[i] += s * err;
        }
    }

    /** Drop the oldest dictionary atom and shrink Kinv/P/alpha by one. */
    void prune_oldest()
    {
        const std::size_t m = dict_.size();
        if (m == 0) return;
        const std::size_t mn = m - 1;

        dict_.erase(dict_.begin());
        alpha_.erase(alpha_.begin());

        // remove row/col 0 from Kinv and P
        shrink_drop_first(Kinv_, m);
        shrink_drop_first(P_,    m);

        (void)mn;
    }

    static void shrink_drop_first(std::vector<double>& M, std::size_t m)
    {
        const std::size_t mn = m - 1;
        std::vector<double> N(mn * mn, 0.0);
        for (std::size_t i = 1; i < m; ++i)
            for (std::size_t j = 1; j < m; ++j)
                N[(i - 1) * mn + (j - 1)] = M[i * m + j];
        M.swap(N);
    }

    int         nu_in_;
    double      gamma_;
    double      ald_nu_;
    std::size_t m_max_;
    int         norm_warmup_;

    bool   have_input_ = false;
    double last_pred_  = 0.0;

    RunningScalar y_stats_;
    RunningVector u_stats_;

    std::vector<std::vector<double>> dict_;   // m feature vectors (normalised)
    std::vector<double>              alpha_;  // m kernel weights
    std::vector<double>              Kinv_;   // m*m inverse kernel matrix
    std::vector<double>              P_;      // m*m ALD projection covariance

    std::vector<double> u_raw_;
    std::vector<double> x_norm_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_KRLS_ALD_H
