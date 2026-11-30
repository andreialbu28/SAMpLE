#ifndef SAMPLE_ONLINE_EKF_MLP_H
#define SAMPLE_ONLINE_EKF_MLP_H

/******************************************************************************
 * @file    ekf_mlp_predictor.h
 * @brief   Single-hidden-layer MLP trained online with an Extended Kalman
 *          Filter over the weights. NON-ARX, non-linear.
 *
 * No autoregressive structure
 * ---------------------------
 * A genuine neural network mapping u(t) -> y(t) from the 11 exogenous features
 * only. No lagged targets enter the input. The "state" the EKF tracks is the
 * weight vector, not a time series.
 *
 * Architecture
 * ------------
 *   input  : nu features (normalised)
 *   hidden : H units, tanh activation
 *   output : 1 linear unit (normalised target)
 *
 *   h_j   = tanh( sum_i W1[j,i] x_i + b1[j] )
 *   yhat  =        sum_j W2[j]   h_j + b2
 *
 * Online training: Extended Kalman Filter on weights
 * --------------------------------------------------
 * Treat all weights as a state vector w with covariance P. Each sample is a
 * non-linear measurement yhat = g(w, x). The EKF update:
 *
 *   H_jac = d yhat / d w           (gradient via backprop)
 *   S     = H P H^T + R            (scalar innovation covariance)
 *   K     = P H^T / S              (Kalman gain, a w-vector)
 *   w    += K (y - yhat)
 *   P    -= K H P                  (+ Q process noise for tracking)
 *
 * The EKF converges far faster than plain SGD for small nets and needs no
 * learning-rate schedule — the covariance P plays that role adaptively.
 *
 * Cost per tick: O(W^2) with W = total weight count. For nu=11, H=8 →
 * W = 11*8 + 8 + 8 + 1 = 105, so ~11k flops. Still light.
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


class EKFMLP : public ILearner
{
public:
    /**
     * @param num_features  exogenous feature count (11) — the ONLY inputs
     * @param hidden        hidden units H
     * @param P0            initial weight covariance (larger = faster early)
     * @param Rmeas         measurement noise (normalised target variance ~1)
     * @param Qproc         process noise (enables tracking of drift)
     * @param norm_warmup   ticks to settle the online normaliser
     * @param seed          RNG seed for weight init
     */
    EKFMLP(int    num_features,
                    int    hidden      = 8,
                    double P0          = 1.0,
                    double Rmeas       = 1.0,
                    double Qproc       = 1e-5,
                    int    norm_warmup = 16,
                    unsigned seed      = 7u)
      : nu_(num_features),
        H_(static_cast<std::size_t>(hidden)),
        Rmeas_(Rmeas),
        Qproc_(Qproc),
        norm_warmup_(norm_warmup),
        u_stats_(static_cast<std::size_t>(num_features))
    {
        // weight layout: [ W1 (H*nu) | b1 (H) | W2 (H) | b2 (1) ]
        nW_ = H_ * static_cast<std::size_t>(nu_) + H_ + H_ + 1;
        w_.assign(nW_, 0.0);

        std::mt19937 rng(seed);
        std::normal_distribution<double> nd(0.0, 0.3);
        for (std::size_t i = 0; i < nW_; ++i) w_[i] = nd(rng);

        // P = P0 * I
        P_.assign(nW_ * nW_, 0.0);
        for (std::size_t i = 0; i < nW_; ++i) P_[i * nW_ + i] = P0;

        x_norm_.assign(static_cast<std::size_t>(nu_), 0.0);
        h_.assign(H_, 0.0);
        jac_.assign(nW_, 0.0);
        Ph_.assign(nW_, 0.0);
        K_.assign(nW_, 0.0);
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
        const double yhat_norm = forward(x_norm_);
        last_pred_ = y_stats_.denormalise(yhat_norm);
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return nu_; }
    std::string backend_name() const override { return "EKF-MLP"; }

    // ── online EKF weight update ───────────────────────────────────────────
    void update(double y_true)
    {
        if (ready())
        {
            const double y_norm = y_stats_.normalise(y_true);
            const double yhat   = forward(x_norm_);   // also fills h_
            build_jacobian();                          // d yhat / d w → jac_

            // Ph = P * jac     (O(W^2))
            for (std::size_t i = 0; i < nW_; ++i)
            {
                double s = 0.0;
                const double* Pi = &P_[i * nW_];
                for (std::size_t j = 0; j < nW_; ++j) s += Pi[j] * jac_[j];
                Ph_[i] = s;
            }
            // S = jac^T Ph + R
            double S = Rmeas_;
            for (std::size_t i = 0; i < nW_; ++i) S += jac_[i] * Ph_[i];

            // K = Ph / S
            for (std::size_t i = 0; i < nW_; ++i) K_[i] = Ph_[i] / S;

            // w += K (y - yhat)
            const double innov = y_norm - yhat;
            for (std::size_t i = 0; i < nW_; ++i) w_[i] += K_[i] * innov;

            // P = P - K Ph^T + Q I
            for (std::size_t i = 0; i < nW_; ++i)
            {
                double* Pi = &P_[i * nW_];
                const double Ki = K_[i];
                for (std::size_t j = 0; j < nW_; ++j) Pi[j] -= Ki * Ph_[j];
                Pi[i] += Qproc_;
            }
        }
        y_stats_.update(y_true);
    }

private:
    // indices into the flat weight vector
    std::size_t iW1(std::size_t j, std::size_t i) const { return j * static_cast<std::size_t>(nu_) + i; }
    std::size_t ib1(std::size_t j) const { return H_ * static_cast<std::size_t>(nu_) + j; }
    std::size_t iW2(std::size_t j) const { return H_ * static_cast<std::size_t>(nu_) + H_ + j; }
    std::size_t ib2()              const { return nW_ - 1; }

    double forward(const std::vector<double>& x)
    {
        double out = w_[ib2()];
        for (std::size_t j = 0; j < H_; ++j)
        {
            double pre = w_[ib1(j)];
            for (std::size_t i = 0; i < static_cast<std::size_t>(nu_); ++i)
                pre += w_[iW1(j, i)] * x[i];
            h_[j] = std::tanh(pre);
            out  += w_[iW2(j)] * h_[j];
        }
        return out;
    }

    /** Gradient of the scalar output w.r.t. every weight (backprop). */
    void build_jacobian()
    {
        // output bias
        jac_[ib2()] = 1.0;
        for (std::size_t j = 0; j < H_; ++j)
        {
            // d yhat / d W2[j] = h_j
            jac_[iW2(j)] = h_[j];
            // d yhat / d (hidden pre-activation_j) = W2[j] * (1 - h_j^2)
            const double dpre = w_[iW2(j)] * (1.0 - h_[j] * h_[j]);
            // d yhat / d b1[j]
            jac_[ib1(j)] = dpre;
            // d yhat / d W1[j,i] = dpre * x_i
            for (std::size_t i = 0; i < static_cast<std::size_t>(nu_); ++i)
                jac_[iW1(j, i)] = dpre * x_norm_[i];
        }
    }

    int         nu_;
    std::size_t H_;
    double      Rmeas_;
    double      Qproc_;
    int         norm_warmup_;

    std::size_t nW_ = 0;
    bool        have_input_ = false;
    double      last_pred_  = 0.0;

    RunningScalar y_stats_;
    RunningVector u_stats_;

    std::vector<double> w_;       // weights (the EKF state)
    std::vector<double> P_;       // nW*nW covariance
    std::vector<double> h_;       // hidden activations (cached from forward)
    std::vector<double> jac_;     // d out / d w
    std::vector<double> Ph_;      // scratch
    std::vector<double> K_;       // Kalman gain

    std::vector<double> u_raw_;
    std::vector<double> x_norm_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_EKF_MLP_H
