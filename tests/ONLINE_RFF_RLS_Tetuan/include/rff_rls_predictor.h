#ifndef RFF_RLS_PREDICTOR_H
#define RFF_RLS_PREDICTOR_H

/******************************************************************************
 * @file    rff_rls_predictor.h
 * @brief   Online nonlinear regression via Random Fourier Features + RLS.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * WHY RFF-RLS vs PLAIN ARX-RLS
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * ARX-RLS is linear: y_hat = phi^T · theta.  It cannot capture interactions
 * between features (e.g. "high solar_rad AND noon → peak load"), threshold
 * effects (solar_rad contribution is zero at night), or other nonlinearities
 * that a kernel or neural model would handle naturally.
 *
 * Random Fourier Features (Rahimi & Recht, 2007) approximate a shift-invariant
 * kernel (here: Gaussian / RBF) by an explicit random feature map z : R^d → R^D:
 *
 *   z_j(x) = sqrt(2/D) · cos(ω_j^T · x + b_j)
 *
 * where  ω_j ~ N(0, σ^{-2}·I)  and  b_j ~ Uniform(0, 2π).
 *
 * By the Bochner theorem, for large D:
 *
 *   z(x)^T · z(x')  ≈  k(x, x')  =  exp(−‖x − x'‖² / (2σ²))
 *
 * So running RLS on z(phi) instead of phi gives an online kernel regression
 * with a Gaussian kernel, with no matrix inversion of the full kernel matrix.
 * The cost per tick is O(D²) — identical to ARX-RLS with d=D parameters.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * REGRESSION VECTOR (phi_raw)
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * The raw regression vector reuses the same ARX structure:
 *
 *   phi_raw = [ y(t-1), …, y(t-na),          ← AR terms   (na)
 *               u_0(t-1), …, u_0(t-nb),       ← exogenous  (nb per feature)
 *               …,
 *               u_{F-1}(t-nb),
 *               1.0 ]                          ← bias
 *
 *   d_raw = na + nb·F + 1
 *
 * This phi_raw is then normalised and mapped through the RFF:
 *
 *   phi_norm = (phi_raw − mu) / sigma_scale    ← online running normalisation
 *   z        = RFF(phi_norm)                   ← D-dimensional feature vector
 *   y_hat    = z^T · theta_rff                 ← linear in z, nonlinear in x
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * ONLINE INPUT NORMALISATION
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * The RFF kernel bandwidth σ is meaningful only when the inputs are
 * on a consistent scale.  The raw phi_raw mixes Watts (~30,000) with
 * sin/cos features (∈ [−1, 1]), so we normalise online using a running
 * estimate of mean and standard deviation (Welford's algorithm):
 *
 *   After n samples:
 *     mu(n)    = mu(n-1) + (x - mu(n-1)) / n
 *     M2(n)    = M2(n-1) + (x - mu(n-1)) * (x - mu(n))
 *     std(n)   = sqrt(M2(n) / n)
 *
 * During the first `norm_warmup` ticks the normaliser accumulates statistics
 * without running RLS.  After that, the running stats are updated each tick
 * and used immediately.  If a feature's std is < 1e-6 it is treated as
 * constant and left un-scaled (division by 1).
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * RLS ON THE PROJECTED SPACE
 * ═══════════════════════════════════════════════════════════════════════════
 *
 *   z  = RFF(normalise(phi_raw))           dim = D
 *   e  = y(t) − z^T · theta               innovation
 *   k  = P·z / (λ + z^T·P·z)             gain
 *   theta += k · e                         parameter update
 *   P  = (P − k·z^T·P) / λ               covariance update
 *
 * P(0) = delta·I_D.  The D×D matrix P is the only O(D²) cost.
 * For D=64 that is 64×64 = 4096 doubles = 32 KB — negligible.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * HYPERPARAMETERS
 * ═══════════════════════════════════════════════════════════════════════════
 *
 *   D           number of random features (default 64)
 *               More features → better kernel approximation, higher cost.
 *               D=32 is fast; D=128 gives near-perfect approximation.
 *
 *   sigma       Gaussian kernel bandwidth (default 1.0, applied after
 *               normalisation so the scale is in normalised-feature units).
 *               σ small → sharp kernel, high-frequency fit, may overfit.
 *               σ large → smooth kernel, similar to linear regression.
 *               Rule of thumb: start with σ=1.0; halve if underfitting.
 *
 *   na / nb     AR order and exogenous lag (same as ARX-RLS).
 *
 *   lambda      RLS forgetting factor (same as ARX-RLS).
 *
 *   delta       Initial P = delta·I_D (same as ARX-RLS).
 *
 *   norm_warmup Number of ticks to accumulate normalisation stats before
 *               starting RLS (default 10). Must be > 0.
 *
 *   seed        Random seed for the Fourier frequency matrix (default 42).
 *               Fix it for reproducibility.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * DEBUG OUTPUT
 * ═══════════════════════════════════════════════════════════════════════════
 *
 *   --log-every N     console: per-update (e, |k|, windowed MAE, running MAE)
 *   --conv-log PATH   file:    per-update convergence metrics CSV
 *****************************************************************************/

#include "base_predictor.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

class RFFRLSPredictor : public IPredictor
{
public:
    // ─────────────────────────────────────────────────────────────────────
    // Configuration
    // ─────────────────────────────────────────────────────────────────────
    struct Config
    {
        int    n_features   = 11;    // F: number of exogenous raw input features
        int    na           = 2;     // AR order (past y values)
        int    nb           = 1;     // exogenous lag (past u steps)
        int    D            = 64;    // number of random Fourier features
        double sigma        = 1.0;   // Gaussian kernel bandwidth (normalised units)
        double lambda       = 0.99;  // RLS forgetting factor
        double delta        = 1e4;   // initial P = delta·I_D
        int    norm_warmup  = 10;    // ticks to accumulate normalisation stats
        uint64_t seed       = 42;    // RNG seed for reproducibility

        // Persistence
        std::string theta_save_path = "";
        std::string theta_init_path = "";

        // Debug
        int         log_every            = 0;
        std::string convergence_log_path = "";
        int         mae_window           = 100;
    };

    // ─────────────────────────────────────────────────────────────────────
    // Construction
    // ─────────────────────────────────────────────────────────────────────
    explicit RFFRLSPredictor(const Config& cfg)
        : n_features_  (cfg.n_features),
          na_          (cfg.na),
          nb_          (cfg.nb),
          D_           (cfg.D),
          sigma_       (cfg.sigma),
          lambda_      (cfg.lambda),
          norm_warmup_ (std::max(1, cfg.norm_warmup)),
          theta_save_  (cfg.theta_save_path),
          log_every_   (cfg.log_every),
          mae_window_  (std::max(1, cfg.mae_window))
    {
        if (n_features_ <= 0)
            throw std::invalid_argument("RFFRLSPredictor: n_features must be > 0");
        if (na_ < 0 || nb_ < 0)
            throw std::invalid_argument("RFFRLSPredictor: na and nb must be >= 0");
        if (D_ <= 0)
            throw std::invalid_argument("RFFRLSPredictor: D must be > 0");
        if (sigma_ <= 0.0)
            throw std::invalid_argument("RFFRLSPredictor: sigma must be > 0");
        if (lambda_ <= 0.0 || lambda_ > 1.0)
            throw std::invalid_argument("RFFRLSPredictor: lambda must be in (0,1]");

        // Raw regression vector dimension (before RFF projection)
        d_raw_ = na_ + nb_ * n_features_ + 1;

        // ── Sample random Fourier frequency matrix Omega ∈ R^{D × d_raw}
        // Each row omega_j is drawn from N(0, σ^{-2}·I), phases b_j ~ U(0,2π)
        // Frequencies drawn from N(0,1) then divided by σ after normalisation.
        std::mt19937_64 rng(cfg.seed);
        std::normal_distribution<double>  norm_dist(0.0, 1.0);
        std::uniform_real_distribution<double> unif_dist(0.0, 2.0 * M_PI);

        Omega_.resize(static_cast<std::size_t>(D_ * d_raw_));
        b_.resize    (static_cast<std::size_t>(D_));
        for (int j = 0; j < D_; ++j)
        {
            for (int k = 0; k < d_raw_; ++k)
                Omega_[static_cast<std::size_t>(j * d_raw_ + k)] =
                    norm_dist(rng) / sigma_;      // N(0, sigma^{-2})
            b_[static_cast<std::size_t>(j)] = unif_dist(rng);
        }

        // ── RLS state: theta ∈ R^D, P ∈ R^{D×D}
        theta_.assign(static_cast<std::size_t>(D_), 0.0);
        if (!cfg.theta_init_path.empty())
            load_theta(cfg.theta_init_path);

        P_.assign(static_cast<std::size_t>(D_ * D_), 0.0);
        for (int i = 0; i < D_; ++i)
            P_[static_cast<std::size_t>(i * D_ + i)] = cfg.delta;

        // ── History buffers
        y_hist_.assign(static_cast<std::size_t>(std::max(na_, 1)), 0.0);
        u_hist_.resize(static_cast<std::size_t>(n_features_));
        for (auto& col : u_hist_)
            col.assign(static_cast<std::size_t>(std::max(nb_, 1)), 0.0);

        warmup_needed_ = std::max(na_, nb_) + norm_warmup_;

        // ── Online normaliser state
        norm_mu_.assign (static_cast<std::size_t>(d_raw_), 0.0);
        norm_M2_.assign (static_cast<std::size_t>(d_raw_), 0.0);
        norm_std_.assign(static_cast<std::size_t>(d_raw_), 1.0);

        // ── Scratch buffers
        phi_raw_.resize(static_cast<std::size_t>(d_raw_));
        phi_norm_.resize(static_cast<std::size_t>(d_raw_));
        z_.resize(static_cast<std::size_t>(D_));
        Pz_.resize(static_cast<std::size_t>(D_));

        // ── Open convergence log
        if (!cfg.convergence_log_path.empty())
        {
            conv_log_.open(cfg.convergence_log_path);
            if (conv_log_.is_open())
                conv_log_ << "update_idx,innovation_e_W,gain_norm,"
                          << "abs_error_W,windowed_mae_W\n";
            else
                std::cerr << "[RFFRLSPredictor] WARNING: cannot open "
                          << cfg.convergence_log_path << "\n";
        }

        print_init_banner(cfg.delta, cfg.seed);
    }

    ~RFFRLSPredictor() override
    {
        if (!theta_save_.empty()) save_theta(theta_save_);
        if (conv_log_.is_open())  conv_log_.close();
    }

    // ─────────────────────────────────────────────────────────────────────
    // IPredictor interface
    // ─────────────────────────────────────────────────────────────────────

    void push(const std::vector<double>& raw) override
    {
        if (static_cast<int>(raw.size()) != n_features_)
        {
            std::cerr << "[RFFRLSPredictor] push: expected " << n_features_
                      << " features, got " << raw.size() << " — ignored\n";
            return;
        }

        // Slide u_hist (oldest out, new in at back)
        for (int f = 0; f < n_features_; ++f)
        {
            auto& col = u_hist_[static_cast<std::size_t>(f)];
            col.erase(col.begin());
            col.push_back(raw[static_cast<std::size_t>(f)]);
        }
        ++ticks_pushed_;

        // Update online normaliser with the current phi_raw
        // (build phi_raw first so normaliser sees the lagged structure)
        build_phi_raw(phi_raw_);
        welford_update(phi_raw_);
    }

    bool ready() const override
    {
        return ticks_pushed_ > static_cast<std::size_t>(warmup_needed_);
    }

    double predict() override
    {
        if (!ready())
        {
            std::cerr << "[RFFRLSPredictor] predict() during warm-up — returning 0\n";
            return last_pred_;
        }
        build_phi_raw(phi_raw_);
        normalise(phi_raw_, phi_norm_);
        rff_map(phi_norm_, z_);
        last_pred_ = dot(z_, theta_);
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return n_features_; }
    std::string backend_name() const override { return "RFF-RLS"; }

    // ─────────────────────────────────────────────────────────────────────
    // Online RLS update — call once per tick, AFTER predict()
    // ─────────────────────────────────────────────────────────────────────
    void update(double y_true)
    {
        if (!ready()) return;

        // z already computed by predict(); reuse it
        // (push() runs before predict() in the TDF module, so phi_raw_
        //  and z_ are consistent with the current tick)
        const double y_hat = dot(z_, theta_);
        const double e     = y_true - y_hat;

        // Gain: Pz = P·z, denom = λ + z^T·P·z
        mat_vec(P_, z_, Pz_);
        const double denom = lambda_ + dot(z_, Pz_);
        if (std::abs(denom) < 1e-12)
        {
            std::cerr << "[RFFRLSPredictor] degenerate RLS denominator — skip\n";
            return;
        }

        // Gain norm ||k|| = ||Pz|| / |denom|
        double gain_sq = 0.0;
        for (double v : Pz_) gain_sq += v * v;
        const double gain_norm = std::sqrt(gain_sq) / std::abs(denom);

        // theta update
        const double gain_scalar = e / denom;
        for (int i = 0; i < D_; ++i)
            theta_[static_cast<std::size_t>(i)] +=
                gain_scalar * Pz_[static_cast<std::size_t>(i)];

        // P update
        for (int r = 0; r < D_; ++r)
            for (int c = 0; c < D_; ++c)
            {
                const auto idx = static_cast<std::size_t>(r * D_ + c);
                P_[idx] = (P_[idx]
                    - Pz_[static_cast<std::size_t>(r)]
                      * Pz_[static_cast<std::size_t>(c)] / denom)
                    / lambda_;
            }

        // Slide y_hist
        y_hist_.erase(y_hist_.begin());
        y_hist_.push_back(y_true);

        ++n_updates_;

        // Windowed + running MAE
        const double abs_err = std::abs(e);
        running_mae_sum_ += abs_err;

        mae_window_buf_.push_back(abs_err);
        windowed_mae_sum_ += abs_err;
        if (static_cast<int>(mae_window_buf_.size()) > mae_window_)
        {
            windowed_mae_sum_ -= mae_window_buf_.front();
            mae_window_buf_.pop_front();
        }
        const double w_mae = windowed_mae_sum_ / mae_window_buf_.size();

        // Console log
        if (log_every_ > 0 &&
            (n_updates_ % static_cast<std::size_t>(log_every_) == 0))
        {
            std::cout << std::fixed
                      << "[RFF|upd " << std::setw(6) << n_updates_
                      << "]  e=" << std::setw(10) << std::setprecision(2) << e
                      << " W  |k|=" << std::setw(9) << std::setprecision(5)
                      << gain_norm
                      << "  |e|=" << std::setw(8) << std::setprecision(1)
                      << abs_err
                      << " W  win" << mae_window_ << "_MAE=" << std::setw(8)
                      << w_mae
                      << " W  run_MAE="
                      << std::setw(8) << (running_mae_sum_ / n_updates_)
                      << " W\n";
        }

        // Convergence log
        if (conv_log_.is_open())
        {
            conv_log_ << n_updates_ << ","
                      << std::fixed << std::setprecision(4)
                      << e         << ","
                      << gain_norm << ","
                      << abs_err   << ","
                      << w_mae     << "\n";
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // Diagnostics
    // ─────────────────────────────────────────────────────────────────────
    std::size_t num_updates()  const { return n_updates_; }
    std::size_t ticks_pushed() const { return ticks_pushed_; }
    int         rff_dim()      const { return D_; }
    int         raw_dim()      const { return d_raw_; }

    double running_mae() const
    { return n_updates_ > 0 ? running_mae_sum_ / n_updates_ : 0.0; }

    double windowed_mae() const
    {
        if (mae_window_buf_.empty()) return 0.0;
        return windowed_mae_sum_ / mae_window_buf_.size();
    }

    std::vector<double> theta() const { return theta_; }

    void print_convergence_stats() const
    {
        std::cout
            << "\n┌─────────────────────────────────────────────────────┐\n"
            << "│  RFF-RLS convergence statistics                     │\n"
            << "├─────────────────────────────────────────────────────┤\n"
            << "│  D (random features)       : "
            << std::left << std::setw(24) << D_           << "│\n"
            << "│  d_raw (regression dim)    : "
            << std::left << std::setw(24) << d_raw_       << "│\n"
            << "│  Updates performed         : "
            << std::left << std::setw(24) << n_updates_   << "│\n"
            << "│  Running MAE               : "
            << std::left << std::setw(17) << std::fixed << std::setprecision(2)
            << running_mae()   << " W      │\n"
            << "│  Windowed MAE (last "
            << std::right << std::setw(4) << mae_window_ << " smp): "
            << std::left << std::setw(17) << windowed_mae() << " W      │\n"
            << "└─────────────────────────────────────────────────────┘\n";
    }

    // Print the current normaliser statistics (useful to verify scale)
    void print_normaliser_stats() const
    {
        std::cout << "\n[RFFRLSPredictor] normaliser stats after "
                  << norm_n_ << " samples:\n";
        std::cout << "  idx  mean               std\n";
        for (int i = 0; i < d_raw_; ++i)
        {
            std::cout << "  [" << std::setw(2) << i << "] "
                      << std::fixed << std::setprecision(4)
                      << std::setw(14) << norm_mu_[static_cast<std::size_t>(i)]
                      << "   "
                      << std::setw(14) << norm_std_[static_cast<std::size_t>(i)]
                      << "\n";
        }
    }

    void save_theta(const std::string& path) const
    {
        std::ofstream f(path);
        if (!f.is_open())
        { std::cerr << "[RFFRLSPredictor] cannot save theta -> " << path << "\n"; return; }
        for (double v : theta_) f << std::setprecision(14) << v << "\n";
        std::cout << "[RFFRLSPredictor] theta saved -> " << path
                  << "  (" << D_ << " params)\n";
    }

    void load_theta(const std::string& path)
    {
        std::ifstream f(path);
        if (!f.is_open())
            throw std::runtime_error("RFFRLSPredictor: cannot open " + path);
        std::vector<double> vals;
        double v;
        while (f >> v) vals.push_back(v);
        if (static_cast<int>(vals.size()) != D_)
            throw std::runtime_error(
                "RFFRLSPredictor: theta file has " +
                std::to_string(vals.size()) +
                " values, expected " + std::to_string(D_));
        theta_ = vals;
        std::cout << "[RFFRLSPredictor] theta loaded from " << path << "\n";
    }

private:
    // ─────────────────────────────────────────────────────────────────────
    // Build the raw regression vector phi_raw ∈ R^{d_raw}
    // Same layout as ARX-RLS:
    //   [ y(t-1), …, y(t-na), u_0(t-1), …, u_{F-1}(t-nb), 1.0 ]
    // ─────────────────────────────────────────────────────────────────────
    void build_phi_raw(std::vector<double>& out) const
    {
        out.resize(static_cast<std::size_t>(d_raw_));
        int pos = 0;
        // AR terms: y(t-1) = y_hist_.back() (most recent)
        for (int i = na_; i >= 1; --i)
            out[static_cast<std::size_t>(pos++)] =
                y_hist_[static_cast<std::size_t>(na_ - i)];
        // Exogenous
        for (int f = 0; f < n_features_; ++f)
        {
            const auto& col = u_hist_[static_cast<std::size_t>(f)];
            for (int i = nb_; i >= 1; --i)
                out[static_cast<std::size_t>(pos++)] =
                    col[static_cast<std::size_t>(nb_ - i)];
        }
        out[static_cast<std::size_t>(pos++)] = 1.0;
        assert(pos == d_raw_);
    }

    // ─────────────────────────────────────────────────────────────────────
    // Welford online mean/variance update
    // ─────────────────────────────────────────────────────────────────────
    void welford_update(const std::vector<double>& x)
    {
        ++norm_n_;
        for (int i = 0; i < d_raw_; ++i)
        {
            const double xi   = x[static_cast<std::size_t>(i)];
            const double mu_old = norm_mu_[static_cast<std::size_t>(i)];
            norm_mu_[static_cast<std::size_t>(i)] +=
                (xi - mu_old) / static_cast<double>(norm_n_);
            norm_M2_[static_cast<std::size_t>(i)] +=
                (xi - mu_old) *
                (xi - norm_mu_[static_cast<std::size_t>(i)]);
            if (norm_n_ > 1)
            {
                const double var = norm_M2_[static_cast<std::size_t>(i)]
                                   / static_cast<double>(norm_n_ - 1);
                norm_std_[static_cast<std::size_t>(i)] =
                    (var > 1e-12) ? std::sqrt(var) : 1.0;
            }
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // Normalise phi_raw → phi_norm using running statistics
    // ─────────────────────────────────────────────────────────────────────
    void normalise(const std::vector<double>& raw,
                   std::vector<double>&       out) const
    {
        for (int i = 0; i < d_raw_; ++i)
        {
            const double mu  = norm_mu_ [static_cast<std::size_t>(i)];
            const double std = norm_std_[static_cast<std::size_t>(i)];
            out[static_cast<std::size_t>(i)] =
                (raw[static_cast<std::size_t>(i)] - mu) / std;
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // RFF map: z ∈ R^D,  z_j = sqrt(2/D) · cos(omega_j^T · x + b_j)
    // Omega_ stored row-major: row j = omega_j ∈ R^{d_raw}
    // ─────────────────────────────────────────────────────────────────────
    void rff_map(const std::vector<double>& x,
                 std::vector<double>&       z) const
    {
        const double scale = std::sqrt(2.0 / static_cast<double>(D_));
        for (int j = 0; j < D_; ++j)
        {
            double dot_val = 0.0;
            for (int k = 0; k < d_raw_; ++k)
                dot_val += Omega_[static_cast<std::size_t>(j * d_raw_ + k)]
                           * x[static_cast<std::size_t>(k)];
            z[static_cast<std::size_t>(j)] =
                scale * std::cos(dot_val + b_[static_cast<std::size_t>(j)]);
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // Linear algebra helpers
    // ─────────────────────────────────────────────────────────────────────
    static double dot(const std::vector<double>& a,
                      const std::vector<double>& b)
    {
        double s = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    }

    static void mat_vec(const std::vector<double>& M,
                        const std::vector<double>& v,
                        std::vector<double>&       out)
    {
        const std::size_t d = v.size();
        std::fill(out.begin(), out.end(), 0.0);
        for (std::size_t r = 0; r < d; ++r)
            for (std::size_t c = 0; c < d; ++c)
                out[r] += M[r * d + c] * v[c];
    }

    void print_init_banner(double delta, uint64_t seed) const
    {
        std::cout << "[RFFRLSPredictor] initialised\n"
                  << "  n_features  : " << n_features_ << "\n"
                  << "  na          : " << na_   << "  (AR order)\n"
                  << "  nb          : " << nb_   << "  (exogenous lag)\n"
                  << "  d_raw       : " << d_raw_<< "  (regression vector dim)\n"
                  << "  D           : " << D_    << "  (random Fourier features)\n"
                  << "  sigma       : " << sigma_<< "  (kernel bandwidth)\n"
                  << "  lambda      : " << lambda_ << "\n"
                  << "  delta       : " << delta   << "  (P init scale)\n"
                  << "  norm_warmup : " << norm_warmup_   << "  ticks\n"
                  << "  warmup_total: " << warmup_needed_ << "  ticks\n"
                  << "  seed        : " << seed << "\n"
                  << "  P matrix    : " << D_ << "×" << D_
                  << " = " << (D_ * D_ * 8 / 1024) << " KB\n";
    }

    // ─────────────────────────────────────────────────────────────────────
    // Members
    // ─────────────────────────────────────────────────────────────────────

    // Hyperparameters
    int    n_features_, na_, nb_;
    int    d_raw_;              // raw regression dimension
    int    D_;                  // RFF dimension
    double sigma_, lambda_;
    int    norm_warmup_;
    int    warmup_needed_;

    // Random Fourier Feature parameters (sampled at construction, fixed)
    std::vector<double> Omega_;  // [D_ × d_raw_], row-major
    std::vector<double> b_;      // [D_]

    // RLS state
    std::vector<double> theta_;  // [D_]
    std::vector<double> P_;      // [D_ × D_], row-major

    // History buffers
    std::vector<double>              y_hist_;  // [na_], oldest first
    std::vector<std::vector<double>> u_hist_;  // [F][nb_], oldest first

    // Online normaliser (Welford)
    std::size_t         norm_n_ = 0;
    std::vector<double> norm_mu_;
    std::vector<double> norm_M2_;
    std::vector<double> norm_std_;

    // Scratch buffers — allocated once, reused every tick
    std::vector<double> phi_raw_;
    std::vector<double> phi_norm_;
    std::vector<double> z_;
    std::vector<double> Pz_;

    // State
    std::size_t ticks_pushed_    = 0;
    std::size_t n_updates_       = 0;
    double      last_pred_       = 0.0;
    double      running_mae_sum_ = 0.0;

    // Windowed MAE
    int                mae_window_;
    std::deque<double> mae_window_buf_;
    double             windowed_mae_sum_ = 0.0;

    // Persistence + logging
    std::string   theta_save_;
    int           log_every_;
    std::ofstream conv_log_;
};

#endif // RFF_RLS_PREDICTOR_H