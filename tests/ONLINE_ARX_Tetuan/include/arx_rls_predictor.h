#ifndef ARX_RLS_PREDICTOR_H
#define ARX_RLS_PREDICTOR_H

/******************************************************************************
 * @file    arx_rls_predictor.h
 * @brief   Online ARX model trained with Recursive Least Squares (RLS).
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * MODEL DEFINITION
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * An ARX (AutoRegressive with eXogenous inputs) model predicts y(t) as a
 * linear combination of:
 *
 *   AR part      : y(t-1), y(t-2), …, y(t-na)
 *   Exogenous    : u_0(t-1), …, u_0(t-nb),
 *                  u_1(t-1), …, u_1(t-nb),
 *                  …,
 *                  u_{F-1}(t-1), …, u_{F-1}(t-nb)
 *   Bias         : 1.0
 *
 * Regression vector: phi(t) ∈ R^d,   d = na + nb·F + 1
 * Prediction:        y_hat(t) = phi(t)^T · theta
 *
 * For the Tetuan dataset with F=11, na=2, nb=1:
 *   d = 2 + 1·11 + 1 = 14 parameters
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * RECURSIVE LEAST SQUARES WITH FORGETTING FACTOR λ
 * ═══════════════════════════════════════════════════════════════════════════
 *
 * After observing ground truth y(t) at each tick:
 *
 *   innovation:  e(t)      = y(t) - phi(t)^T · theta(t-1)
 *   gain:        k(t)      = P(t-1)·phi(t) / (λ + phi(t)^T·P(t-1)·phi(t))
 *   theta:       theta(t)  = theta(t-1) + k(t) · e(t)
 *   covariance:  P(t)      = [P(t-1) - k(t)·phi(t)^T·P(t-1)] / λ
 *
 * λ ∈ (0,1]:
 *   λ = 1.00  → infinite memory (standard batch LS on all past data)
 *   λ = 0.99  → effective window ≈ 1/(1-λ) = 100 samples
 *   λ = 0.95  → effective window ≈  20 samples  (fast adaptation)
 *
 * P(0) = delta·I.  Large delta → high uncertainty → fast early learning.
 *
 * ═══════════════════════════════════════════════════════════════════════════
 * DEBUG OUTPUT
 * ═══════════════════════════════════════════════════════════════════════════
 *
 *  --log-every N         console: one-line update summary (e, |k|, MAE)
 *  --theta-log PATH      file:    theta snapshot every theta-log-every updates
 *  --conv-log PATH       file:    per-update (e, |k|, |err|, windowed_mae)
 *  --debug-model N       console: formatted theta table every N samples
 *****************************************************************************/

#include "base_predictor.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

class ARXRLSPredictor : public IPredictor
{
public:
    // ─────────────────────────────────────────────────────────────────────
    // Configuration
    // ─────────────────────────────────────────────────────────────────────
    struct Config
    {
        int    n_features = 11;
        int    na         = 2;
        int    nb         = 1;
        double lambda     = 0.99;
        double delta      = 1e4;

        std::string theta_init_path = "";
        std::string theta_save_path = "";

        // Feature names injected by sc_main for labelled printouts
        std::vector<std::string> feature_names = {};

        // Console update log interval (0 = off)
        int log_every = 0;

        // Theta snapshot file + interval (0 = off)
        std::string theta_log_path  = "";
        int         theta_log_every = 0;

        // Per-update convergence metrics file (empty = off)
        std::string convergence_log_path = "";

        // Windowed MAE window width (#samples)
        int mae_window = 100;
    };

    // ─────────────────────────────────────────────────────────────────────
    // Construction / destruction
    // ─────────────────────────────────────────────────────────────────────
    explicit ARXRLSPredictor(const Config& cfg)
        : n_features_     (cfg.n_features),
          na_             (cfg.na),
          nb_             (cfg.nb),
          lambda_         (cfg.lambda),
          theta_save_     (cfg.theta_save_path),
          log_every_      (cfg.log_every),
          theta_log_every_(cfg.theta_log_every),
          mae_window_     (std::max(1, cfg.mae_window))
    {
        if (n_features_ <= 0)
            throw std::invalid_argument("ARXRLSPredictor: n_features must be > 0");
        if (na_ < 0 || nb_ < 0)
            throw std::invalid_argument("ARXRLSPredictor: na and nb must be >= 0");
        if (lambda_ <= 0.0 || lambda_ > 1.0)
            throw std::invalid_argument("ARXRLSPredictor: lambda must be in (0,1]");

        d_ = na_ + nb_ * n_features_ + 1;

        build_param_names(cfg.feature_names);

        theta_.assign(static_cast<std::size_t>(d_), 0.0);
        if (!cfg.theta_init_path.empty())
            load_theta(cfg.theta_init_path);

        P_.assign(static_cast<std::size_t>(d_ * d_), 0.0);
        for (int i = 0; i < d_; ++i)
            P_[static_cast<std::size_t>(i * d_ + i)] = cfg.delta;

        y_hist_.assign(static_cast<std::size_t>(std::max(na_, 1)), 0.0);
        u_hist_.resize(static_cast<std::size_t>(n_features_));
        for (auto& col : u_hist_)
            col.assign(static_cast<std::size_t>(std::max(nb_, 1)), 0.0);

        warmup_needed_ = std::max(na_, nb_);

        // Open theta log file
        if (!cfg.theta_log_path.empty() && cfg.theta_log_every > 0)
        {
            theta_log_.open(cfg.theta_log_path);
            if (theta_log_.is_open())
            {
                theta_log_ << "update_idx";
                for (const auto& n : param_names_)
                    theta_log_ << "," << n;
                theta_log_ << "\n";
            }
            else
                std::cerr << "[ARXRLSPredictor] WARNING: cannot open "
                          << cfg.theta_log_path << "\n";
        }

        // Open convergence log file
        if (!cfg.convergence_log_path.empty())
        {
            conv_log_.open(cfg.convergence_log_path);
            if (conv_log_.is_open())
                conv_log_ << "update_idx,innovation_e_W,"
                          << "gain_norm,abs_error_W,windowed_mae_W\n";
            else
                std::cerr << "[ARXRLSPredictor] WARNING: cannot open "
                          << cfg.convergence_log_path << "\n";
        }

        print_init_banner(cfg.delta);
    }

    ~ARXRLSPredictor() override
    {
        if (!theta_save_.empty()) save_theta(theta_save_);
        if (theta_log_.is_open()) theta_log_.close();
        if (conv_log_.is_open())  conv_log_.close();
    }

    // ─────────────────────────────────────────────────────────────────────
    // IPredictor interface
    // ─────────────────────────────────────────────────────────────────────

    void push(const std::vector<double>& raw) override
    {
        if (static_cast<int>(raw.size()) != n_features_)
        {
            std::cerr << "[ARXRLSPredictor] push: expected " << n_features_
                      << " features, got " << raw.size() << " — ignored\n";
            return;
        }
        for (int f = 0; f < n_features_; ++f)
        {
            auto& col = u_hist_[static_cast<std::size_t>(f)];
            col.erase(col.begin());
            col.push_back(raw[static_cast<std::size_t>(f)]);
        }
        ++ticks_pushed_;
    }

    bool ready() const override
    {
        return ticks_pushed_ > static_cast<std::size_t>(warmup_needed_);
    }

    double predict() override
    {
        if (!ready())
        {
            std::cerr << "[ARXRLSPredictor] predict() during warm-up — returning 0\n";
            return last_pred_;
        }
        build_phi(phi_buf_);
        last_pred_ = dot(phi_buf_, theta_);
        return last_pred_;
    }

    double last_prediction() const override { return last_pred_; }
    int    num_features()    const override { return n_features_; }
    std::string backend_name() const override { return "ARX-RLS"; }

    // ─────────────────────────────────────────────────────────────────────
    // Online RLS update — call once per tick, AFTER predict()
    // ─────────────────────────────────────────────────────────────────────
    void update(double y_true)
    {
        if (!ready()) return;

        build_phi(phi_buf_);

        // Innovation
        const double y_hat = dot(phi_buf_, theta_);
        const double e     = y_true - y_hat;

        // Pphi = P · phi
        std::vector<double> Pphi(static_cast<std::size_t>(d_), 0.0);
        mat_vec(P_, phi_buf_, Pphi);

        // Denominator: λ + phi^T · P · phi
        const double denom = lambda_ + dot(phi_buf_, Pphi);
        if (std::abs(denom) < 1e-12)
        {
            std::cerr << "[ARXRLSPredictor] degenerate RLS denominator — skipping update\n";
            return;
        }

        // Gain norm ||k|| = ||Pphi|| / |denom| (scalar diagnostic)
        double gain_sq = 0.0;
        for (double v : Pphi) gain_sq += v * v;
        const double gain_norm = std::sqrt(gain_sq) / std::abs(denom);

        // theta update
        const double gain_scalar = e / denom;
        for (int i = 0; i < d_; ++i)
            theta_[static_cast<std::size_t>(i)] +=
                gain_scalar * Pphi[static_cast<std::size_t>(i)];

        // P update (rank-1 downdate + forgetting)
        for (int r = 0; r < d_; ++r)
            for (int c = 0; c < d_; ++c)
            {
                const auto idx = static_cast<std::size_t>(r * d_ + c);
                P_[idx] = (P_[idx]
                    - Pphi[static_cast<std::size_t>(r)]
                      * Pphi[static_cast<std::size_t>(c)] / denom)
                    / lambda_;
            }

        // Slide y_hist
        y_hist_.erase(y_hist_.begin());
        y_hist_.push_back(y_true);

        ++n_updates_;

        // Running MAE
        const double abs_err = std::abs(e);
        running_mae_sum_ += abs_err;

        // Windowed MAE
        mae_window_buf_.push_back(abs_err);
        windowed_mae_sum_ += abs_err;
        if (static_cast<int>(mae_window_buf_.size()) > mae_window_)
        {
            windowed_mae_sum_ -= mae_window_buf_.front();
            mae_window_buf_.pop_front();
        }
        const double w_mae = windowed_mae_sum_ / mae_window_buf_.size();

        // ── Console log ────────────────────────────────────────────────
        if (log_every_ > 0 &&
            (n_updates_ % static_cast<std::size_t>(log_every_) == 0))
        {
            std::cout << std::fixed
                      << "[ARX|upd " << std::setw(6) << n_updates_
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

        // ── Theta snapshot file ────────────────────────────────────────
        if (theta_log_.is_open() && theta_log_every_ > 0 &&
            (n_updates_ % static_cast<std::size_t>(theta_log_every_) == 0))
        {
            theta_log_ << n_updates_;
            for (double v : theta_)
                theta_log_ << "," << std::fixed << std::setprecision(8) << v;
            theta_log_ << "\n";
        }

        // ── Convergence log file ───────────────────────────────────────
        if (conv_log_.is_open())
        {
            conv_log_ << n_updates_ << ","
                      << std::fixed << std::setprecision(4)
                      << e          << ","
                      << gain_norm  << ","
                      << abs_err    << ","
                      << w_mae      << "\n";
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // Diagnostics
    // ─────────────────────────────────────────────────────────────────────

    std::size_t num_updates()  const { return n_updates_; }
    std::size_t ticks_pushed() const { return ticks_pushed_; }
    int         dim()          const { return d_; }

    double running_mae() const
    { return n_updates_ > 0 ? running_mae_sum_ / n_updates_ : 0.0; }

    double windowed_mae() const
    {
        if (mae_window_buf_.empty()) return 0.0;
        return windowed_mae_sum_ / mae_window_buf_.size();
    }

    std::vector<double>      theta()       const { return theta_; }
    std::vector<std::string> param_names() const { return param_names_; }

    /**
     * @brief Print a formatted, labelled theta table to stdout.
     *
     *   ┌─────────────────────────────────────────────────────┐
     *   │  ARX-RLS theta  [sample 200]  (update 198)         │
     *   ├───────┬─────────────────────────┬────────────────────┤
     *   │  idx  │  parameter              │  value             │
     *   ├───────┼─────────────────────────┼────────────────────┤
     *   │    0  │  y(t-1)                 │         -0.2743    │
     *   │    1  │  y(t-2)                 │          0.8049    │
     *   │    2  │  temp_outdoor(t-1)      │       -136.3243    │
     *   ...
     *   └───────┴─────────────────────────┴────────────────────┘
     */
    void print_theta(const std::string& label = "") const
    {
        const std::string title =
            "  ARX-RLS theta" +
            (label.empty() ? "" : "  [" + label + "]") +
            "  (update " + std::to_string(n_updates_) + ")";

        std::cout
            << "\n┌─────────────────────────────────────────────────────┐\n"
            << "│" << std::left << std::setw(53) << title << "│\n"
            << "├───────┬─────────────────────────┬────────────────────┤\n"
            << "│  idx  │  parameter              │  value             │\n"
            << "├───────┼─────────────────────────┼────────────────────┤\n";

        for (int i = 0; i < d_; ++i)
        {
            const std::string& nm = (i < static_cast<int>(param_names_.size()))
                                    ? param_names_[static_cast<std::size_t>(i)]
                                    : "?";
            std::cout
                << "│ " << std::right << std::setw(4) << i
                << "  │  " << std::left << std::setw(23) << nm
                << "│" << std::right << std::setw(16)
                << std::fixed << std::setprecision(4)
                << theta_[static_cast<std::size_t>(i)]
                << "    │\n";
        }
        std::cout
            << "└───────┴─────────────────────────┴────────────────────┘\n";
    }

    /** Print a short convergence statistics block to stdout. */
    void print_convergence_stats() const
    {
        std::cout
            << "\n┌─────────────────────────────────────────────────────┐\n"
            << "│  ARX-RLS convergence statistics                     │\n"
            << "├─────────────────────────────────────────────────────┤\n"
            << "│  Updates performed         : "
            << std::left << std::setw(24) << n_updates_ << "│\n"
            << "│  Running MAE               : "
            << std::left << std::setw(17) << std::fixed << std::setprecision(2)
            << running_mae() << " W      │\n"
            << "│  Windowed MAE (last "
            << std::right << std::setw(4) << mae_window_ << " smp): "
            << std::left << std::setw(17) << windowed_mae() << " W      │\n"
            << "└─────────────────────────────────────────────────────┘\n";
    }

    void save_theta(const std::string& path) const
    {
        std::ofstream f(path);
        if (!f.is_open())
        { std::cerr << "[ARXRLSPredictor] cannot save theta -> " << path << "\n"; return; }
        for (double v : theta_) f << std::setprecision(14) << v << "\n";
        std::cout << "[ARXRLSPredictor] theta saved -> " << path
                  << "  (" << d_ << " params)\n";
    }

    void load_theta(const std::string& path)
    {
        std::ifstream f(path);
        if (!f.is_open())
            throw std::runtime_error("ARXRLSPredictor: cannot open " + path);
        std::vector<double> vals;
        double v;
        while (f >> v) vals.push_back(v);
        if (static_cast<int>(vals.size()) != d_)
            throw std::runtime_error(
                "ARXRLSPredictor: theta file has " +
                std::to_string(vals.size()) +
                " values, expected " + std::to_string(d_));
        theta_ = vals;
        std::cout << "[ARXRLSPredictor] theta loaded from " << path << "\n";
    }

private:
    // ─────────────────────────────────────────────────────────────────────
    // Build phi(t)
    // ─────────────────────────────────────────────────────────────────────
    void build_phi(std::vector<double>& out) const
    {
        out.resize(static_cast<std::size_t>(d_));
        int pos = 0;
        for (int i = na_; i >= 1; --i)
            out[static_cast<std::size_t>(pos++)] =
                y_hist_[static_cast<std::size_t>(na_ - i)];
        for (int f = 0; f < n_features_; ++f)
        {
            const auto& col = u_hist_[static_cast<std::size_t>(f)];
            for (int i = nb_; i >= 1; --i)
                out[static_cast<std::size_t>(pos++)] =
                    col[static_cast<std::size_t>(nb_ - i)];
        }
        out[static_cast<std::size_t>(pos++)] = 1.0;
        assert(pos == d_);
    }

    // ─────────────────────────────────────────────────────────────────────
    // Build human-readable names for each theta component
    // ─────────────────────────────────────────────────────────────────────
    void build_param_names(const std::vector<std::string>& feat)
    {
        param_names_.clear();
        for (int i = 1; i <= na_; ++i)
            param_names_.push_back("y(t-" + std::to_string(i) + ")");
        for (int f = 0; f < n_features_; ++f)
        {
            const std::string fn = (f < static_cast<int>(feat.size()))
                                   ? feat[static_cast<std::size_t>(f)]
                                   : ("u" + std::to_string(f));
            for (int i = 1; i <= nb_; ++i)
                param_names_.push_back(fn + "(t-" + std::to_string(i) + ")");
        }
        param_names_.push_back("bias");
    }

    void print_init_banner(double delta) const
    {
        std::cout << "[ARXRLSPredictor] initialised\n"
                  << "  n_features : " << n_features_ << "\n"
                  << "  na         : " << na_  << "    (AR order)\n"
                  << "  nb         : " << nb_  << "    (exogenous order)\n"
                  << "  d (params) : " << d_   << "\n"
                  << "  lambda     : " << lambda_ << "\n"
                  << "  delta      : " << delta   << "  (P init scale)\n"
                  << "  warmup     : " << warmup_needed_ << " tick(s)\n"
                  << "  parameters :\n";
        for (int i = 0; i < d_; ++i)
            std::cout << "    [" << std::setw(2) << i << "]  "
                      << param_names_[static_cast<std::size_t>(i)] << "\n";
    }

    // ─────────────────────────────────────────────────────────────────────
    // Linear algebra helpers (no external deps)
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

    // ─────────────────────────────────────────────────────────────────────
    // Members
    // ─────────────────────────────────────────────────────────────────────
    int    n_features_, na_, nb_, d_;
    double lambda_;
    int    warmup_needed_;

    std::vector<double> theta_;   // [d_]
    std::vector<double> P_;       // [d_ x d_], row-major

    std::vector<double>              y_hist_;  // [na_], oldest first
    std::vector<std::vector<double>> u_hist_;  // [F][nb_], oldest first

    mutable std::vector<double> phi_buf_;      // reused scratch

    std::size_t ticks_pushed_     = 0;
    std::size_t n_updates_        = 0;
    double      last_pred_        = 0.0;
    double      running_mae_sum_  = 0.0;

    int                mae_window_;
    std::deque<double> mae_window_buf_;
    double             windowed_mae_sum_ = 0.0;

    std::string              theta_save_;
    int                      log_every_;
    int                      theta_log_every_;
    std::vector<std::string> param_names_;

    std::ofstream theta_log_;
    std::ofstream conv_log_;
};

#endif // ARX_RLS_PREDICTOR_H