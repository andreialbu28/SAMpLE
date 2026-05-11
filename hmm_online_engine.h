#ifndef HMM_ONLINE_ENGINE_H
#define HMM_ONLINE_ENGINE_H

/******************************************************************************
 * @file    hmm_online_engine.h
 * @brief   Online (incremental) Hidden Markov Model engine for power
 *          estimation.
 *
 * Design rationale
 * ----------------
 * The offline HMM_baum_welch_class trains on a full batch stored in the
 * global vectors from utils.h.  That design is fine for one-shot analysis
 * but cannot update itself as new measurements arrive — exactly what a
 * SystemC-AMS simulation needs when data streams tick by tick.
 *
 * This class is intentionally framework-agnostic (no SystemC headers).
 * The TDF module that owns it only calls three methods:
 *
 *   push_sample(state, power)   – ingest one new measurement
 *   predict(state)              – return estimated power for a state name
 *   retrain_if_due()            – run one Baum-Welch pass when the window
 *                                 is full (called from processing())
 *
 * Online strategy — sliding-window Baum-Welch
 * -------------------------------------------
 * We keep the last `window_size` samples in a circular buffer.  Every
 * `retrain_period` new samples we run a single Baum-Welch pass on that
 * window. This gives:
 *   • O(window_size * N^2) work per retrain, not O(all_data * N^2)
 *   • Adaptation to drift: old data naturally falls out of the window
 *   • A valid prediction even before the first retrain (uses the
 *     data-driven initialisation from the very first window fill)
 *
 * State encoding
 * --------------
 * States are identified by their string name (e.g. "Available",
 * "Bluetooth").  Internally we map them to integer indices 0..N-1.
 * New states seen at runtime are added dynamically (the matrices are
 * grown accordingly).
 *****************************************************************************/

#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Moved outside HMMOnlineEngine so it can be used as a default argument
// without triggering GCC's "default member initializer required before end
// of enclosing class" error.
struct HMMOnlineConfig
{
    int    window_size    = 150;
    int    retrain_period = 20;
    int    num_power_bins = 15;
    int    bw_iterations  = 5;
    double smoothing      = 1e-6;
    double learning_rate  = 0.3;

    // Blending
    int    hmm_warmup_retrains = 3;
    double hmm_blend_max       = 0.5;

    // State normalisation: strip a suffix from state names before indexing,
    // e.g. " Bluetooth" so "At Work (In the Office) Bluetooth" collapses
    // into "At Work (In the Office)".  Empty string = disabled.
    std::string strip_state_suffix = " Bluetooth";

    // Minimum per-state window fraction below which we skip HMM emission
    // and fall back to pure EMA (avoids noise from very rare states).
    double min_window_frac = 0.02;
};

class HMMOnlineEngine
{
public:
    // Keep the nested alias so existing call-sites (HMMOnlineEngine::Config)
    // still compile without any changes.
    using Config = HMMOnlineConfig;

    explicit HMMOnlineEngine(Config cfg = Config())
        : cfg_(cfg) {}

    // -------------------------------------------------------------------------
    // Public interface used by the TDF module
    // -------------------------------------------------------------------------

    /** Ingest one (state, power) observation from the data stream. */
    void push_sample(const std::string& state, double power)
    {
        const std::string ns = normalise(state);

        // Maintain sliding window
        window_states_.push_back(ns);
        window_powers_.push_back(power);
        if (static_cast<int>(window_states_.size()) > cfg_.window_size)
        {
            window_states_.pop_front();
            window_powers_.pop_front();
        }

        // Per-state EMA
        auto& rs = running_stats_[ns];
        rs.count++;
        const double alpha = (rs.count == 1) ? 1.0 : ema_alpha_;
        rs.mean = alpha * power + (1.0 - alpha) * rs.mean;
        const double delta = power - rs.mean;
        rs.m2 = (1.0 - alpha) * (rs.m2 + alpha * delta * delta);

        ++samples_since_retrain_;
    }

    /**
     * Trigger one Baum-Welch pass if enough new data has arrived.
     * Returns true when a retrain actually ran.
     */
    bool retrain_if_due()
    {
        if (samples_since_retrain_ < cfg_.retrain_period) return false;
        if (static_cast<int>(window_states_.size()) < 10)  return false;

        samples_since_retrain_ = 0;

        // Rebuild the state universe from the current window
        rebuild_state_index();
        discretize_window();
        ensure_matrices();

        // Run Baum-Welch on the window
        for (int iter = 0; iter < cfg_.bw_iterations; ++iter)
            run_bw_pass();

        ++retrain_count_;
        return true;
    }

    /**
     * Predict power for a given state name.
     *
     * Strategy
     * --------
     * 1. Normalise the state name (strip suffix like " Bluetooth").
     * 2. Use per-state EMA exclusively until hmm_warmup_retrains have run.
     * 3. After warmup blend EMA with HMM emission weighted by how well the
     *    state is represented in the current window.  States that are rare
     *    in the window get low HMM weight (their emission B row is stale).
     */
    double predict(const std::string& state) const
    {
        const std::string ns = normalise(state);

        // Per-state EMA (always available after first sample)
        double run_est = 0.0;
        auto rs_it = running_stats_.find(ns);
        if (rs_it != running_stats_.end())
            run_est = rs_it->second.mean;

        auto it = state_index_.find(ns);
        if (retrain_count_ < cfg_.hmm_warmup_retrains || it == state_index_.end())
            return run_est;

        // Window fraction for this (normalised) state
        int cnt = 0;
        for (const auto& ws : window_states_)
            if (ws == ns) ++cnt;
        const double wfrac = static_cast<double>(cnt)
                           / std::max(1, static_cast<int>(window_states_.size()));

        if (wfrac < cfg_.min_window_frac) return run_est;

        // HMM emission mean
        const int s = it->second;
        double hmm_est = 0.0;
        for (int j = 0; j < M_; ++j)
        {
            const double bin_center =
                power_min_ + (j + 0.5) * (power_max_ - power_min_) / M_;
            hmm_est += B_[s][j] * bin_center;
        }

        const double hmm_w = cfg_.hmm_blend_max * wfrac;
        return hmm_w * hmm_est + (1.0 - hmm_w) * run_est;
    }

    /**
     * Predict the most-probable next state (normalised name).
     */
    std::string predict_next_state(const std::string& current) const
    {
        const std::string ns = normalise(current);
        auto it = state_index_.find(ns);
        if (retrain_count_ == 0 || it == state_index_.end())
            return ns;

        const int s = it->second;
        const int N = static_cast<int>(state_names_.size());
        int best = s;
        for (int j = 0; j < N; ++j)
            if (A_[s][j] > A_[s][best]) best = j;
        return state_names_[best];
    }

    // Diagnostic accessors
    int    retrain_count()    const { return retrain_count_; }
    int    num_states()       const { return static_cast<int>(state_names_.size()); }
    int    window_fill()      const { return static_cast<int>(window_states_.size()); }
    double running_mean(const std::string& s) const
    {
        auto it = running_stats_.find(s);
        return (it != running_stats_.end()) ? it->second.mean : 0.0;
    }

private:
    // -------------------------------------------------------------------------
    // Internal helpers
    // -------------------------------------------------------------------------

    struct RunningStats { double mean = 0.0, m2 = 0.0; int count = 0; };

    // Strip cfg_.strip_state_suffix from a state name if present.
    // "At Work (In the Office) Bluetooth" → "At Work (In the Office)"
    std::string normalise(const std::string& s) const
    {
        if (cfg_.strip_state_suffix.empty()) return s;
        const auto& suf = cfg_.strip_state_suffix;
        if (s.size() >= suf.size() &&
            s.compare(s.size() - suf.size(), suf.size(), suf) == 0)
            return s.substr(0, s.size() - suf.size());
        return s;
    }

    static constexpr double ema_alpha_ = 0.05; // ~20-sample EMA memory

    void rebuild_state_index()
    {
        // Merge any new (normalised) states seen in the current window
        for (const auto& s : window_states_)
        {
            // window already contains normalised names (push_sample normalises)
            if (state_index_.find(s) == state_index_.end())
            {
                state_index_[s] = static_cast<int>(state_names_.size());
                state_names_.push_back(s);
            }
        }
    }

    void ensure_matrices()
    {
        const int N = static_cast<int>(state_names_.size());

        // Grow A if new states were added
        for (int i = static_cast<int>(A_.size()); i < N; ++i)
            A_.push_back(std::vector<double>(N, 1.0 / N));
        for (auto& row : A_)
            row.resize(N, 1.0 / N); // new columns for existing rows

        // Grow pi
        pi_.resize(N, 1.0 / N);
        { double s = std::accumulate(pi_.begin(), pi_.end(), 0.0);
          for (auto& v : pi_) v /= s; }

        // Grow B
        for (int i = static_cast<int>(B_.size()); i < N; ++i)
            B_.push_back(std::vector<double>(M_, 1.0 / M_));
    }

    void discretize_window()
    {
        const int T = static_cast<int>(window_powers_.size());
        power_min_ = *std::min_element(window_powers_.begin(), window_powers_.end());
        power_max_ = *std::max_element(window_powers_.begin(), window_powers_.end());
        if (power_max_ <= power_min_) power_max_ = power_min_ + 1.0;

        M_ = cfg_.num_power_bins;
        obs_seq_.resize(T);
        state_seq_.resize(T);

        const double bw = (power_max_ - power_min_) / M_;
        for (int t = 0; t < T; ++t)
        {
            int bin = static_cast<int>((window_powers_[t] - power_min_) / bw);
            obs_seq_[t]   = std::min(M_ - 1, bin);
            state_seq_[t] = state_index_.at(window_states_[t]);
        }
    }

    // One full Baum-Welch pass (forward–backward–update) on the window
    void run_bw_pass()
    {
        const int T = static_cast<int>(obs_seq_.size());
        const int N = static_cast<int>(state_names_.size());

        // ---------- Forward ----------
        std::vector<std::vector<double>> alpha(T, std::vector<double>(N, 0.0));
        std::vector<double> scale(T, 0.0);

        for (int i = 0; i < N; ++i)
        {
            alpha[0][i] = pi_[i] * B_[i][obs_seq_[0]];
            scale[0]   += alpha[0][i];
        }
        if (scale[0] < 1e-300) scale[0] = 1.0;
        for (int i = 0; i < N; ++i) alpha[0][i] /= scale[0];

        for (int t = 1; t < T; ++t)
        {
            for (int j = 0; j < N; ++j)
            {
                for (int i = 0; i < N; ++i)
                    alpha[t][j] += alpha[t-1][i] * A_[i][j];
                alpha[t][j] *= B_[j][obs_seq_[t]];
                scale[t]    += alpha[t][j];
            }
            if (scale[t] < 1e-300) scale[t] = 1.0;
            for (int j = 0; j < N; ++j) alpha[t][j] /= scale[t];
        }

        // ---------- Backward ----------
        std::vector<std::vector<double>> beta(T, std::vector<double>(N, 0.0));
        for (int i = 0; i < N; ++i)
            beta[T-1][i] = (scale[T-1] > 0) ? 1.0 / scale[T-1] : 1.0 / N;

        for (int t = T-2; t >= 0; --t)
            for (int i = 0; i < N; ++i)
            {
                for (int j = 0; j < N; ++j)
                    beta[t][i] += A_[i][j] * B_[j][obs_seq_[t+1]] * beta[t+1][j];
                if (scale[t] > 0) beta[t][i] /= scale[t];
            }

        // ---------- Gamma & Xi ----------
        std::vector<std::vector<double>> gamma(T, std::vector<double>(N, 0.0));
        for (int t = 0; t < T; ++t)
        {
            double sum = 0.0;
            for (int i = 0; i < N; ++i) { gamma[t][i] = alpha[t][i] * beta[t][i]; sum += gamma[t][i]; }
            if (sum > 1e-300) for (int i = 0; i < N; ++i) gamma[t][i] /= sum;
            else              for (int i = 0; i < N; ++i) gamma[t][i]  = 1.0/N;
        }

        // (xi is only needed for A update — we compute it on-the-fly below)

        // ---------- Update ----------
        const double sm = cfg_.smoothing;
        const double lr = cfg_.learning_rate;

        // pi
        for (int i = 0; i < N; ++i)
            pi_[i] = lr * (gamma[0][i] + sm) + (1.0 - lr) * pi_[i];
        { double s = std::accumulate(pi_.begin(), pi_.end(), 0.0);
          for (auto& v : pi_) v /= s; }

        // A
        std::vector<std::vector<double>> new_A(N, std::vector<double>(N, sm));
        for (int t = 0; t < T-1; ++t)
        {
            double denom = 0.0;
            for (int i = 0; i < N; ++i) denom += gamma[t][i];
            if (denom < 1e-300) continue;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    new_A[i][j] += (alpha[t][i] * A_[i][j] *
                                    B_[j][obs_seq_[t+1]] * beta[t+1][j]) / denom;
        }
        for (int i = 0; i < N; ++i)
        {
            double s = std::accumulate(new_A[i].begin(), new_A[i].end(), 0.0);
            for (int j = 0; j < N; ++j)
                A_[i][j] = lr * (new_A[i][j] / s) + (1.0 - lr) * A_[i][j];
        }

        // B
        std::vector<std::vector<double>> new_B(N, std::vector<double>(M_, sm));
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < N; ++i)
                new_B[i][obs_seq_[t]] += gamma[t][i];

        for (int i = 0; i < N; ++i)
        {
            double s = std::accumulate(new_B[i].begin(), new_B[i].end(), 0.0);
            for (int j = 0; j < M_; ++j)
                B_[i][j] = lr * (new_B[i][j] / s) + (1.0 - lr) * B_[i][j];
        }
    }

    // -------------------------------------------------------------------------
    // State
    // -------------------------------------------------------------------------
    Config cfg_;

    // Sliding window (deque = O(1) push_back / pop_front)
    std::deque<std::string> window_states_;
    std::deque<double>      window_powers_;

    // Discretised sequences built from the window at each retrain
    std::vector<int> obs_seq_;
    std::vector<int> state_seq_;

    // State registry
    std::map<std::string, int> state_index_;
    std::vector<std::string>   state_names_;

    // HMM parameters
    std::vector<double>              pi_;
    std::vector<std::vector<double>> A_;
    std::vector<std::vector<double>> B_;

    // Power discretisation (recomputed at each retrain from window extrema)
    double power_min_ = 0.0, power_max_ = 1.0;
    int    M_         = 15;

    // Online statistics
    std::map<std::string, RunningStats> running_stats_;
    int samples_since_retrain_ = 0;
    int retrain_count_         = 0;
};

#endif // HMM_ONLINE_ENGINE_H