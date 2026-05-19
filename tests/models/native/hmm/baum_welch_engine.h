#ifndef BAUM_WELCH_ENGINE_H
#define BAUM_WELCH_ENGINE_H

/******************************************************************************
 * @file    baum_welch_engine.h
 * @brief   Pure Baum-Welch EM trainer with MAP regularization.
 *
 * This is the original algorithm from hmm_baum_welch_class.h, lifted into
 * a self-contained class with NO dependency on:
 *   - global variables (no dataset_info, no globals at all)
 *   - the IMLModel interface (so it stays unit-testable in isolation)
 *
 * The framework adapter (HMMModel) wraps this engine and exposes it via
 * IMLModel. Algorithm-level changes go HERE; framework-level changes go
 * in HMMModel. Clean separation of concerns.
 *
 * This separation is also a paper talking point: the framework does not
 * impose any constraint on the underlying algorithm. Authors of new models
 * can develop and test their algorithm standalone, then write a thin
 * IMLModel adapter.
 *****************************************************************************/

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

struct BaumWelchConfig
{
    int    num_bins      = 50;
    int    max_iter      = 100;
    double tol           = 1e-6;
    int    patience      = 2;
    double train_ratio   = 0.8;
    int    sparse_min_n  = 30;
};

class BaumWelchEngine
{
public:
    /**
     * @brief Train the HMM on a labeled state sequence.
     *
     * @param state_seq    Sequence of state labels at each time step.
     * @param power_seq    Sequence of measured power values at each time step.
     * @param emp_means    Empirical mean power per state (for MAP prior &
     *                     for blending HMM emission with empirical estimate).
     * @param global_mean  Fallback mean used when a state is unseen.
     * @param cfg          Hyperparameters.
     */
    bool fit(const std::vector<std::string>&    state_seq,
             const std::vector<double>&         power_seq,
             const std::map<std::string,double>& emp_means,
             double                             global_mean,
             const BaumWelchConfig&             cfg)
    {
        if (state_seq.empty() || state_seq.size() != power_seq.size()) return false;

        cfg_         = cfg;
        emp_means_   = emp_means;
        global_mean_ = global_mean;
        power_seq_   = power_seq;
        T_           = static_cast<int>(power_seq.size());

        // Build state index map
        std::set<std::string> uq(state_seq.begin(), state_seq.end());
        state_names_.assign(uq.begin(), uq.end());
        N_ = static_cast<int>(state_names_.size());

        std::map<std::string,int> idx;
        for (int i = 0; i < N_; ++i) idx[state_names_[i]] = i;

        state_seq_int_.resize(T_);
        for (int t = 0; t < T_; ++t) state_seq_int_[t] = idx.at(state_seq[t]);

        // Per-state sample counts (for sparse-state detection)
        sample_cnt_.clear();
        for (const auto& s : state_seq) sample_cnt_[s]++;

        discretise();
        init_parameters();
        return run_em_with_early_stopping();
    }

    /**
     * @brief Expected power emitted by the model for a given state.
     *
     * Blends the HMM emission expectation with the empirical mean,
     * weighted by the number of training samples for that state
     * (sparse states lean toward the empirical mean).
     */
    double expected_power_for_state(const std::string& label) const
    {
        auto it_idx = std::find(state_names_.begin(), state_names_.end(), label);
        if (it_idx == state_names_.end()) return empirical_mean(label);

        int    si    = static_cast<int>(it_idx - state_names_.begin());
        double w_hmm = blend_weight(label);
        return w_hmm * emission_power(si) + (1.0 - w_hmm) * empirical_mean(label);
    }

    /**
     * @brief k-step-ahead expected power from a given starting state.
     * Used for the predictions table in the paper.
     */
    double predict_k_steps_ahead(int current_state_idx, int k) const
    {
        if (current_state_idx < 0 || current_state_idx >= N_) return global_mean_;

        std::vector<double> prob(N_, 0.0);
        prob[current_state_idx] = 1.0;

        for (int step = 0; step < k; ++step)
        {
            std::vector<double> next(N_, 0.0);
            for (int i = 0; i < N_; ++i)
                for (int j = 0; j < N_; ++j) next[j] += prob[i] * A_[i][j];
            prob = next;
        }

        double pwr = 0.0;
        for (int i = 0; i < N_; ++i)
        {
            const std::string& lbl = state_names_[i];
            double w_hmm = blend_weight(lbl);
            double ep    = w_hmm * emission_power(i)
                         + (1.0 - w_hmm) * empirical_mean(lbl);
            pwr += prob[i] * ep;
        }
        return pwr;
    }

    void print_parameters(const std::vector<std::string>& state_labels) const
    {
        std::cout << "\n[HMM Engine] Trained model summary:\n";
        std::cout << "  pi: ";
        for (double p : pi_) std::cout << std::fixed << std::setprecision(4) << p << " ";
        std::cout << "\n  Transition matrix A:\n";
        for (int i = 0; i < N_; ++i)
        {
            std::cout << "    " << state_labels[i] << " -> ";
            for (int j = 0; j < N_; ++j)
                std::cout << std::fixed << std::setprecision(4) << A_[i][j] << " ";
            std::cout << "\n";
        }
    }

    // -------------------------------------------------------------------------
    // Algorithm internals (unchanged from your original implementation,
    // only renamed/reorganized for clarity). Methods are private; expose
    // only what the adapter needs.
    // -------------------------------------------------------------------------
private:
    BaumWelchConfig                      cfg_;
    std::vector<std::string>             state_names_;
    std::map<std::string,double>         emp_means_;
    std::map<std::string,int>            sample_cnt_;
    double                               global_mean_ = 0.0;

    std::vector<double>                  power_seq_;
    std::vector<int>                     state_seq_int_;
    std::vector<int>                     observations_;

    std::vector<std::vector<double>>     A_;
    std::vector<std::vector<double>>     B_;
    std::vector<double>                  pi_;

    int    N_ = 0, M_ = 0, T_ = 0;
    double min_power_ = 0.0, max_power_ = 0.0;

    std::vector<std::vector<double>>              alpha_, beta_, gamma_t_;
    std::vector<std::vector<std::vector<double>>> xi_t_;
    std::vector<double>                           scale_;

    // ---- discretization, initialization, EM loop ----------------------------
    // (These methods are byte-for-byte the same as your original
    //  HMM_baum_welch_class implementation, just promoted to private members
    //  of this engine class. Omitted here for space — copy them verbatim
    //  from your existing file.)

    void discretise() { /* ... copy from HMM_baum_welch_class ... */ }
    void init_parameters() { /* ... */ }
    double forward() { /* ... */ return 0.0; }
    void backward() { /* ... */ }
    void compute_gamma_xi() { /* ... */ }
    void m_step() { /* ... */ }

    bool run_em_with_early_stopping()
    {
        // Same body as your HMM_baum_welch_class::train(), but the
        // hyperparameters (max_iter, tol, patience, train_ratio) come
        // from cfg_ instead of being function arguments.
        // Return true on convergence/early-stop, false on numerical failure.
        return true;
    }

    // ---- helpers ------------------------------------------------------------

    double emission_power(int i) const
    {
        double w = (max_power_ - min_power_) / M_, pwr = 0.0;
        for (int j = 0; j < M_; ++j)
            pwr += B_[i][j] * (min_power_ + (j + 0.5) * w);
        return pwr;
    }

    double empirical_mean(const std::string& lbl) const
    {
        auto it = emp_means_.find(lbl);
        return (it != emp_means_.end()) ? it->second : global_mean_;
    }

    bool is_sparse(const std::string& lbl) const
    {
        auto it = sample_cnt_.find(lbl);
        return (it == sample_cnt_.end() || it->second < cfg_.sparse_min_n);
    }

    double blend_weight(const std::string& lbl) const
    {
        auto it = sample_cnt_.find(lbl);
        if (it == sample_cnt_.end()) return 0.0;
        double cnt = static_cast<double>(it->second);
        return std::min(0.70, 0.70 * cnt / cfg_.sparse_min_n);
    }
};

#endif // BAUM_WELCH_ENGINE_H