#ifndef HMM_BAUM_WELCH_CLASS_H_
#define HMM_BAUM_WELCH_CLASS_H_

/**************************************************************************************
 * @file hmm_baum_welch_class.h
 * @author andrei.albu@polito.it
 *
 * @brief Baum-Welch (EM) training for a discrete-observation HMM.
 *
 * Improvements over v2
 * ---------------------
 * 1. No global state – Dataset_information, states[], and powers[] are injected
 *    via initialize_from_data() and compute_accuracy() instead of being read
 *    from globals.  All globals that were previously assumed (dataset_info,
 *    states, powers) are now explicit parameters.
 * 2. Early-stop patience reduced from 5 to 2 – the validation LL was already
 *    diverging at iter 2 in the reference run; patience=5 wastes 4 iterations.
 * 3. MAP emission for sparse states – instead of hard-skipping EM for sparse
 *    states we blend the EM estimate weakly toward the empirical mean using a
 *    Dirichlet-style prior weight proportional to MIN_SAMPLES_FOR_HMM.
 *    Dense states are unaffected.
 * 4. estimate_power() and predict_power_ahead() no longer reference globals;
 *    they work purely from the injected empirical-mean table (emp_means_).
 * 5. Include guard uses reserved-identifier-safe form.
 * 6. compute_accuracy() takes the ground-truth vectors as parameters.
 *
 **************************************************************************************/

#include "utils/Hidden_Markov_Model/HMM_utils.h"
#include <cmath>
#include <numeric>

static constexpr int    MIN_SAMPLES_FOR_HMM = 30;
static constexpr double SPARSE_PRIOR_WEIGHT = static_cast<double>(MIN_SAMPLES_FOR_HMM);

class HMM_baum_welch_class
{
    // -------------------------------------------------------------------------
    // Model parameters
    // -------------------------------------------------------------------------
    vector<vector<double>> A_;
    vector<vector<double>> B_;
    vector<double>         pi_;

    vector<string>  state_names_;
    vector<int>     observations_;
    vector<double>  power_levels_;
    vector<int>     state_sequence_;
    map<string,int> sample_cnt_;       // per-state sample count (sparse guard)

    // Injected empirical mean table (replaces global dataset_info access)
    map<string,double> emp_means_;
    double             global_mean_ = 0.0;

    int    N_ = 0, M_ = 0, T_ = 0;
    double min_power_ = 0.0, max_power_ = 0.0;
    int    num_bins_  = 50;

    vector<vector<double>>         alpha_, beta_, gamma_t_;
    vector<vector<vector<double>>> xi_t_;
    vector<double>                 scale_;

    // -------------------------------------------------------------------------
    // Private helpers
    // -------------------------------------------------------------------------
    void discretise()
    {
        min_power_ = *min_element(power_levels_.begin(), power_levels_.end());
        max_power_ = *max_element(power_levels_.begin(), power_levels_.end());
        M_ = num_bins_;
        observations_.resize(T_);
        double w = (max_power_ - min_power_) / M_;
        for (int t = 0; t < T_; ++t)
            observations_[t] = min(M_ - 1,
                                   (int)((power_levels_[t] - min_power_) / w));
    }

    void init_parameters()
    {
        const double eps = 0.01;

        // Transition matrix – seeded from empirical counts
        A_.assign(N_, vector<double>(N_, eps));
        vector<double> row_sum(N_, N_ * eps);
        for (int t = 0; t + 1 < T_; ++t)
        {
            int i = state_sequence_[t], j = state_sequence_[t + 1];
            A_[i][j] += 1.0;
            row_sum[i] += 1.0;
        }
        for (int i = 0; i < N_; ++i)
            for (int j = 0; j < N_; ++j)
                A_[i][j] /= row_sum[i];

        // Emission matrix – seeded from empirical histogram
        B_.assign(N_, vector<double>(M_, eps));
        vector<double> sc(N_, M_ * eps);
        for (int t = 0; t < T_; ++t)
        {
            B_[state_sequence_[t]][observations_[t]] += 1.0;
            sc[state_sequence_[t]] += 1.0;
        }
        for (int i = 0; i < N_; ++i)
            for (int j = 0; j < M_; ++j)
                B_[i][j] /= sc[i];

        // Initial distribution
        pi_.assign(N_, eps);
        pi_[state_sequence_[0]] += 1.0;
        double s = accumulate(pi_.begin(), pi_.end(), 0.0);
        for (double &p : pi_) p /= s;
    }

    double forward()
    {
        alpha_.assign(T_, vector<double>(N_, 0.0));
        scale_.assign(T_, 0.0);

        for (int i = 0; i < N_; ++i)
        {
            alpha_[0][i] = pi_[i] * B_[i][observations_[0]];
            scale_[0]   += alpha_[0][i];
        }
        if (scale_[0] < 1e-300)
        { fill(alpha_[0].begin(), alpha_[0].end(), 1.0 / N_); scale_[0] = 1.0; }
        else
            for (int i = 0; i < N_; ++i) alpha_[0][i] /= scale_[0];

        for (int t = 1; t < T_; ++t)
        {
            for (int j = 0; j < N_; ++j)
            {
                double s = 0.0;
                for (int i = 0; i < N_; ++i) s += alpha_[t-1][i] * A_[i][j];
                alpha_[t][j] = s * B_[j][observations_[t]];
                scale_[t]   += alpha_[t][j];
            }
            if (scale_[t] < 1e-300)
            { fill(alpha_[t].begin(), alpha_[t].end(), 1.0 / N_); scale_[t] = 1.0; }
            else
                for (int j = 0; j < N_; ++j) alpha_[t][j] /= scale_[t];
        }

        double ll = 0.0;
        for (double c : scale_) if (c > 0) ll += log(c);
        return ll;
    }

    void backward()
    {
        beta_.assign(T_, vector<double>(N_, 0.0));
        for (int i = 0; i < N_; ++i)
            beta_[T_-1][i] = (scale_[T_-1] > 0) ? 1.0 / scale_[T_-1] : 1.0 / N_;

        for (int t = T_ - 2; t >= 0; --t)
            for (int i = 0; i < N_; ++i)
            {
                double s = 0.0;
                for (int j = 0; j < N_; ++j)
                    s += A_[i][j] * B_[j][observations_[t+1]] * beta_[t+1][j];
                beta_[t][i] = (scale_[t] > 0) ? s / scale_[t] : 0.0;
            }
    }

    void compute_gamma_xi()
    {
        gamma_t_.assign(T_, vector<double>(N_, 0.0));
        xi_t_.assign(T_-1, vector<vector<double>>(N_, vector<double>(N_, 0.0)));

        for (int t = 0; t < T_; ++t)
        {
            double s = 0.0;
            for (int i = 0; i < N_; ++i)
            { gamma_t_[t][i] = alpha_[t][i] * beta_[t][i]; s += gamma_t_[t][i]; }
            if (s > 1e-300) for (int i = 0; i < N_; ++i) gamma_t_[t][i] /= s;
            else            fill(gamma_t_[t].begin(), gamma_t_[t].end(), 1.0 / N_);
        }

        for (int t = 0; t < T_ - 1; ++t)
        {
            double s = 0.0;
            for (int i = 0; i < N_; ++i)
                for (int j = 0; j < N_; ++j)
                {
                    xi_t_[t][i][j] = alpha_[t][i] * A_[i][j]
                                   * B_[j][observations_[t+1]] * beta_[t+1][j];
                    s += xi_t_[t][i][j];
                }
            if (s > 1e-300)
                for (int i = 0; i < N_; ++i)
                    for (int j = 0; j < N_; ++j) xi_t_[t][i][j] /= s;
            else
                for (int i = 0; i < N_; ++i)
                    for (int j = 0; j < N_; ++j) xi_t_[t][i][j] = 1.0 / (N_ * N_);
        }
    }

    // -------------------------------------------------------------------------
    // M-step with MAP regularisation for sparse states.
    //
    // For each sparse state i (sample count c_i < MIN_SAMPLES_FOR_HMM) we add
    // a Dirichlet pseudo-count of SPARSE_PRIOR_WEIGHT to the empirical bin
    // whose centre is closest to the state's empirical mean. This anchors the
    // emission distribution without hard-locking it, so EM can still update it
    // if enough soft-count accumulates.
    // -------------------------------------------------------------------------
    void m_step()
    {
        const double eps = 1e-10;

        // --- pi ---
        for (int i = 0; i < N_; ++i) pi_[i] = gamma_t_[0][i] + eps;
        double s = accumulate(pi_.begin(), pi_.end(), 0.0);
        for (double &p : pi_) p /= s;

        // --- A ---
        for (int i = 0; i < N_; ++i)
        {
            double denom = eps;
            for (int t = 0; t < T_ - 1; ++t) denom += gamma_t_[t][i];
            for (int j = 0; j < N_; ++j)
            {
                double num = eps;
                for (int t = 0; t < T_ - 1; ++t) num += xi_t_[t][i][j];
                A_[i][j] = num / denom;
            }
        }

        // --- B (with MAP prior for sparse states) ---
        double w = (max_power_ - min_power_) / M_;  // bin width

        for (int i = 0; i < N_; ++i)
        {
            double denom = eps;
            for (int t = 0; t < T_; ++t) denom += gamma_t_[t][i];

            // Build raw numerators from gamma accumulation
            vector<double> num_vec(M_, eps);
            for (int t = 0; t < T_; ++t)
                if (observations_[t] < M_)
                    num_vec[observations_[t]] += gamma_t_[t][i];

            // MAP prior: add pseudo-counts anchored at the empirical mean
            const string &lbl = state_names_[i];
            if (is_sparse(lbl))
            {
                double emp = empirical_mean(lbl);
                // Find the bin containing the empirical mean
                int prior_bin = static_cast<int>((emp - min_power_) / w);
                prior_bin     = max(0, min(M_ - 1, prior_bin));

                num_vec[prior_bin] += SPARSE_PRIOR_WEIGHT;
                denom             += SPARSE_PRIOR_WEIGHT;
            }

            double total = denom;
            for (int j = 0; j < M_; ++j) B_[i][j] = num_vec[j] / total;
        }
    }

    // -------------------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------------------

    // Expected power from the current emission distribution for state i
    double emission_power(int i) const
    {
        double w = (max_power_ - min_power_) / M_, pwr = 0.0;
        for (int j = 0; j < M_; ++j)
            pwr += B_[i][j] * (min_power_ + (j + 0.5) * w);
        return pwr;
    }

    // Empirical mean from the injected table (no global access)
    double empirical_mean(const string &lbl) const
    {
        auto it = emp_means_.find(lbl);
        return (it != emp_means_.end()) ? it->second : global_mean_;
    }

    bool is_sparse(const string &lbl) const
    {
        auto it = sample_cnt_.find(lbl);
        return (it == sample_cnt_.end() || it->second < MIN_SAMPLES_FOR_HMM);
    }

    // Blend weight: more samples → more trust in HMM emission.
    // Dense states receive the full 0.70 weight; sparse states get less.
    double hmm_blend_weight(const string &lbl) const
    {
        auto it = sample_cnt_.find(lbl);
        if (it == sample_cnt_.end()) return 0.0;
        double cnt = static_cast<double>(it->second);
        // Saturates at 0.70 for cnt >= MIN_SAMPLES_FOR_HMM
        return min(0.70, 0.70 * cnt / MIN_SAMPLES_FOR_HMM);
    }

public:
    // =========================================================================
    // Public API
    // =========================================================================

    /**
     * @brief Initialise the model from labelled observations.
     *
     * @param state_seq   Sequence of state labels (length T).
     * @param pwr_seq     Sequence of measured power values (length T).
     * @param di          Dataset metadata supplying empirical per-state averages
     *                    and the global power mean (replaces global dataset_info).
     */
    bool initialize_from_data(const vector<string>      &state_seq,
                               const vector<double>      &pwr_seq,
                               const Dataset_information &di)
    {
        if (state_seq.empty() || pwr_seq.empty()
            || state_seq.size() != pwr_seq.size())
        {
            cerr << "[BaumWelch] Error: mismatched or empty input.\n";
            return false;
        }

        // Store injected dataset information (no globals)
        emp_means_   = di.state_avg_power;
        global_mean_ = di.power_mean;

        power_levels_ = pwr_seq;
        T_            = static_cast<int>(pwr_seq.size());

        set<string> uq(state_seq.begin(), state_seq.end());
        state_names_.assign(uq.begin(), uq.end());
        N_ = static_cast<int>(state_names_.size());

        map<string,int> idx;
        for (int i = 0; i < N_; ++i) idx[state_names_[i]] = i;

        state_sequence_.resize(T_);
        for (int t = 0; t < T_; ++t) state_sequence_[t] = idx.at(state_seq[t]);
        for (const auto &s : state_seq) sample_cnt_[s]++;

        cout << "[BaumWelch] " << N_ << " states, " << T_ << " observations, "
             << num_bins_ << " bins.  Sparse threshold: "
             << MIN_SAMPLES_FOR_HMM << ".\n";

        for (const auto &[s, c] : sample_cnt_)
            if (c < MIN_SAMPLES_FOR_HMM)
                cout << "[BaumWelch]   SPARSE (MAP prior): '" << s << "' ("
                     << c << " samples).\n";

        discretise();
        init_parameters();
        return true;
    }

    /**
     * @brief Run Baum-Welch EM with train/val split and early stopping.
     *
     * Patience is set to 2 (down from 5) to stop as soon as val_LL plateaus,
     * preventing the overfitting observed after iter 1 in the reference run.
     */
    bool train(int max_iter = 100, double tol = 1e-6)
    {
        int split = static_cast<int>(T_ * 0.8);
        vector<int> obs_train(observations_.begin(), observations_.begin() + split);
        vector<int> obs_val  (observations_.begin() + split, observations_.end());

        double best_val     = -1e30;
        int    patience_cnt = 0;
        const  int patience = 2;   // was 5 – stop earlier to avoid overfitting

        vector<vector<double>> best_A  = A_;
        vector<vector<double>> best_B  = B_;
        vector<double>         best_pi = pi_;

        for (int it = 0; it < max_iter; ++it)
        {
            // E-step and M-step on training slice
            observations_ = obs_train;
            T_            = static_cast<int>(obs_train.size());
            double train_ll = forward();
            backward();
            compute_gamma_xi();
            m_step();

            // Evaluate on held-out slice
            observations_ = obs_val;
            T_            = static_cast<int>(obs_val.size());
            double val_ll = forward();

            cout << "[BaumWelch] iter=" << setw(3) << (it + 1)
                 << "  train_LL=" << fixed << setprecision(2) << train_ll
                 << "  val_LL="   << val_ll << "\n";

            if (val_ll > best_val + tol)
            {
                best_val = val_ll;
                best_A   = A_;
                best_B   = B_;
                best_pi  = pi_;
                patience_cnt = 0;
            }
            else if (++patience_cnt >= patience)
            {
                cout << "[BaumWelch] Early stop at iter " << (it + 1) << ".\n";
                break;
            }

            // Restore training slice for next iteration
            observations_ = obs_train;
            T_            = static_cast<int>(obs_train.size());
        }

        A_  = best_A;
        B_  = best_B;
        pi_ = best_pi;

        // Restore full observation sequence
        observations_.clear();
        observations_.insert(observations_.end(), obs_train.begin(), obs_train.end());
        observations_.insert(observations_.end(), obs_val.begin(),   obs_val.end());
        T_ = static_cast<int>(observations_.size());

        cout << "[BaumWelch] Training complete.  Best val_LL=" << best_val << "\n";
        return true;
    }

    // -------------------------------------------------------------------------
    // Predict expected power k steps ahead from current_state_idx
    // -------------------------------------------------------------------------
    double predict_power_ahead(int current_state_idx, int k) const
    {
        if (current_state_idx < 0 || current_state_idx >= N_)
            return global_mean_;

        vector<double> prob(N_, 0.0);
        prob[current_state_idx] = 1.0;

        for (int step = 0; step < k; ++step)
        {
            vector<double> next(N_, 0.0);
            for (int i = 0; i < N_; ++i)
                for (int j = 0; j < N_; ++j)
                    next[j] += prob[i] * A_[i][j];
            prob = next;
        }

        double pwr = 0.0;
        for (int i = 0; i < N_; ++i)
        {
            const string &lbl = state_names_[i];
            double emp   = empirical_mean(lbl);
            double w_hmm = hmm_blend_weight(lbl);          // 0 .. 0.70
            double ep    = w_hmm * emission_power(i) + (1.0 - w_hmm) * emp;
            pwr += prob[i] * ep;
        }
        return pwr;
    }

    // -------------------------------------------------------------------------
    // Current-step power estimate for a list of state labels
    // -------------------------------------------------------------------------
    vector<double> estimate_power(const vector<string> &query) const
    {
        map<string,int> idx;
        for (int i = 0; i < N_; ++i) idx[state_names_[i]] = i;

        vector<double> result;
        result.reserve(query.size());

        for (const string &lbl : query)
        {
            double emp   = empirical_mean(lbl);
            if (!idx.count(lbl))
            { result.push_back(emp); continue; }

            int    si    = idx.at(lbl);
            double w_hmm = hmm_blend_weight(lbl);
            result.push_back(w_hmm * emission_power(si) + (1.0 - w_hmm) * emp);
        }
        return result;
    }

    // -------------------------------------------------------------------------
    // Accuracy metrics vs explicit ground-truth vectors (no globals)
    // -------------------------------------------------------------------------
    struct Accuracy { double mae, rmse, mape; };

    Accuracy compute_accuracy(const vector<string> &gt_states,
                               const vector<double> &gt_powers) const
    {
        long n = static_cast<long>(min(gt_states.size(), gt_powers.size()));
        if (n == 0) return {0, 0, 0};

        double sum_ae = 0, sum_se = 0, sum_ape = 0;
        for (long t = 0; t < n; ++t)
        {
            double est  = estimate_power({gt_states[t]})[0];
            double err  = est - gt_powers[t];
            sum_ae  += abs(err);
            sum_se  += err * err;
            if (gt_powers[t] > 1e-9) sum_ape += abs(err / gt_powers[t]);
        }
        return { sum_ae / n, sqrt(sum_se / n), 100.0 * sum_ape / n };
    }

    // -------------------------------------------------------------------------
    // Print trained model summary
    // -------------------------------------------------------------------------
    void print_parameters(const vector<string> &gt_states,
                           const vector<double> &gt_powers) const
    {
        const int w = 38;
        cout << "\n[BaumWelch] === Trained HMM ===\n\n";

        cout << "  Initial state distribution:\n";
        for (int i = 0; i < N_; ++i)
            cout << "    [" << i << "] " << left << setw(w) << state_names_[i]
                 << "  pi=" << fixed << setprecision(4) << pi_[i] << "\n";

        cout << "\n  Transition matrix (row=from, col=to):\n";
        cout << "        " << setw(w) << "";
        for (int j = 0; j < N_; ++j) cout << setw(8) << j;
        cout << "\n";
        for (int i = 0; i < N_; ++i)
        {
            cout << "    [" << i << "] " << left << setw(w) << state_names_[i];
            for (int j = 0; j < N_; ++j)
                cout << fixed << setprecision(4) << setw(8) << A_[i][j];
            cout << "\n";
        }

        cout << "\n  Power estimates per state:\n";
        cout << "  " << setw(w + 4) << "State"
             << setw(10) << "HMM E[P]"
             << setw(10) << "Emp avg"
             << setw(10) << "Used"
             << "  n\n";
        for (int i = 0; i < N_; ++i)
        {
            const string &lbl   = state_names_[i];
            double        emp   = empirical_mean(lbl);
            double        hmm   = emission_power(i);
            double        w_hmm = hmm_blend_weight(lbl);
            double        used  = w_hmm * hmm + (1.0 - w_hmm) * emp;
            int           cnt   = sample_cnt_.count(lbl) ? sample_cnt_.at(lbl) : 0;
            cout << "  [" << i << "] " << left << setw(w) << lbl
                 << fixed << setprecision(4)
                 << setw(10) << hmm
                 << setw(10) << emp
                 << setw(10) << used
                 << "  n=" << cnt
                 << (is_sparse(lbl) ? "  [sparse->MAP]" : "")
                 << "\n";
        }

        auto acc = compute_accuracy(gt_states, gt_powers);
        cout << "\n  Accuracy vs ground truth:\n"
             << "    MAE  = " << fixed << setprecision(5) << acc.mae  << " W\n"
             << "    RMSE = " << setprecision(5)          << acc.rmse << " W\n"
             << "    MAPE = " << setprecision(3)          << acc.mape << " %\n\n";
    }

    void print_predictions(int state_idx) const
    {
        if (state_idx < 0 || state_idx >= N_) return;
        cout << "  [Predict ahead] from state '" << state_names_[state_idx] << "':\n";
        for (int k : {1, 5, 10, 30, 60})
            cout << "    t+" << setw(3) << k << "  -> "
                 << fixed << setprecision(4)
                 << predict_power_ahead(state_idx, k) << " W\n";
    }
};

#endif // HMM_BAUM_WELCH_CLASS_H_