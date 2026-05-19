#ifndef HMM_MODEsL_H
#define HMM_MODEL_H

/******************************************************************************
 * @file    hmm_model.h
 * @brief   Hidden Markov Model as an IMLModel implementation.
 *
 * Wraps a Baum-Welch-trained HMM with MAP regularization for sparse states
 * (the original algorithm from hmm_baum_welch_class.h, unchanged).
 *
 * The HMM is conceptually different from a plain regression model:
 *   - Training data is a sequence of (state_label, power_value) pairs.
 *   - At inference, the input is a state index (cast to double) and the
 *     output is the expected power for that state.
 *
 * Mapping to the generic IMLModel API:
 *
 *   Dataset fields used by HMMModel::train():
 *     - data.targets_cat[i] : state label at sample i  (REQUIRED)
 *     - data.targets_num[i] : measured power at sample i (REQUIRED)
 *     - data.features       : ignored (HMM does not use external features)
 *
 *   IMLModel::predict(input):
 *     - input.size()     == 1   (instantaneous, not sequential)
 *     - input[0].size()  == 1   (single feature: the state index)
 *     - input[0][0]      == state index, cast from int to double
 *     - returns          : { expected_power }
 *
 * Hyperparameters (read from ModelParams):
 *   - "num_bins"     (int,    default 50)    discretization bins for power
 *   - "max_iter"     (int,    default 100)   Baum-Welch iterations
 *   - "tol"          (double, default 1e-6)  early-stop tolerance on val_LL
 *   - "patience"     (int,    default 2)     iterations without val_LL gain
 *   - "train_ratio"  (double, default 0.8)   train/val split
 *   - "sparse_min_n" (int,    default 30)    threshold for sparse-state MAP
 *****************************************************************************/

#include "core/i_ml_model.h"
#include "models/native/hmm/baum_welch_engine.h"

#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

class HMMModel : public IMLModel
{
public:
    HMMModel() = default;

    // -------------------------------------------------------------------------
    // IMLModel interface
    // -------------------------------------------------------------------------

    bool train(const Dataset& data, const ModelParams& params) override
    {
        // --- validate dataset ------------------------------------------------
        if (data.targets_cat.empty() || data.targets_num.empty())
        {
            std::cerr << "[HMM] Dataset must provide targets_cat and targets_num.\n";
            return false;
        }
        if (data.targets_cat.size() != data.targets_num.size())
        {
            std::cerr << "[HMM] targets_cat and targets_num size mismatch.\n";
            return false;
        }

        // --- read hyperparameters --------------------------------------------
        BaumWelchConfig cfg;
        cfg.num_bins      = params.get_int   ("num_bins",     50);
        cfg.max_iter      = params.get_int   ("max_iter",     100);
        cfg.tol           = params.get_double("tol",          1e-6);
        cfg.patience      = params.get_int   ("patience",     2);
        cfg.train_ratio   = params.get_double("train_ratio",  0.8);
        cfg.sparse_min_n  = params.get_int   ("sparse_min_n", 30);

        // --- compute empirical statistics needed by MAP prior ----------------
        // (replaces the global Dataset_information::state_avg_power)
        std::set<std::string> uq(data.targets_cat.begin(), data.targets_cat.end());
        state_names_.assign(uq.begin(), uq.end());
        for (size_t i = 0; i < state_names_.size(); ++i)
            state_to_idx_[state_names_[i]] = static_cast<int>(i);

        std::map<std::string,double> sum_p;
        std::map<std::string,int>    cnt;
        for (const auto& s : state_names_) { sum_p[s] = 0.0; cnt[s] = 0; }

        double global_sum = 0.0;
        for (size_t i = 0; i < data.targets_cat.size(); ++i)
        {
            sum_p[data.targets_cat[i]] += data.targets_num[i];
            cnt  [data.targets_cat[i]] += 1;
            global_sum += data.targets_num[i];
        }

        std::map<std::string,double> emp_means;
        for (const auto& s : state_names_)
            emp_means[s] = (cnt[s] > 0) ? sum_p[s] / cnt[s] : 0.0;
        double global_mean = global_sum / data.targets_cat.size();

        // --- delegate the actual EM training to the engine -------------------
        if (!engine_.fit(data.targets_cat, data.targets_num,
                         emp_means, global_mean, cfg))
        {
            std::cerr << "[HMM] Baum-Welch training failed.\n";
            return false;
        }

        trained_ = true;
        std::cout << "[HMM] Trained on " << data.targets_cat.size()
                  << " samples, " << state_names_.size() << " states.\n";
        return true;
    }

    bool is_ready() const override { return trained_; }

    std::vector<double> predict(
        const std::vector<std::vector<double>>& input) override
    {
        if (!trained_)
        {
            std::cerr << "[HMM] predict() called before train().\n";
            return {};
        }
        if (input.size() != 1 || input[0].size() != 1)
        {
            std::cerr << "[HMM] predict() expects shape [1][1] (state index).\n";
            return {};
        }

        int idx = static_cast<int>(input[0][0]);
        if (idx < 0 || idx >= static_cast<int>(state_names_.size()))
        {
            std::cerr << "[HMM] state index " << idx << " out of range.\n";
            return {};
        }

        return { engine_.expected_power_for_state(state_names_[idx]) };
    }

    bool supports_training()    const override { return true;  }
    bool requires_window()      const override { return false; }
    int  required_window_size() const override { return 1;     }
    int  num_features_in()      const override { return 1;     } // state index
    int  num_outputs()          const override { return 1;     } // power

    std::string name() const override { return "HMM"; }

    // -------------------------------------------------------------------------
    // HMM-specific accessors (NOT part of IMLModel)
    // Useful for diagnostics, paper plots, and the EnergyIntegrator
    // -------------------------------------------------------------------------

    int num_states() const { return static_cast<int>(state_names_.size()); }

    const std::vector<std::string>& state_names() const { return state_names_; }

    int state_index(const std::string& label) const
    {
        auto it = state_to_idx_.find(label);
        return (it != state_to_idx_.end()) ? it->second : -1;
    }

    /**
     * @brief k-step-ahead expected power from a given starting state.
     * Used in the paper for the "predictions" table.
     */
    double predict_k_steps_ahead(int state_idx, int k) const
    {
        return engine_.predict_k_steps_ahead(state_idx, k);
    }

    /// Print trained parameters to stdout (used by the example main).
    void print_parameters() const { engine_.print_parameters(state_names_); }

private:
    BaumWelchEngine               engine_;
    std::vector<std::string>      state_names_;
    std::map<std::string,int>     state_to_idx_;
    bool                          trained_ = false;
};

#endif // HMM_MODEL_H