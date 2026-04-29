/**
 * @file    main.cpp
 * @author  andrei.albu@polito.it
 * @brief   SystemC-AMS HMM Power Estimation – generic dataset version
 *
 * ══════════════════════════════════════════════════════════════════════════
 *  USAGE
 *    ./hmm_ams --csv <file.csv>  [options]
 *
 *  Options
 *    --csv   <path>     Training / replay CSV          (required)
 *    --dur   <seconds>  Simulation duration            (default: 1× dataset)
 *    --ts    <seconds>  TDF sample period              (default: auto from CSV)
 *    --help             Print this help
 *
 *  Examples
 *    ./hmm_ams --csv data.csv
 *    ./hmm_ams --csv data.csv --dur 7200
 *
 * ══════════════════════════════════════════════════════════════════════════
 *  TDF architecture
 *
 *   ┌────────────────────┐  sca_tdf::sca_signal<int>
 *   │  DatasetReplayGen  │ ──────────────────────────►┌──────────────────────┐
 *   │  (TDF source)      │                            │  PowerEstimator_TDF  │
 *   └────────────────────┘                            │  (TDF)               │
 *                                                     │  Baum-Welch HMM +    │
 *                                                     │  empirical fallback  │
 *                                                     └──────────┬───────────┘
 *                                               sca_tdf::sca_signal<double>
 *                                                                │
 *                                                                ▼
 *                                                  ┌────────────────────────┐
 *                                                  │  EnergyIntegrator_TDF  │
 *                                                  │  (TDF sink) E = ∫P dt  │
 *                                                  └────────────────────────┘
 *
 * ══════════════════════════════════════════════════════════════════════════
 *  Compile (example):
 *    g++ -std=c++17 main.cpp               \
 *        -I$SYSTEMC_AMS_HOME/include       \
 *        -I$SYSTEMC_HOME/include           \
 *        -L$SYSTEMC_AMS_HOME/lib-linux64   \
 *        -L$SYSTEMC_HOME/lib-linux64       \
 *        -lsystemc-ams -lsystemc -lpthread \
 *        -o hmm_ams
 */

#include "systemc.h"
#include "systemc-ams.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "utils/Hidden_Markov_Model/HMM_utils.h"
#include "utils/Hidden_Markov_Model/HMM_csv_reader_class.h"
#include "models/Hidden_Markov_Model/hmm_transition_matrix_class.h"
#include "models/Hidden_Markov_Model/hmm_baum_welch_class.h"

using namespace std;
using namespace sc_core;
namespace fs = std::filesystem;

// ══════════════════════════════════════════════════════════════════════════════
//  SimulationConfig – plain value object that replaces scattered globals.
//  All TDF modules receive a const-ref so there is a single source of truth.
// ══════════════════════════════════════════════════════════════════════════════
struct SimulationConfig
{
    string csv_file;
    double sim_duration  = 0.0;   // 0 → auto (1× dataset length)
    double timestep_sec  = 0.0;   // 0 → auto-detect from CSV
    string reports_dir;
};

// ══════════════════════════════════════════════════════════════════════════════
//  SimulationData – populated once by the CSV reader before sc_start().
//  Const after construction; shared read-only across all TDF modules.
// ══════════════════════════════════════════════════════════════════════════════
struct SimulationData
{
    Dataset_information  info;
    vector<string>       states;
    vector<double>       powers;
    vector<double>       measurements;
};

// ══════════════════════════════════════════════════════════════════════════════
//  Helper utilities
// ══════════════════════════════════════════════════════════════════════════════
namespace util {

static void print_banner(const string &title, int width = 52)
{
    string rule(width, '=');
    cout << "\n+" << rule << "+\n"
         << "|  " << left << setw(width - 2) << title << "|\n"
         << "+" << rule << "+\n";
}

static void print_usage(const char *prog)
{
    cout << "Usage: " << prog << " --csv <file.csv> [options]\n\n"
         << "  --csv   <path>     Training/replay CSV        (required)\n"
         << "  --dur   <seconds>  Simulation duration        (default: 1× dataset)\n"
         << "  --ts    <seconds>  TDF sample period          (default: auto)\n"
         << "  --help             Show this help\n\n"
         << "Examples:\n"
         << "  " << prog << " --csv data.csv\n"
         << "  " << prog << " --csv data.csv --dur 7200\n";
}

} // namespace util

// ══════════════════════════════════════════════════════════════════════════════
//  CLI parser  →  returns false if the caller should exit
// ══════════════════════════════════════════════════════════════════════════════
static bool parse_cli(int argc, char *argv[], SimulationConfig &cfg)
{
    for (int i = 1; i < argc; ++i)
    {
        string a = argv[i];
        if      (a == "--help" || a == "-h") { util::print_usage(argv[0]); return false; }
        else if (a == "--csv" && i + 1 < argc) cfg.csv_file       = argv[++i];
        else if (a == "--dur" && i + 1 < argc) cfg.sim_duration   = atof(argv[++i]);
        else if (a == "--ts"  && i + 1 < argc) cfg.timestep_sec   = atof(argv[++i]);
        else { cerr << "Unknown option: " << a << "\n"; return false; }
    }

    if (cfg.csv_file.empty())
    {
        cerr << "ERROR: --csv is required.\n";
        util::print_usage(argv[0]);
        return false;
    }
    return true;
}

// ══════════════════════════════════════════════════════════════════════════════
// TDF MODULE 1 – DatasetReplayGen
//
//   Streams the state-index sequence read from the CSV back to the estimator
//   in a continuous loop.  Timing is determined by the CSV sample period unless
//   overridden by the user via --ts.
// ══════════════════════════════════════════════════════════════════════════════
SCA_TDF_MODULE(DatasetReplayGen)
{
    sca_tdf::sca_out<int> status_out;

    // Injected at construction time – no global access
    const SimulationConfig &cfg_;
    const SimulationData   &data_;

    int    cursor_     = 0;
    int    seq_length_ = 0;
    double Ts_         = 1.0;

    DatasetReplayGen(sc_module_name name,
                     const SimulationConfig &cfg,
                     const SimulationData   &data)
        : sca_module(name), cfg_(cfg), data_(data) {}

    void set_attributes() override
    {
        Ts_ = (cfg_.timestep_sec > 0.0) ? cfg_.timestep_sec
                                         : data_.info.timestep_seconds;
        set_timestep(sca_core::sca_time(Ts_, SC_SEC));
    }

    void initialize() override
    {
        cursor_     = 0;
        seq_length_ = static_cast<int>(data_.states.size());

        if (seq_length_ == 0)
        {
            cerr << "[ReplayGen] No data loaded. Stopping.\n";
            sc_stop();
            return;
        }
        cout << "[ReplayGen] Replaying " << seq_length_
             << " samples (Ts=" << Ts_ << " s, looping).\n";
    }

    void processing() override
    {
        int idx = 0;
        auto it = data_.info.state_to_index.find(data_.states[cursor_]);
        if (it != data_.info.state_to_index.end()) idx = it->second;

        status_out.write(idx);
        cursor_ = (cursor_ + 1) % seq_length_;
    }
};

// ══════════════════════════════════════════════════════════════════════════════
// TDF MODULE 2 – PowerEstimator_TDF
//
//   initialize():
//     1. Builds the empirical transition matrix (Laplace-smoothed).
//     2. Trains a Baum-Welch HMM on the full dataset (70/30 train/val split,
//        early stopping with patience = 2).
//     3. Prints the trained model and k-step-ahead predictions.
//
//   processing():
//     For each incoming state index, produces a power estimate that blends
//     the HMM emission expectation (weighted by sample density) with the
//     empirical per-state mean.  Falls back to the empirical mean alone if
//     Baum-Welch training failed.
// ══════════════════════════════════════════════════════════════════════════════
SCA_TDF_MODULE(PowerEstimator_TDF)
{
    sca_tdf::sca_in<int>     status_in;
    sca_tdf::sca_out<double> power_out;

    // Injected at construction time
    const SimulationConfig &cfg_;
    const SimulationData   &data_;

    // Accessible from sc_main for post-simulation accuracy reporting
    HMM_baum_welch_class hmm_;
    bool                 hmm_ok_ = false;
    double               Ts_     = 1.0;

    PowerEstimator_TDF(sc_module_name name,
                       const SimulationConfig &cfg,
                       const SimulationData   &data)
        : sca_module(name), cfg_(cfg), data_(data) {}

    void set_attributes() override
    {
        Ts_ = (cfg_.timestep_sec > 0.0) ? cfg_.timestep_sec
                                         : data_.info.timestep_seconds;
        set_timestep(sca_core::sca_time(Ts_, SC_SEC));
    }

    void initialize() override
    {
        util::print_banner("PowerEstimator_TDF  –  Initialisation");

        // 1. Empirical transition matrix (used as a prior seed for Baum-Welch)
        {
            HMM_transition_matrix_class tm;
            vector<vector<double>> Aij;
            int n_states = 0;
            if (!tm.calculate_transition_matrix(data_.info, data_.states, Aij, n_states))
                cerr << "[Estimator] WARNING: Transition matrix computation failed.\n";
        }

        // 2. Baum-Welch training
        cout << "\n[Estimator] Training Baum-Welch HMM...\n";
        if (hmm_.initialize_from_data(data_.states, data_.powers) &&
            hmm_.train(/*max_iter=*/100, /*tol=*/1e-6))
        {
            hmm_.print_parameters(data_.states, data_.powers);
            hmm_ok_ = true;
            cout << "[Estimator] HMM training complete.\n";

            // 3. k-step-ahead predictions for each state
            cout << "\n[Estimator] k-step-ahead power predictions:\n";
            for (const auto &s : data_.info.unique_states)
            {
                auto it = data_.info.state_to_index.find(s);
                if (it != data_.info.state_to_index.end())
                    hmm_.print_predictions(it->second);
            }
        }
        else
        {
            cerr << "[Estimator] WARNING: HMM training failed. "
                    "Falling back to per-state empirical averages.\n";
        }

        // 4. Dataset summary
        cout << "\n[Estimator] Dataset summary:\n"
             << "  States (" << data_.info.num_states << "):\n";
        for (const auto &s : data_.info.unique_states)
            cout << "    '" << s << "'"
                 << "  avg=" << fixed << setprecision(3)
                 << data_.info.state_avg_power.at(s) << " W\n";

        cout << "  Power range: ["
             << data_.info.power_min << ", "
             << data_.info.power_max << "] W"
             << "  mean=" << data_.info.power_mean << " W\n"
             << "  Timestep: " << Ts_ << " s\n"
             << string(54, '=') << "\n\n";
    }

    void processing() override
    {
        int    idx = status_in.read();
        double pwr = compute_power(idx);
        power_out.write(pwr);

        // Throttled console logging (every 1 000 samples)
        static long call_count = 0;
        if (call_count++ % 1000 == 0)
        {
            const string lbl =
                (idx >= 0 && idx < static_cast<int>(data_.info.unique_states.size()))
                ? data_.info.unique_states[idx] : "?";

            cout << "[Estimator] t=" << fixed << setprecision(1)
                 << get_time().to_seconds() << " s"
                 << "  state=" << idx << " (" << lbl << ")"
                 << "  power=" << setprecision(4) << pwr << " W"
                 << "  [" << (hmm_ok_ ? "HMM" : "avg") << "]\n";
        }
    }

private:
    double compute_power(int state_idx) const
    {
        const Dataset_information &di = data_.info;

        if (state_idx < 0 || state_idx >= static_cast<int>(di.unique_states.size()))
            return di.power_mean;

        const string &lbl = di.unique_states[state_idx];

        if (hmm_ok_)
        {
            auto est = hmm_.estimate_power({lbl});
            if (!est.empty()) return est[0];
        }

        // Fallback: empirical per-state average
        auto it = di.state_avg_power.find(lbl);
        return (it != di.state_avg_power.end()) ? it->second : di.power_mean;
    }
};

// ══════════════════════════════════════════════════════════════════════════════
// TDF MODULE 3 – EnergyIntegrator_TDF
//
//   Rectangle-rule integration:  E += P · Δt
//
//   Tracks per-state energy contributions and writes a timestamped CSV
//   report to the reports directory at end of simulation.
// ══════════════════════════════════════════════════════════════════════════════
SCA_TDF_MODULE(EnergyIntegrator_TDF)
{
    sca_tdf::sca_in<double> power_in;

    // Injected at construction time
    const SimulationConfig &cfg_;
    const SimulationData   &data_;

    double total_energy_J_  = 0.0;
    double cum_power_       = 0.0;
    double peak_power_      = 0.0;
    double min_power_seen_  = 1e300;
    long   sample_count_    = 0;
    double Ts_              = 1.0;
    long   state_cursor_    = 0;

    map<string, double> state_energy_J_;
    map<string, long>   state_samples_;

    EnergyIntegrator_TDF(sc_module_name name,
                         const SimulationConfig &cfg,
                         const SimulationData   &data)
        : sca_module(name), cfg_(cfg), data_(data) {}

    void set_attributes() override
    {
        Ts_ = (cfg_.timestep_sec > 0.0) ? cfg_.timestep_sec
                                         : data_.info.timestep_seconds;
        set_timestep(sca_core::sca_time(Ts_, SC_SEC));
    }

    void initialize() override
    {
        Ts_ = get_timestep().to_seconds();
        for (const auto &s : data_.info.unique_states)
        { state_energy_J_[s] = 0.0; state_samples_[s] = 0; }
    }

    void processing() override
    {
        double pwr = power_in.read();
        total_energy_J_ += pwr * Ts_;
        cum_power_       += pwr;
        ++sample_count_;

        if (pwr > peak_power_)     peak_power_     = pwr;
        if (pwr < min_power_seen_) min_power_seen_ = pwr;

        // Per-state accounting mirrors the replay cursor
        if (!data_.states.empty())
        {
            const string &lbl =
                data_.states[state_cursor_ % static_cast<long>(data_.states.size())];
            if (state_energy_J_.count(lbl))
            { state_energy_J_[lbl] += pwr * Ts_; ++state_samples_[lbl]; }
            ++state_cursor_;
        }
    }

    // ---- Accessors used by sc_main after simulation -------------------------
    double get_total_energy()  const { return total_energy_J_; }
    double get_average_power() const
    { return sample_count_ > 0 ? cum_power_ / sample_count_ : 0.0; }
    double get_peak_power()    const { return peak_power_; }
    long   get_sample_count()  const { return sample_count_; }

    // ---- Final reporting ----------------------------------------------------
    void print_statistics(double mae, double rmse, double mape) const
    {
        double sim_t = sample_count_ * Ts_;
        util::print_banner("Final Energy & Power Statistics");

        cout << "  Dataset       : " << cfg_.csv_file                << "\n"
             << "  Backend       : Baum-Welch HMM (blend) + empirical avg\n"
             << "  Sim duration  : " << fixed << setprecision(1)
                                     << sim_t << " s  ("
                                     << sim_t / 3600.0 << " h)\n"
             << "  Samples       : " << sample_count_                << "\n"
             << "  Timestep      : " << Ts_                          << " s\n"
             << "  Average power : " << fixed << setprecision(4)
                                     << get_average_power()          << " W\n"
             << "  Min power     : " << min_power_seen_              << " W\n"
             << "  Peak power    : " << peak_power_                  << " W\n"
             << "  Total energy  : " << total_energy_J_              << " J\n"
             << "  Total energy  : " << total_energy_J_ / 3600.0     << " Wh\n"
             << "\n  Accuracy vs ground truth:\n"
             << "    MAE  = " << fixed << setprecision(5) << mae  << " W\n"
             << "    RMSE = " << setprecision(5)          << rmse << " W\n"
             << "    MAPE = " << setprecision(3)          << mape << " %\n";

        if (!state_energy_J_.empty())
        {
            cout << "\n  Per-state energy breakdown:\n";
            for (const auto &[s, e] : state_energy_J_)
            {
                long   ns  = state_samples_.count(s) ? state_samples_.at(s) : 0;
                double pct = (total_energy_J_ > 0.0)
                             ? 100.0 * e / total_energy_J_ : 0.0;
                cout << "    " << left << setw(38) << s
                     << fixed << setprecision(3) << e << " J"
                     << "  (" << setprecision(1) << pct << "%)"
                     << "  n=" << ns << "\n";
            }
        }
        cout << string(54, '=') << "\n";

        write_report_csv(sim_t, mae, rmse, mape);
    }

private:
    void write_report_csv(double sim_t, double mae, double rmse, double mape) const
    {
        fs::path dir = cfg_.reports_dir.empty()
                       ? fs::path("reports") : fs::path(cfg_.reports_dir);

        try { fs::create_directories(dir); }
        catch (const fs::filesystem_error &e)
        { cerr << "[Integrator] Cannot create reports dir: " << e.what() << "\n"; return; }

        char ts_buf[20];
        time_t now = time(nullptr);
        strftime(ts_buf, sizeof(ts_buf), "%Y%m%d_%H%M%S", localtime(&now));

        const string stem = fs::path(cfg_.csv_file).stem().string();
        const fs::path report_path =
            dir / (string("report_") + stem + "_" + ts_buf + ".csv");

        ofstream f(report_path);
        if (!f.is_open())
        { cerr << "[Integrator] Cannot write " << report_path << "\n"; return; }

        f << "metric,value,unit\n"
          << "dataset,"          << cfg_.csv_file           << ",\n"
          << "backend,Baum-Welch HMM (blend) + empirical avg,\n"
          << "sim_duration,"     << sim_t                   << ",s\n"
          << "samples,"          << sample_count_           << ",\n"
          << "timestep,"         << Ts_                     << ",s\n"
          << "average_power,"    << get_average_power()     << ",W\n"
          << "min_power,"        << min_power_seen_         << ",W\n"
          << "peak_power,"       << peak_power_             << ",W\n"
          << "total_energy_J,"   << total_energy_J_         << ",J\n"
          << "total_energy_Wh,"  << total_energy_J_/3600.0  << ",Wh\n"
          << "mae,"              << mae                     << ",W\n"
          << "rmse,"             << rmse                    << ",W\n"
          << "mape,"             << mape                    << ",%\n";

        for (const auto &[s, e] : state_energy_J_)
        {
            long ns = state_samples_.count(s) ? state_samples_.at(s) : 0;
            f << "state_energy_"  << s << "," << e  << ",J\n"
              << "state_samples_" << s << "," << ns << ",\n";
        }

        f.close();
        cout << "[Integrator] Report → " << report_path.string() << "\n";
    }
};

// ══════════════════════════════════════════════════════════════════════════════
//  sc_main
// ══════════════════════════════════════════════════════════════════════════════
int sc_main(int argc, char *argv[])
{
    // ------------------------------------------------------------------
    // 1. Parse CLI into a value object (no globals modified)
    // ------------------------------------------------------------------
    SimulationConfig cfg;
    if (!parse_cli(argc, argv, cfg)) return 1;

    // Derive the reports directory from the binary location
    cfg.reports_dir =
        (fs::canonical(fs::path(argv[0])).parent_path().parent_path()
         / "reports").string();

    util::print_banner("SystemC-AMS Power Estimation  (HMM backend)");
    cout << "  CSV : " << cfg.csv_file << "\n\n";

    // ------------------------------------------------------------------
    // 2. Pre-parse CSV – populates SimulationData (no globals)
    // ------------------------------------------------------------------
    SimulationData data;
    {
        CSV_reader reader;
        if (!reader.parse_CSV_file(cfg.csv_file, data.info, data.states,
                                   data.powers, data.measurements))
        {
            cerr << "FATAL: cannot parse '" << cfg.csv_file << "'.\n";
            return 1;
        }
    }

    // ------------------------------------------------------------------
    // 3. Resolve timing
    // ------------------------------------------------------------------
    const double Ts = (cfg.timestep_sec > 0.0) ? cfg.timestep_sec
                                                : data.info.timestep_seconds;
    if (cfg.sim_duration <= 0.0)
        cfg.sim_duration = static_cast<double>(data.measurements.size()) * Ts;

    cout << "  Timestep : " << Ts                        << " s\n"
         << "  Sim time : " << cfg.sim_duration          << " s"
         << " ("             << cfg.sim_duration / 3600.0 << " h)\n\n";

    sc_set_time_resolution(1e-9, SC_SEC);

    // ------------------------------------------------------------------
    // 4. TDF signals
    // ------------------------------------------------------------------
    sca_tdf::sca_signal<int>    sig_status("sig_status");
    sca_tdf::sca_signal<double> sig_power ("sig_power");

    // ------------------------------------------------------------------
    // 5. Module instantiation – cfg and data are injected, not global
    // ------------------------------------------------------------------
    DatasetReplayGen     gen ("dataset_replay_gen", cfg, data);
    PowerEstimator_TDF   est ("power_estimator",    cfg, data);
    EnergyIntegrator_TDF intg("energy_integrator",  cfg, data);

    // ------------------------------------------------------------------
    // 6. Port binding
    // ------------------------------------------------------------------
    gen .status_out (sig_status);
    est .status_in  (sig_status);
    est .power_out  (sig_power);
    intg.power_in   (sig_power);

    // ------------------------------------------------------------------
    // 7. Run simulation
    // ------------------------------------------------------------------
    sc_start(cfg.sim_duration, SC_SEC);
    cout << "\nSimulation finished.\n";

    // ------------------------------------------------------------------
    // 8. Post-simulation accuracy metrics and final report
    // ------------------------------------------------------------------
    HMM_baum_welch_class::Accuracy acc = {0.0, 0.0, 0.0};
    if (est.hmm_ok_)
        acc = est.hmm_.compute_accuracy(data.states, data.powers);

    intg.print_statistics(acc.mae, acc.rmse, acc.mape);

    return 0;
}