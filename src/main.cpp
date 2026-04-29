/**
 * @file main.cpp
 * @brief SystemC-AMS HMM / ONNX Power Estimation – generic dataset version
 *
 * ══════════════════════════════════════════════════════════════════════════
 *  USAGE
 *    ./hmm_ams --csv <file.csv>  [options]
 *
 *  Options
 *    --csv   <path>     Training / replay CSV          (required)
 *    --onnx  <path>     ONNX model file (.onnx)        (optional)
 *                         If provided, ONNX inference is used instead of
 *                         Baum-Welch HMM.  If loading fails the system
 *                         falls back to the HMM automatically.
 *    --dur   <seconds>  Simulation duration            (default: 10× dataset)
 *    --ts    <seconds>  TDF sample period              (default: auto from CSV)
 *    --blend <0..1>     ONNX/HMM blend weight for ONNX (default: 1.0 = ONNX only)
 *                         0.0 = pure HMM, 1.0 = pure ONNX, 0.5 = 50-50
 *    --help             Print this help
 *
 *  Examples
 *    ./hmm_ams --csv data.csv
 *    ./hmm_ams --csv data.csv --onnx power_model.onnx
 *    ./hmm_ams --csv data.csv --onnx power_model.onnx --blend 0.7 --dur 7200
 *
 * ══════════════════════════════════════════════════════════════════════════
 *  TDF architecture
 *
 *   ┌────────────────────┐  sca_tdf::sca_signal<int>
 *   │  DatasetReplayGen  │ ──────────────────────────►┌──────────────────────────────┐
 *   │  (TDF)             │                            │  PowerEstimator_TDF          │
 *   └────────────────────┘                            │  (TDF)                       │
 *                                                     │  Backend selected at startup:│
 *                                                     │   • HMM  (Baum-Welch)        │
 *                                                     │   • ONNX Runtime             │
 *                                                     │   • Blend of both            │
 *                                                     └──────────────┬───────────────┘
 *                                               sca_tdf::sca_signal<double>
 *                                                                    │
 *                                                                    ▼
 *                                                      ┌────────────────────────────┐
 *                                                      │  EnergyIntegrator_TDF      │
 *                                                      │  (TDF)  E = ∫P dt          │
 *                                                      └────────────────────────────┘
 *
 * ══════════════════════════════════════════════════════════════════════════
 *  Compile – HMM only (no ONNX Runtime):
 *    g++ -std=c++17 main.cpp \
 *        -I$SYSTEMC_AMS_HOME/include -I$SYSTEMC_HOME/include \
 *        -L$SYSTEMC_AMS_HOME/lib-linux64 -L$SYSTEMC_HOME/lib-linux64 \
 *        -lsystemc-ams -lsystemc -lpthread -o hmm_ams
 *
 *  Compile – with ONNX Runtime:
 *    g++ -std=c++17 main.cpp -DHAVE_ONNX_RUNTIME \
 *        -I$ONNXRT_HOME/include \
 *        -I$SYSTEMC_AMS_HOME/include -I$SYSTEMC_HOME/include \
 *        -L$ONNXRT_HOME/lib -L$SYSTEMC_AMS_HOME/lib-linux64 -L$SYSTEMC_HOME/lib-linux64 \
 *        -lonnxruntime -lsystemc-ams -lsystemc -lpthread -o hmm_ams
 */

#include "systemc.h"
#include "systemc-ams.h"
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <map>
#include <cstdlib>
#include <cstring>
#include <algorithm>


// Hidden Markov Model utilities and classes
#include "utils/Hidden_Markov_Model/HMM_utils.h"
#include "utils/Hidden_Markov_Model/HMM_csv_reader_class.h"


using namespace std;
using namespace sc_core;

// ══════════════════════════════════════════════════════════════════════════════
// Global simulation parameters  (filled by sc_main from CLI)
// ══════════════════════════════════════════════════════════════════════════════
static string g_csv_file     = "";
static string g_onnx_file    = "";      // empty = no ONNX model requested
static double g_sim_duration = 0.0;    // 0 = auto
static double g_timestep_sec = 0.0;    // 0 = auto-detect from CSV
static double g_blend        = 1.0;    // 1.0 = pure ONNX when available

// ══════════════════════════════════════════════════════════════════════════════
//  CLI parser
// ══════════════════════════════════════════════════════════════════════════════
static void print_usage(const char *prog)
{
    cout << "Usage: " << prog << " --csv <file.csv> [options]\n\n"
         << "  --csv   <path>     Training/replay CSV        (required)\n"
         << "  --onnx  <path>     Pre-trained ONNX model     (optional)\n"
         << "  --dur   <seconds>  Simulation duration        (default: 10× dataset)\n"
         << "  --ts    <seconds>  TDF sample period          (default: auto)\n"
         << "  --blend <0..1>     ONNX weight in blend       (default: 1.0)\n"
         << "  --help             Show this help\n\n"
         << "Examples:\n"
         << "  " << prog << " --csv data.csv\n"
         << "  " << prog << " --csv data.csv --onnx power_model.onnx\n"
         << "  " << prog << " --csv data.csv --onnx model.onnx --blend 0.7 --dur 7200\n";
}

static bool parse_cli(int argc, char *argv[])
{
    for (int i = 1; i < argc; i++)
    {
        string a = argv[i];
        if (a == "--help" || a == "-h") { print_usage(argv[0]); return false; }
        else if (a == "--csv"  && i+1 < argc) g_csv_file     = argv[++i];
        else if (a == "--onnx" && i+1 < argc) g_onnx_file    = argv[++i];
        else if (a == "--dur"  && i+1 < argc) g_sim_duration = atof(argv[++i]);
        else if (a == "--ts"   && i+1 < argc) g_timestep_sec = atof(argv[++i]);
        else if (a == "--blend"&& i+1 < argc) g_blend        = atof(argv[++i]);
        else { cerr << "Unknown option: " << a << "\n"; return false; }
    }
    if (g_csv_file.empty())
    {
        cerr << "ERROR: --csv is required.\n";
        print_usage(argv[0]);
        return false;
    }
    g_blend = max(0.0, min(1.0, g_blend));
    return true;
}


// ══════════════════════════════════════════════════════════════════════════════
// TDF MODULE 1 – DatasetReplayGen: Streams state indices from the training CSV in a continuous loop.
//   Also emits the raw voltage/current at each step (for ONNX feature vector).
// ══════════════════════════════════════════════════════════════════════════════
SCA_TDF_MODULE(DatasetReplayGen)
{
    sca_tdf::sca_out<int>    status_out;   // state index
    sca_tdf::sca_out<double> voltage_out;  // raw voltage (0 if not present)
    sca_tdf::sca_out<double> current_out;  // raw current (0 if not present)

    int    cursor     = 0;
    int    seq_length = 0;
    double Ts         = 1.0;

    SCA_CTOR(DatasetReplayGen) {}

    void set_attributes()
    {
        Ts = (g_timestep_sec > 0) ? g_timestep_sec : dataset_info.timestep_seconds;
        set_timestep(sca_core::sca_time(Ts, SC_SEC));
    }

    void initialize()
    {
        cursor     = 0;
        seq_length = (int)statuses.size();
        if (seq_length == 0)
        {
            cerr << "[ReplayGen] No data loaded. Stopping.\n";
            sc_stop();
            return;
        }
        cout << "[ReplayGen] Replaying " << seq_length
             << " samples (Ts=" << Ts << " s, looping).\n";
    }

    void processing()
    {
        // State index
        int idx = 0;
        auto it = dataset_info.state_to_idx.find(statuses[cursor]);
        if (it != dataset_info.state_to_idx.end()) idx = it->second;
        status_out.write(idx);

        // Voltage / current (emit 0 when column is absent)
        double v = (!voltages.empty()) ? voltages[cursor] : 0.0;
        double c = (!currents.empty()) ? currents[cursor] : 0.0;
        voltage_out.write(v);
        current_out.write(c);

        cursor = (cursor + 1) % seq_length;
    }
};


// ══════════════════════════════════════════════════════════════════════════════
// TDF MODULE 2 – PowerEstimator_TDF
//
//  Unified estimator that can run in three modes:
//    MODE_HMM    – Baum-Welch HMM only
//    MODE_ONNX   – ONNX Runtime only
//    MODE_BLEND  – weighted average of ONNX and HMM (blend weight = g_blend)
//
//  Mode is chosen automatically at initialize() time:
//    • If --onnx was given AND the model loads successfully → MODE_ONNX (or BLEND)
//    • Otherwise → MODE_HMM
// ══════════════════════════════════════════════════════════════════════════════
SCA_TDF_MODULE(PowerEstimator_TDF)
{
    sca_tdf::sca_in<int>     status_in;
    sca_tdf::sca_in<double>  voltage_in;
    sca_tdf::sca_in<double>  current_in;
    sca_tdf::sca_out<double> power_out;

    // ── backends ────────────────────────────────────────────────────────────
    HMM_baum_welch_class   hmm;
    ONNX_PowerEstimator    onnx_est;

    bool hmm_ok   = false;
    bool onnx_ok  = false;
    double Ts     = 1.0;

    enum class Mode { HMM, ONNX, BLEND } mode = Mode::HMM;

    SCA_CTOR(PowerEstimator_TDF) {}

    void set_attributes()
    {
        Ts = (g_timestep_sec > 0) ? g_timestep_sec : dataset_info.timestep_sec;
        set_timestep(sca_core::sca_time(Ts, SC_SEC));
    }

    // ── initialize ──────────────────────────────────────────────────────────
    void initialize()
    {
        print_banner("PowerEstimator_TDF  –  Initialisation");

        // ── 1. Empirical transition matrix (always built) ─────────────────
        HMM_transition_matrix_class tm;
        tm.calculate_transition_matrix();

        // ── 2. Train HMM (Baum-Welch) ─────────────────────────────────────
        cout << "\n[Estimator] Training HMM (Baum-Welch)…\n";
        if (hmm.initialize_from_data(statuses, powers))
        {
            hmm.run_baum_welch_with_validation(100, 1e-6);
            hmm.print_parameters();
            hmm_ok = true;
            cout << "[Estimator] HMM training complete.\n";
        }
        else
        {
            cerr << "[Estimator] WARNING: HMM init failed. "
                    "Will use dataset statistics as fallback.\n";
        }

        // ── 3. Load ONNX model (if requested) ─────────────────────────────
        if (!g_onnx_file.empty())
        {
            cout << "\n[Estimator] Loading ONNX model: " << g_onnx_file << "\n";
            onnx_ok = onnx_est.load(g_onnx_file);
            if (onnx_ok)
                onnx_est.print_info();
            else
                cerr << "[Estimator] WARNING: ONNX load failed. "
                        "Falling back to HMM.\n";
        }

        // ── 4. Decide operating mode ───────────────────────────────────────
        if (onnx_ok && hmm_ok && g_blend < 1.0 && g_blend > 0.0)
            mode = Mode::BLEND;
        else if (onnx_ok)
            mode = Mode::ONNX;
        else
            mode = Mode::HMM;

        cout << "\n[Estimator] Active mode: ";
        switch (mode)
        {
            case Mode::HMM:   cout << "HMM (Baum-Welch)\n";              break;
            case Mode::ONNX:  cout << "ONNX Runtime\n";                  break;
            case Mode::BLEND: cout << "BLEND  (ONNX×" << g_blend
                                   << " + HMM×" << (1.0-g_blend) << ")\n"; break;
        }

        // ── 5. Dataset summary ─────────────────────────────────────────────
        cout << "\n[Estimator] Dataset summary:\n";
        cout << "  States (" << dataset_info.num_states << "):\n";
        for (const auto &s : dataset_info.unique_states)
            cout << "    '" << s << "'"
                 << "  avg=" << fixed << setprecision(3)
                 << dataset_info.state_avg_power.at(s) << " W\n";
        cout << "  Power range: ["
             << dataset_info.power_min << ", "
             << dataset_info.power_max << "] W  mean="
             << dataset_info.power_mean << " W\n";
        cout << "  Timestep: " << Ts << " s\n";
        cout << "════════════════════════════════════════════════════\n\n";
    }

    // ── processing ──────────────────────────────────────────────────────────
    void processing()
    {
        int    idx = status_in.read();
        double v   = voltage_in.read();
        double c   = current_in.read();

        double pwr = compute_power(idx, v, c);
        power_out.write(pwr);

        // Throttled logging
        static long calls = 0;
        if (calls++ % 1000 == 0)
        {
            string lbl = (idx >= 0 && idx < (int)dataset_info.unique_states.size())
                         ? dataset_info.unique_states[idx] : "?";
            cout << "[Estimator] t=" << fixed << setprecision(1)
                 << get_time().to_seconds() << " s"
                 << "  state=" << idx << " (" << lbl << ")"
                 << "  power=" << setprecision(4) << pwr << " W"
                 << "  [" << mode_str() << "]\n";
        }
    }

private:
    // ── Power computation (dispatches to the right backend) ────────────────
    double compute_power(int state_idx, double v, double c) const
    {
        const Dataset_information &di = dataset_info;

        // Fallback: per-state average or global mean
        string lbl = (state_idx >= 0 && state_idx < (int)di.unique_states.size())
                     ? di.unique_states[state_idx] : "";
        double fallback = lbl.empty() ? di.power_mean
                        : [&]() -> double {
                            auto it = di.state_avg_power.find(lbl);
                            return (it != di.state_avg_power.end())
                                   ? it->second : di.power_mean;
                          }();

        switch (mode)
        {
            // ── Pure HMM ────────────────────────────────────────────────────
            case Mode::HMM:
            {
                if (!hmm_ok || lbl.empty()) return fallback;
                auto est = hmm.estimate_power_consumption({lbl});
                return est.empty() ? fallback : est[0];
            }

            // ── Pure ONNX ───────────────────────────────────────────────────
            case Mode::ONNX:
            {
                return onnx_est.estimate(state_idx, v, c);
            }

            // ── Weighted blend ──────────────────────────────────────────────
            case Mode::BLEND:
            {
                double onnx_pwr = onnx_est.estimate(state_idx, v, c);
                double hmm_pwr  = fallback;
                if (hmm_ok && !lbl.empty())
                {
                    auto est = hmm.estimate_power_consumption({lbl});
                    if (!est.empty()) hmm_pwr = est[0];
                }
                return g_blend * onnx_pwr + (1.0 - g_blend) * hmm_pwr;
            }
        }
        return fallback;
    }

    const char *mode_str() const
    {
        switch(mode)
        {
            case Mode::HMM:   return "HMM";
            case Mode::ONNX:  return "ONNX";
            case Mode::BLEND: return "BLEND";
        }
        return "?";
    }

    static void print_banner(const string &title)
    {
        string line(52, '═');
        cout << "\n╔" << line << "╗\n"
             << "║  " << left << setw(50) << title << "║\n"
             << "╚" << line << "╝\n";
    }
};


// ══════════════════════════════════════════════════════════════════════════════
// TDF MODULE 3 – EnergyIntegrator_TDF
//   Rectangle-rule integration E += P·Δt.
//   Tracks per-state energy, writes a CSV report at end.
// ══════════════════════════════════════════════════════════════════════════════
SCA_TDF_MODULE(EnergyIntegrator_TDF)
{
    sca_tdf::sca_in<double> power_in;

    double total_energy_J  = 0.0;
    double cum_power       = 0.0;
    double peak_power      = 0.0;
    double min_power_seen  = 1e300;
    long   sample_count    = 0;
    double Ts              = 1.0;

    map<string,double> state_energy_J;
    map<string,long>   state_samples;

    SCA_CTOR(EnergyIntegrator_TDF) {}

    void set_attributes()
    {
        Ts = (g_timestep_sec > 0) ? g_timestep_sec : dataset_info.timestep_sec;
        set_timestep(sca_core::sca_time(Ts, SC_SEC));
    }

    void initialize()
    {
        Ts = get_timestep().to_seconds();
        for (const auto &s : dataset_info.unique_states)
        { state_energy_J[s] = 0.0; state_samples[s] = 0; }
    }

    void processing()
    {
        double pwr = power_in.read();
        total_energy_J += pwr * Ts;
        cum_power      += pwr;
        sample_count++;
        if (pwr > peak_power)    peak_power    = pwr;
        if (pwr < min_power_seen) min_power_seen = pwr;

        // Per-state accounting (synced with DatasetReplayGen cursor)
        static long cursor = 0;
        if (!statuses.empty())
        {
            const string &lbl = statuses[cursor % (long)statuses.size()];
            if (state_energy_J.count(lbl))
            { state_energy_J[lbl] += pwr * Ts; state_samples[lbl]++; }
            cursor++;
        }
    }

    double get_total_energy()  const { return total_energy_J; }
    double get_average_power() const
    { return sample_count > 0 ? cum_power / sample_count : 0.0; }
    double get_peak_power()    const { return peak_power; }
    long   get_sample_count()  const { return sample_count; }

    void print_statistics(const string &backend_label) const
    {
        double sim_t = sample_count * Ts;
        string line(52, '═');
        cout << "\n╔" << line << "╗\n"
             << "║         Final Energy & Power Statistics           ║\n"
             << "╚" << line << "╝\n";
        cout << "  Dataset       : " << g_csv_file         << "\n";
        cout << "  Backend       : " << backend_label      << "\n";
        cout << "  ONNX model    : "
             << (g_onnx_file.empty() ? "(none)" : g_onnx_file) << "\n";
        cout << "  Blend weight  : " << g_blend            << "\n";
        cout << "  Sim duration  : " << fixed << setprecision(1)
             << sim_t << " s  (" << sim_t/3600.0 << " h)\n";
        cout << "  Samples       : " << sample_count       << "\n";
        cout << "  Timestep      : " << Ts                 << " s\n";
        cout << "  Average power : " << fixed << setprecision(3)
             << get_average_power() << " W\n";
        cout << "  Min power     : " << min_power_seen     << " W\n";
        cout << "  Peak power    : " << peak_power         << " W\n";
        cout << "  Total energy  : " << total_energy_J     << " J\n";
        cout << "  Total energy  : " << total_energy_J/3600.0 << " Wh\n";

        if (!state_energy_J.empty())
        {
            cout << "\n  Per-state energy breakdown:\n";
            for (const auto &[s,e] : state_energy_J)
            {
                long   ns  = state_samples.count(s) ? state_samples.at(s) : 0;
                double pct = (total_energy_J > 0) ? 100.0*e/total_energy_J : 0.0;
                cout << "    " << left << setw(22) << s
                     << " " << fixed << setprecision(3) << e << " J"
                     << "  (" << setprecision(1) << pct << "%)"
                     << "  n=" << ns << "\n";
            }
        }
        cout << "════════════════════════════════════════════════════\n";

        write_report_csv("hmm_power_report.csv", sim_t, backend_label);
    }

    void write_report_csv(const string &path, double sim_t,
                          const string &backend) const
    {
        ofstream f(path);
        if (!f.is_open()) { cerr << "[Integrator] Cannot write " << path << "\n"; return; }
        f << "metric,value,unit\n";
        f << "dataset,"        << g_csv_file        << ",\n";
        f << "onnx_model,"     << g_onnx_file        << ",\n";
        f << "backend,"        << backend            << ",\n";
        f << "blend_weight,"   << g_blend            << ",\n";
        f << "sim_duration,"   << sim_t              << ",s\n";
        f << "samples,"        << sample_count       << ",\n";
        f << "timestep,"       << Ts                 << ",s\n";
        f << "average_power,"  << get_average_power()<< ",W\n";
        f << "min_power,"      << min_power_seen     << ",W\n";
        f << "peak_power,"     << peak_power         << ",W\n";
        f << "total_energy_J," << total_energy_J     << ",J\n";
        f << "total_energy_Wh,"<< total_energy_J/3600.0 << ",Wh\n";
        for (const auto &[s,e] : state_energy_J)
        {
            long ns = state_samples.count(s) ? state_samples.at(s) : 0;
            f << "state_energy_"  << s << "," << e  << ",J\n";
            f << "state_samples_" << s << "," << ns << ",\n";
        }
        f.close();
        cout << "[Integrator] Report → " << path << "\n";
    }
};


// ══════════════════════════════════════════════════════════════════════════════
//  sc_main
// ══════════════════════════════════════════════════════════════════════════════
int sc_main(int argc, char *argv[])
{
    // ── CLI ──────────────────────────────────────────────────────────────────
    if (!parse_cli(argc, argv)) return 1;

    cout << "╔══════════════════════════════════════════════════════╗\n"
         << "║  SystemC-AMS Power Estimation  (HMM + ONNX backend)  ║\n"
         << "╚══════════════════════════════════════════════════════╝\n";
    cout << "  CSV    : " << g_csv_file  << "\n";
    cout << "  ONNX   : " << (g_onnx_file.empty() ? "(none – HMM mode)" : g_onnx_file) << "\n";
    cout << "  Blend  : " << g_blend     << "\n\n";

    // ── Pre-parse CSV (fills dataset_info before elaboration) ───────────────
    {
        CSV_reader pre;
        if (!pre.parse_CSV_file(g_csv_file))
        {
            cerr << "FATAL: cannot parse '" << g_csv_file << "'.\n";
            return 1;
        }
    }

    // ── Resolve timing ───────────────────────────────────────────────────────
    double Ts = (g_timestep_sec > 0) ? g_timestep_sec : dataset_info.timestep_sec;
    if (g_sim_duration <= 0)
        g_sim_duration = (double)measurements.size() * Ts * 10.0;

    cout << "  Timestep : " << Ts << " s\n";
    cout << "  Sim time : " << g_sim_duration << " s"
         << " (" << g_sim_duration/3600.0 << " h)\n\n";

    sc_set_time_resolution(1e-9, SC_SEC);

    // ── TDF signals ──────────────────────────────────────────────────────────
    sca_tdf::sca_signal<int>    sig_status  ("sig_status");
    sca_tdf::sca_signal<double> sig_voltage ("sig_voltage");
    sca_tdf::sca_signal<double> sig_current ("sig_current");
    sca_tdf::sca_signal<double> sig_power   ("sig_power");

    // ── Module instantiation ─────────────────────────────────────────────────
    DatasetReplayGen     gen  ("dataset_replay_gen");
    PowerEstimator_TDF   est  ("power_estimator");
    EnergyIntegrator_TDF intg ("energy_integrator");

    // ── Port binding ─────────────────────────────────────────────────────────
    gen .status_out  (sig_status);
    gen .voltage_out (sig_voltage);
    gen .current_out (sig_current);

    est .status_in   (sig_status);
    est .voltage_in  (sig_voltage);
    est .current_in  (sig_current);
    est .power_out   (sig_power);

    intg.power_in    (sig_power);

    // ── Run ──────────────────────────────────────────────────────────────────
    sc_start(g_sim_duration, SC_SEC);

    cout << "\nSimulation finished.\n";

    // Determine backend label for the report
    string backend = "HMM";
    if (!g_onnx_file.empty())
    {
        if (g_blend >= 1.0)       backend = "ONNX";
        else if (g_blend <= 0.0)  backend = "HMM";
        else                      backend = "BLEND(onnx=" + to_string(g_blend) + ")";
    }
    intg.print_statistics(backend);

    return 0;
}