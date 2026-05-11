/******************************************************************************
 * @file    hmm_main.cpp
 * @brief   sc_main: wires HMM_AMS_DataSource → HMM_Estimator_TDF → HMM_Sink_TDF
 *
 * Topology  (pure SystemC-AMS TDF, no TLM, no global utils.h vectors)
 * -------------------------------------------------------------------
 *
 *   [HMM_AMS_DataSource]
 *        sca_out<int>    state_id       ─┐
 *        sca_out<double> power           ├──► [HMM_Estimator_TDF]
 *        sca_out<bool>   valid          ─┘        │
 *                                                  │ sca_out<double> predicted_power
 *                                                  │ sca_out<double> observed_power
 *                                                  │ sca_out<double> abs_error
 *                                                  │ sca_out<int>    next_state_id
 *                                                  │ sca_out<bool>   retrained
 *                                                  │ sca_out<bool>   ready
 *                                                  ▼
 *                                          [HMM_Sink_TDF]
 *                                           logs CSV, prints MAE / RMSE / R²
 *
 * CSV format expected (semicolon-separated, as in the original project):
 *   timing;voltage;current;power;status
 *   (header row is skipped, only 'power' and 'status' columns are used)
 *
 * CLI flags
 * ---------
 *   --csv PATH          input measurement CSV (def: measurements.csv)
 *   --output PATH       predictions CSV out   (def: hmm_predictions.csv)
 *   --period SEC        TDF tick period       (def: 1.0 s)
 *   --window N          sliding-window size   (def: 500)
 *   --retrain-period N  retrain every N ticks (def: 50)
 *   --bw-iters N        Baum-Welch passes/retrain (def: 5)
 *   --power-bins N      emission discretisation   (def: 15)
 *   --max-samples N     cap dataset rows          (def: all)
 *   --debug-every N     trace every N samples     (def: off)
 *   --debug-verbose     trace every tick
 *   -h / --help
 *****************************************************************************/

#include "hmm_ams_data_source.h"
#include "hmm_estimator_tdf.h"
#include "hmm_online_engine.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// =============================================================================
// Tiny CSV loader (semicolon-separated, matches the original project format)
// =============================================================================

namespace detail
{
    // RFC-4180-aware CSV splitter: handles quoted fields containing the
    // delimiter or a decimal-comma (European locale numbers like "1,09E+00").
    static std::vector<std::string> split(const std::string& s, char sep)
    {
        std::vector<std::string> out;
        std::string tok;
        bool in_quotes = false;
        for (std::size_t i = 0; i < s.size(); ++i)
        {
            char c = s[i];
            if (c == '"')
            {
                if (in_quotes && i + 1 < s.size() && s[i+1] == '"')
                { tok += '"'; ++i; }           // escaped quote inside field
                else
                { in_quotes = !in_quotes; }    // open / close quoted field
            }
            else if (c == sep && !in_quotes)
            {
                while (!tok.empty() && (tok.back() == '\r' || tok.back() == ' '))
                    tok.pop_back();
                out.push_back(tok);
                tok.clear();
            }
            else { tok += c; }
        }
        while (!tok.empty() && (tok.back() == '\r' || tok.back() == ' '))
            tok.pop_back();
        out.push_back(tok);
        return out;
    }

    static double parse_double(const std::string& s)
    {
        std::string clean = s;
        for (auto& c : clean) if (c == ',') c = '.';
        try { return std::stod(clean); } catch (...) { return 0.0; }
    }
}

static std::vector<HMMSample> load_csv(const std::string& path,
                                       int max_samples = -1)
{
    std::ifstream f(path);
    if (!f.is_open())
        throw std::runtime_error("Cannot open CSV: " + path);

    std::string header_line;
    if (!std::getline(f, header_line))
        throw std::runtime_error("Empty CSV: " + path);

    // Auto-detect delimiter: whichever of ',' or ';' appears more in the header
    char sep = ';';
    {
        int nc = static_cast<int>(std::count(header_line.begin(), header_line.end(), ','));
        int ns = static_cast<int>(std::count(header_line.begin(), header_line.end(), ';'));
        if (nc > ns) sep = ',';
    }

    auto header = detail::split(header_line, sep);

    // Case-insensitive substring match — handles "Power [W]", "Status", etc.
    auto col_matches = [](const std::string& h, const std::string& key) {
        std::string lo = h;
        std::transform(lo.begin(), lo.end(), lo.begin(), ::tolower);
        return lo.find(key) != std::string::npos;
    };

    int power_col = -1, status_col = -1;
    for (int i = 0; i < (int)header.size(); ++i)
    {
        if (power_col  < 0 && col_matches(header[i], "power"))  power_col  = i;
        if (status_col < 0 && col_matches(header[i], "status")) status_col = i;
    }
    if (power_col < 0)  throw std::runtime_error("CSV missing 'power' column");
    if (status_col < 0) throw std::runtime_error("CSV missing 'status' column");

    std::vector<HMMSample> rows;
    std::string line;
    int line_no = 1;
    while (std::getline(f, line))
    {
        ++line_no;
        if (line.empty()) continue;
        auto cells = detail::split(line, sep);
        if ((int)cells.size() <= std::max(power_col, status_col))
        {
            std::cerr << "[CSV] line " << line_no << ": too few cells — skipping\n";
            continue;
        }
        HMMSample s;
        s.power = detail::parse_double(cells[power_col]);
        s.state = cells[status_col];
        rows.push_back(s);
        if (max_samples > 0 && (int)rows.size() >= max_samples) break;
    }
    std::cout << "[CSV] loaded " << rows.size() << " samples from " << path << "\n";
    return rows;
}

// =============================================================================
// HMM_Sink_TDF
// =============================================================================

SCA_TDF_MODULE(HMM_Sink_TDF)
{
public:
    sca_tdf::sca_in<double> predicted_power_in;
    sca_tdf::sca_in<double> observed_power_in;
    sca_tdf::sca_in<double> abs_error_in;
    sca_tdf::sca_in<int>    next_state_id_in;
    sca_tdf::sca_in<bool>   retrained_in;
    sca_tdf::sca_in<bool>   ready_in;

    HMM_Sink_TDF(sc_core::sc_module_name        name,
                 const std::vector<std::string>& state_names,
                 const std::string&              output_csv,
                 double                          timestep_sec,
                 int                             debug_every   = 0,
                 bool                            debug_verbose = false)
        : sca_module          (name),
          predicted_power_in  ("predicted_power_in"),
          observed_power_in   ("observed_power_in"),
          abs_error_in        ("abs_error_in"),
          next_state_id_in    ("next_state_id_in"),
          retrained_in        ("retrained_in"),
          ready_in            ("ready_in"),
          state_names_        (state_names),
          output_path_        (output_csv),
          ts_                 (timestep_sec),
          debug_every_        (debug_every),
          debug_verbose_      (debug_verbose)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        out_.open(output_path_);
        if (!out_.is_open())
        { std::cerr << "[HMM_Sink] cannot open " << output_path_ << "\n"; return; }

        out_ << "t_sec,tdf_tick,sample_idx,"
             << "predicted_W,observed_W,abs_error_W,"
             << "next_state,retrained,tick_type\n";
        std::cout << "[HMM_Sink] writing -> " << output_path_ << "\n";
    }

    void processing() override
    {
        const double pred      = predicted_power_in.read();
        const double obs       = observed_power_in .read();
        const double err       = abs_error_in      .read();
        const int    next_sid  = next_state_id_in  .read();
        const bool   retrained = retrained_in      .read();
        const bool   ready     = ready_in          .read();

        const double t = get_time().to_seconds();
        ++total_ticks_;

        std::string next_name = "?";
        if (next_sid >= 0 && next_sid < (int)state_names_.size())
            next_name = state_names_[next_sid];

        const bool repeated = (obs == last_obs_ && pred == last_pred_);
        const char* tick_type =
            !ready   ? "pre-data" :
            repeated ? "repeated" : "new";

        if (debug_verbose_)
        {
            std::cout << std::fixed << std::setprecision(1)
                      << "[Sink|tick " << std::setw(6) << total_ticks_
                      << "  t=" << std::setw(10) << t << " s"
                      << "  type=" << std::setw(9) << std::left << tick_type
                      << std::right
                      << "]  pred=" << std::setw(8) << std::setprecision(3) << pred
                      << " W  obs=" << std::setw(8) << obs
                      << " W  err=" << std::setw(7) << err
                      << " W  next=" << next_name
                      << (retrained ? "  [RETRAINED]" : "")
                      << "\n";
        }

        if (out_.is_open())
            out_ << std::fixed << std::setprecision(4)
                 << t             << ","
                 << total_ticks_  << ","
                 << sample_idx_   << ","
                 << pred          << ","
                 << obs           << ","
                 << err           << ","
                 << next_name     << ","
                 << (retrained ? "1" : "0") << ","
                 << tick_type     << "\n";

        if (!ready || repeated) return;

        ++n_;
        ++sample_idx_;
        sum_abs_   += err;
        sum_sq_    += err * err;
        sum_obs_   += obs;
        sum_obs2_  += obs * obs;
        if (retrained) ++retrain_events_;

        last_pred_ = pred;
        last_obs_  = obs;

        if (debug_every_ > 0 && (n_ % (std::size_t)debug_every_ == 0))
        {
            std::cout << std::fixed << std::setprecision(3)
                      << "[Sink|sample " << std::setw(6) << n_
                      << "  t=" << std::setw(10) << t << " s"
                      << "]  pred=" << std::setw(8) << pred
                      << " W  obs=" << std::setw(8) << obs
                      << " W  running_MAE=" << std::setw(7) << (sum_abs_/n_)
                      << " W  retrains=" << retrain_events_
                      << "\n";
        }
    }

    ~HMM_Sink_TDF() override
    {
        if (out_.is_open()) out_.close();
        print_summary();
    }

private:
    void print_summary() const
    {
        if (n_ == 0) { std::cout << "[HMM_Sink] no samples logged\n"; return; }

        const double mean_obs = sum_obs_  / n_;
        const double mae      = sum_abs_  / n_;
        const double rmse     = std::sqrt(sum_sq_ / n_);
        const double ss_tot   = sum_obs2_ - n_ * mean_obs * mean_obs;
        const double r2       = (ss_tot > 0.0) ? (1.0 - sum_sq_ / ss_tot) : 0.0;

        std::cout << "\n=========================================================\n"
                  << "           HMM ONLINE SIMULATION SUMMARY\n"
                  << "=========================================================\n"
                  << "  TDF ticks total    : " << total_ticks_           << "\n"
                  << "  unique samples     : " << n_                     << "\n"
                  << "  skipped ticks      : " << (total_ticks_ - n_)
                  << " (pre-data + repeated)\n"
                  << "  retrain events     : " << retrain_events_        << "\n"
                  << "---------------------------------------------------------\n"
                  << "  mean observed pwr  : " << mean_obs << " W\n"
                  << "  MAE                : " << mae      << " W\n"
                  << "  RMSE               : " << rmse     << " W\n"
                  << "  R²                 : " << r2                     << "\n"
                  << "=========================================================\n";
    }

    std::vector<std::string> state_names_;
    std::string   output_path_;
    double        ts_;
    int           debug_every_;
    bool          debug_verbose_;
    std::ofstream out_;

    std::size_t n_             = 0;
    std::size_t total_ticks_   = 0;
    std::size_t sample_idx_    = 0;
    std::size_t retrain_events_= 0;
    double      sum_abs_  = 0.0;
    double      sum_sq_   = 0.0;
    double      sum_obs_  = 0.0;
    double      sum_obs2_ = 0.0;
    double      last_pred_ = -1e300;
    double      last_obs_  = -1e300;
};

// =============================================================================
// CLI
// =============================================================================

struct Args
{
    std::string csv_path     = "/home/andrei28/FDL2026/datasets/DVCOn_challenge_dataset.csv";
    std::string output_csv   = "hmm_predictions.csv";
    double      period_sec   = 1.0;
    int         window       = 150;
    int         retrain_per  = 20;
    int         bw_iters     = 5;
    int         power_bins   = 15;
    int         max_samples  = -1;
    int         debug_every  = 0;
    bool        debug_verbose= false;
    int         hmm_warmup   = 3;
    double      hmm_blend_max= 0.5;
    std::string strip_suffix = " Bluetooth"; // collapse Bluetooth sub-states
};

static void print_help(const char* prog)
{
    std::cout
        << "usage: " << prog << " [options]\n"
        << "  --csv PATH          input CSV  (def: DVCon...csv)\n"
        << "  --output PATH       output CSV (def: hmm_predictions.csv)\n"
        << "  --period SEC        TDF tick period (def: 1.0)\n"
        << "  --window N          sliding window size (def: 150)\n"
        << "  --retrain-period N  retrain every N new samples (def: 20)\n"
        << "  --bw-iters N        Baum-Welch iterations per retrain (def: 5)\n"
        << "  --power-bins N      emission discretisation bins (def: 15)\n"
        << "  --max-samples N     cap dataset rows (def: all)\n"
        << "  --hmm-warmup N      retrains before HMM blended in (def: 3)\n"
        << "  --hmm-blend-max F   max HMM weight 0..1 (def: 0.5)\n"
        << "  --strip-suffix STR  strip suffix from state names (def: ' Bluetooth')\n"
        << "  --debug-every N     trace every N logged samples\n"
        << "  --debug-verbose     trace EVERY TDF tick\n"
        << "  -h, --help\n";
}

static Args parse_cli(int argc, char* argv[])
{
    Args a;
    auto next = [&](int i) -> std::string {
        if (i + 1 >= argc) { print_help(argv[0]); std::exit(1); }
        return argv[i + 1];
    };
    for (int i = 1; i < argc; ++i)
    {
        std::string k = argv[i];
        if      (k == "--csv")           { a.csv_path      = next(i); ++i; }
        else if (k == "--output")        { a.output_csv    = next(i); ++i; }
        else if (k == "--period")        { a.period_sec    = std::stod(next(i)); ++i; }
        else if (k == "--window")        { a.window        = std::stoi(next(i)); ++i; }
        else if (k == "--retrain-period"){ a.retrain_per   = std::stoi(next(i)); ++i; }
        else if (k == "--bw-iters")      { a.bw_iters      = std::stoi(next(i)); ++i; }
        else if (k == "--power-bins")    { a.power_bins    = std::stoi(next(i)); ++i; }
        else if (k == "--max-samples")   { a.max_samples   = std::stoi(next(i)); ++i; }
        else if (k == "--hmm-warmup")    { a.hmm_warmup    = std::stoi(next(i)); ++i; }
        else if (k == "--hmm-blend-max") { a.hmm_blend_max = std::stod(next(i)); ++i; }
        else if (k == "--strip-suffix")  { a.strip_suffix  = next(i); ++i; }
        else if (k == "--debug-every")   { a.debug_every   = std::stoi(next(i)); ++i; }
        else if (k == "--debug-verbose") { a.debug_verbose = true; }
        else if (k == "-h" || k == "--help") { print_help(argv[0]); std::exit(0); }
        else { std::cerr << "unknown flag: " << k << "\n";
               print_help(argv[0]); std::exit(1); }
    }
    return a;
}

// =============================================================================
// sc_main
// =============================================================================

int sc_main(int argc, char* argv[])
{
    const Args args = parse_cli(argc, argv);

    std::cout << "=========================================================\n"
              << "       HMM Online Learning  +  SystemC-AMS testbench\n"
              << "=========================================================\n"
              << "  CSV           : " << args.csv_path    << "\n"
              << "  output csv    : " << args.output_csv  << "\n"
              << "  period        : " << args.period_sec  << " s\n"
              << "  window        : " << args.window      << " samples\n"
              << "  retrain every : " << args.retrain_per << " samples\n"
              << "  BW iterations : " << args.bw_iters    << " per retrain\n"
              << "  power bins    : " << args.power_bins  << "\n"
              << "  HMM warmup    : " << args.hmm_warmup  << " retrains\n"
              << "  HMM blend max : " << args.hmm_blend_max << "\n"
              << "  strip suffix  : \""  << args.strip_suffix << "\"\n";

    // ---- 1. Load CSV --------------------------------------------------------
    std::vector<HMMSample> samples;
    try { samples = load_csv(args.csv_path, args.max_samples); }
    catch (const std::exception& e)
    { std::cerr << "FATAL: " << e.what() << "\n"; return 1; }
    if (samples.empty()) { std::cerr << "FATAL: no rows in CSV\n"; return 1; }

    // ---- 2. Build shared state-name list ------------------------------------
    // The state_names vector is the integer↔string codec shared by all modules.
    // We scan the dataset once to find all unique states in insertion order.
    std::vector<std::string> state_names;
    {
        std::set<std::string> seen;
        for (const auto& s : samples)
            if (seen.insert(s.state).second)
                state_names.push_back(s.state);
    }
    std::cout << "  unique states : " << state_names.size() << " →";
    for (const auto& n : state_names) std::cout << " | " << n;
    std::cout << " |\n";

    // ---- 3. Build online HMM engine -----------------------------------------
    HMMOnlineEngine::Config ecfg;
    ecfg.window_size          = args.window;
    ecfg.retrain_period       = args.retrain_per;
    ecfg.bw_iterations        = args.bw_iters;
    ecfg.num_power_bins       = args.power_bins;
    ecfg.hmm_warmup_retrains  = args.hmm_warmup;
    ecfg.hmm_blend_max        = args.hmm_blend_max;
    ecfg.strip_state_suffix   = args.strip_suffix;

    auto engine = std::make_unique<HMMOnlineEngine>(ecfg);

    // ---- 4. Instantiate modules ---------------------------------------------
    HMM_AMS_DataSource source("hmm_source", std::move(samples),
                               state_names, args.period_sec);
    HMM_Estimator_TDF  estimator("hmm_est", std::move(engine),
                                  state_names, args.period_sec);
    HMM_Sink_TDF       sink("hmm_sink", state_names, args.output_csv,
                             args.period_sec,
                             args.debug_every, args.debug_verbose);

    // ---- 5. Wire TDF signals ------------------------------------------------
    // Source → Estimator
    sca_tdf::sca_signal<int>    sig_state_id;
    sca_tdf::sca_signal<double> sig_power;
    sca_tdf::sca_signal<bool>   sig_valid;

    source.state_id_out(sig_state_id);
    source.power_out   (sig_power);
    source.valid_out   (sig_valid);

    estimator.state_id_in(sig_state_id);
    estimator.power_in   (sig_power);
    estimator.valid_in   (sig_valid);

    // Estimator → Sink
    sca_tdf::sca_signal<double> sig_pred;
    sca_tdf::sca_signal<double> sig_obs;
    sca_tdf::sca_signal<double> sig_err;
    sca_tdf::sca_signal<int>    sig_next_sid;
    sca_tdf::sca_signal<bool>   sig_retrained;
    sca_tdf::sca_signal<bool>   sig_ready;

    estimator.predicted_power_out(sig_pred);
    estimator.observed_power_out (sig_obs);
    estimator.abs_error_out      (sig_err);
    estimator.next_state_id_out  (sig_next_sid);
    estimator.retrained_out      (sig_retrained);
    estimator.ready_out          (sig_ready);

    sink.predicted_power_in(sig_pred);
    sink.observed_power_in (sig_obs);
    sink.abs_error_in      (sig_err);
    sink.next_state_id_in  (sig_next_sid);
    sink.retrained_in      (sig_retrained);
    sink.ready_in          (sig_ready);

    // ---- 6. Run -------------------------------------------------------------
    std::cout << "[main] starting simulation\n";
    sc_core::sc_start();
    std::cout << "[main] simulation finished at "
              << sc_core::sc_time_stamp() << "\n"
              << "[main] estimator processed "
              << estimator.num_processed() << " samples, "
              << estimator.retrain_count() << " HMM retrains\n";

    return 0;
}