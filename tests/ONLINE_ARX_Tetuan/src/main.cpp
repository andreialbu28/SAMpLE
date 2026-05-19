/******************************************************************************
 * @file    models/arx/main.cpp
 * @brief   sc_main for the ARX-RLS online learning testbench.
 *
 * Pipeline (pure SystemC-AMS TDF, no ONNX, no Python)
 * ─────────────────────────────────────────────────────
 *
 *   [AMS_DataSource]       streams (features, ground_truth, valid) per tick
 *          │
 *          ▼
 *   [ARX_Estimator_TDF]    per tick (online loop):
 *                            1. push(u(t))          slide history window
 *                            2. predict()            y_hat = phi^T · theta
 *                            3. emit to sink         prediction / error / ready
 *                            4. update(y(t))         RLS: update theta, P
 *          │
 *          ▼
 *   [Sink_TDF]             logs per-tick CSV, prints final MAE/RMSE/R²
 *
 * Build:   bash build.sh arx
 * Run:     ./build/arx_sim --help
 *****************************************************************************/

#include "ams_data_source.h"
#include "arx_estimator_tdf.h"
#include "arx_rls_predictor.h"
#include "csv_loader.h"
#include "feature_vector.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
// Feature columns — must match FEATURE_COLS in models/rf/train_rf.py exactly.
// Passed to the predictor for labelled theta printouts.
// ─────────────────────────────────────────────────────────────────────────────
static const std::vector<std::string> kFeatureCols = {
    "temp_outdoor", "humidity",   "wind_speed", "solar_rad",  "rainfall",
    "hour_sin",     "hour_cos",   "dow_sin",    "dow_cos",
    "month_sin",    "month_cos",
};
static_assert(rfsim::kNumFeatures == 11,
    "kNumFeatures must match kFeatureCols");
static const std::string kTargetCol = "zone1_power";

// =============================================================================
// Sink_TDF
// =============================================================================

SCA_TDF_MODULE(Sink_TDF)
{
public:
    sca_tdf::sca_in<double> prediction_in;
    sca_tdf::sca_in<double> ground_truth_in;
    sca_tdf::sca_in<double> abs_error_in;
    sca_tdf::sca_in<bool>   ready_in;

    Sink_TDF(sc_core::sc_module_name name,
             const std::string& output_csv, double ts,
             int debug_every   = 0,
             bool debug_verbose = false,
             int debug_model    = 0,
             const ARXRLSPredictor* pred_ptr = nullptr)
      : sca_module(name),
        prediction_in  ("prediction_in"),
        ground_truth_in("ground_truth_in"),
        abs_error_in   ("abs_error_in"),
        ready_in       ("ready_in"),
        output_path_(output_csv), ts_(ts),
        debug_every_(debug_every), debug_verbose_(debug_verbose),
        debug_model_(debug_model), pred_ptr_(pred_ptr)
    {}

    void set_attributes() override
    { set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC)); }

    void initialize() override
    {
        out_.open(output_path_);
        if (!out_.is_open())
        { std::cerr << "[Sink] cannot open " << output_path_ << "\n"; return; }
        out_ << "t_sec,tdf_tick,sample_idx,"
             << "predicted_W,actual_W,abs_error_W,tick_type\n";
        std::cout << "[Sink] writing -> " << output_path_ << "\n";
    }

    void processing() override
    {
        const double pred   = prediction_in   .read();
        const double truth  = ground_truth_in .read();
        const double err    = abs_error_in    .read();
        const bool   ready  = ready_in        .read();
        const double t      = get_time().to_seconds();
        const bool repeated = (truth == last_truth_ && pred == last_pred_);

        const char* tick_type =
            !ready && total_ticks_ < 2 ? "warm-up"   :
            !ready                     ? "post-data" :
            repeated                   ? "repeated"  : "new";

        ++total_ticks_;

        if (debug_verbose_)
            std::cout << std::fixed << std::setprecision(1)
                      << "[Sink|tick " << std::setw(6) << total_ticks_
                      << "  t=" << std::setw(10) << t << " s"
                      << "  type=" << std::setw(10) << std::left << tick_type
                      << std::right
                      << "]  pred=" << std::setw(9) << pred
                      << " W  truth=" << std::setw(9) << truth
                      << " W  err=" << std::setw(9) << err
                      << " W  ready=" << (ready ? "Y" : "N") << "\n";

        if (out_.is_open())
            out_ << std::fixed << std::setprecision(2)
                 << t << "," << total_ticks_ << "," << sample_idx_
                 << "," << pred << "," << truth << "," << err
                 << "," << tick_type << "\n";

        if (!ready || repeated) return;

        ++sample_idx_; ++n_;
        sum_abs_   += err;
        sum_sq_    += err * err;
        sum_truth_ += truth;
        sum_t2_    += truth * truth;
        last_truth_ = truth;
        last_pred_  = pred;

        if (debug_every_ > 0 &&
            (n_ % static_cast<std::size_t>(debug_every_) == 0))
            std::cout << std::fixed << std::setprecision(1)
                      << "[Sink|sample " << std::setw(6) << n_
                      << "  t=" << std::setw(10) << t << " s"
                      << "]  pred=" << std::setw(9) << pred
                      << " W  truth=" << std::setw(9) << truth
                      << " W  err=" << std::setw(8) << err
                      << " W  running_MAE="
                      << std::setw(8) << (sum_abs_ / n_) << " W\n";

        // Theta table printed every debug_model_ samples
        if (debug_model_ > 0 && pred_ptr_ &&
            (n_ % static_cast<std::size_t>(debug_model_) == 0))
        {
            pred_ptr_->print_theta("sample " + std::to_string(n_));
            pred_ptr_->print_convergence_stats();
        }
    }

    ~Sink_TDF() override
    { if (out_.is_open()) out_.close(); print_summary(); }

private:
    void print_summary() const
    {
        if (n_ == 0) { std::cout << "[Sink] no samples logged\n"; return; }
        const double mae  = sum_abs_ / n_;
        const double rmse = std::sqrt(sum_sq_ / n_);
        const double mt   = sum_truth_ / n_;
        const double sst  = sum_t2_ - n_ * mt * mt;
        const double r2   = sst > 0.0 ? 1.0 - (sum_sq_ / sst) : 0.0;
        std::cout
            << "\n=========================================================\n"
            << "      ARX-RLS Online  +  SystemC-AMS  results\n"
            << "=========================================================\n"
            << "  Logged samples : " << n_
            << "  (warm-up ticks excluded)\n"
            << "---------------------------------------------------------\n"
            << "  mean truth     : " << std::fixed << std::setprecision(2)
            << mt   << " W\n"
            << "  MAE            : " << mae  << " W\n"
            << "  RMSE           : " << rmse << " W\n"
            << "  R^2            : " << std::setprecision(4) << r2   << "\n"
            << "=========================================================\n";
    }

    std::string   output_path_; double ts_; int debug_every_; bool debug_verbose_;
    int           debug_model_;
    const ARXRLSPredictor* pred_ptr_;
    std::ofstream out_;
    std::size_t   n_=0, total_ticks_=0, sample_idx_=0;
    double        sum_abs_=0, sum_sq_=0, sum_truth_=0, sum_t2_=0;
    double        last_truth_=-1e300, last_pred_=-1e300;
};

// =============================================================================
// CLI
// =============================================================================

struct Args
{
    // Data
    std::string csv_path    = "models/rf/rf_artifacts/test_set.csv";
    std::string output_csv  = "arx_predictions.csv";
    double      period_sec  = 600.0;
    int         max_samples = -1;

    // ARX-RLS hyperparameters
    int    na        = 2;
    int    nb        = 1;
    double lambda    = 0.99;
    double delta     = 1e4;

    // Theta persistence
    std::string theta_load = "";
    std::string theta_save = "";

    // Debug — console
    int  debug_every   = 0;
    bool debug_verbose = false;
    int  debug_model   = 0;    // print theta table every N samples
    int  log_every     = 0;    // ARX internal per-update console log

    // Debug — files
    std::string theta_log  = "";  // theta_log.csv path
    int  theta_log_every   = 50;  // snapshot interval (updates)
    std::string conv_log   = "";  // convergence_log.csv path
    int  mae_window        = 100; // windowed MAE window
};

static void print_help(const char* prog)
{
    std::cout
        << "usage: " << prog << " [options]\n\n"
        << "Data:\n"
        << "  --csv PATH            test set CSV\n"
        << "  --output PATH         predictions CSV (def: arx_predictions.csv)\n"
        << "  --period SEC          TDF period in seconds (def: 600)\n"
        << "  --max-samples N       cap # of rows (def: all)\n\n"
        << "ARX-RLS hyperparameters:\n"
        << "  --na N                AR order: # past y values used (def: 2)\n"
        << "  --nb N                exogenous order: # past feature steps (def: 1)\n"
        << "  --lambda F            forgetting factor in (0,1] (def: 0.99)\n"
        << "  --delta F             initial P = delta*I (def: 1e4)\n\n"
        << "Theta persistence:\n"
        << "  --theta-load PATH     warm-start from a saved theta file\n"
        << "  --theta-save PATH     save final theta at end of run\n\n"
        << "Console debug:\n"
        << "  --debug-every N       Sink: print trace every N logged samples\n"
        << "  --debug-verbose       Sink: print every TDF tick\n"
        << "  --debug-model N       print labelled theta table every N samples\n"
        << "  --log-every N         ARX: per-update console log (e, |k|, MAE)\n\n"
        << "File debug:\n"
        << "  --theta-log PATH      write theta snapshots to PATH\n"
        << "  --theta-log-every N   snapshot interval in updates (def: 50)\n"
        << "  --conv-log PATH       write per-update convergence metrics to PATH\n"
        << "  --mae-window N        windowed MAE window width in samples (def: 100)\n\n"
        << "  -h, --help\n";
}

static Args parse_cli(int argc, char* argv[])
{
    Args a;
    auto need = [&](int i) -> std::string {
        if (i+1 >= argc) { print_help(argv[0]); std::exit(1); }
        return argv[i+1];
    };
    for (int i = 1; i < argc; ++i)
    {
        std::string k = argv[i];
        if      (k=="--csv")             { a.csv_path        = need(i); ++i; }
        else if (k=="--output")          { a.output_csv       = need(i); ++i; }
        else if (k=="--period")          { a.period_sec       = std::stod(need(i)); ++i; }
        else if (k=="--max-samples")     { a.max_samples      = std::stoi(need(i)); ++i; }
        else if (k=="--na")              { a.na               = std::stoi(need(i)); ++i; }
        else if (k=="--nb")              { a.nb               = std::stoi(need(i)); ++i; }
        else if (k=="--lambda")          { a.lambda           = std::stod(need(i)); ++i; }
        else if (k=="--delta")           { a.delta            = std::stod(need(i)); ++i; }
        else if (k=="--theta-load")      { a.theta_load       = need(i); ++i; }
        else if (k=="--theta-save")      { a.theta_save       = need(i); ++i; }
        else if (k=="--debug-every")     { a.debug_every      = std::stoi(need(i)); ++i; }
        else if (k=="--debug-verbose")   { a.debug_verbose    = true; }
        else if (k=="--debug-model")     { a.debug_model      = std::stoi(need(i)); ++i; }
        else if (k=="--log-every")       { a.log_every        = std::stoi(need(i)); ++i; }
        else if (k=="--theta-log")       { a.theta_log        = need(i); ++i; }
        else if (k=="--theta-log-every") { a.theta_log_every  = std::stoi(need(i)); ++i; }
        else if (k=="--conv-log")        { a.conv_log         = need(i); ++i; }
        else if (k=="--mae-window")      { a.mae_window       = std::stoi(need(i)); ++i; }
        else if (k=="-h"||k=="--help")   { print_help(argv[0]); std::exit(0); }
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
              << "      ARX-RLS Online Learning  +  SystemC-AMS\n"
              << "=========================================================\n"
              << "  CSV         : " << args.csv_path   << "\n"
              << "  output      : " << args.output_csv << "\n"
              << "  period      : " << args.period_sec << " s\n"
              << "  na="     << args.na
              << "  nb="     << args.nb
              << "  lambda=" << args.lambda
              << "  delta="  << args.delta << "\n";
    if (!args.theta_log.empty())
        std::cout << "  theta-log   : " << args.theta_log
                  << "  (every " << args.theta_log_every << " updates)\n";
    if (!args.conv_log.empty())
        std::cout << "  conv-log    : " << args.conv_log << "\n";

    // ── 1. Load CSV ───────────────────────────────────────────────────────
    std::vector<TestSample> samples;
    try {
        samples = CSVLoader::load(args.csv_path, kFeatureCols, kTargetCol);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n"; return 1;
    }
    if (samples.empty()) { std::cerr << "FATAL: no rows\n"; return 1; }
    if (args.max_samples > 0 &&
        static_cast<int>(samples.size()) > args.max_samples)
        samples.resize(static_cast<std::size_t>(args.max_samples));
    std::cout << "[main] " << samples.size() << " samples loaded\n";

    // ── 2. Build ARX-RLS predictor ────────────────────────────────────────
    ARXRLSPredictor::Config pcfg;
    pcfg.n_features          = static_cast<int>(rfsim::kNumFeatures);
    pcfg.na                  = args.na;
    pcfg.nb                  = args.nb;
    pcfg.lambda              = args.lambda;
    pcfg.delta               = args.delta;
    pcfg.theta_init_path     = args.theta_load;
    pcfg.theta_save_path     = args.theta_save;
    pcfg.feature_names       = kFeatureCols;   // ← enables labelled theta table
    pcfg.log_every           = args.log_every;
    pcfg.theta_log_path      = args.theta_log;
    pcfg.theta_log_every     = args.theta_log_every;
    pcfg.convergence_log_path = args.conv_log;
    pcfg.mae_window          = args.mae_window;

    std::unique_ptr<ARXRLSPredictor> predictor;
    try {
        predictor = std::make_unique<ARXRLSPredictor>(pcfg);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n"; return 1;
    }

    // Keep a raw pointer for the Sink (predictor is moved into the estimator)
    const ARXRLSPredictor* pred_raw = predictor.get();

    // ── 3. Instantiate TDF modules ────────────────────────────────────────
    AMS_DataSource    source   ("source",  std::move(samples), args.period_sec);
    ARX_Estimator_TDF estimator("arx_est", std::move(predictor), args.period_sec);
    Sink_TDF          sink     ("sink",
                                 args.output_csv, args.period_sec,
                                 args.debug_every, args.debug_verbose,
                                 args.debug_model, pred_raw);

    // ── 4. Wire signals ───────────────────────────────────────────────────
    sca_tdf::sca_signal<rfsim::FeatureVector> sig_features;
    sca_tdf::sca_signal<double>               sig_src_truth;
    sca_tdf::sca_signal<bool>                 sig_src_valid;

    source.features_out    (sig_features);
    source.ground_truth_out(sig_src_truth);
    source.valid_out       (sig_src_valid);

    estimator.features_in    (sig_features);
    estimator.ground_truth_in(sig_src_truth);
    estimator.valid_in       (sig_src_valid);

    sca_tdf::sca_signal<double> sig_pred, sig_truth, sig_err;
    sca_tdf::sca_signal<bool>   sig_ready;

    estimator.prediction_out  (sig_pred);
    estimator.ground_truth_out(sig_truth);
    estimator.abs_error_out   (sig_err);
    estimator.ready_out       (sig_ready);

    sink.prediction_in  (sig_pred);
    sink.ground_truth_in(sig_truth);
    sink.abs_error_in   (sig_err);
    sink.ready_in       (sig_ready);

    // ── 5. Run ────────────────────────────────────────────────────────────
    std::cout << "[main] starting simulation\n";
    sc_core::sc_start();
    std::cout << "[main] simulation finished at "
              << sc_core::sc_time_stamp() << "\n";

    // ── 6. Final diagnostics ──────────────────────────────────────────────
    const auto* p = estimator.predictor();
    if (p)
    {
        p->print_theta("FINAL");
        p->print_convergence_stats();
    }

    return 0;
}