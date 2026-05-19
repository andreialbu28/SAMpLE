/******************************************************************************
 * @file    models/rff/main.cpp
 * @brief   sc_main for the RFF-RLS online learning testbench.
 *
 * Pipeline (pure SystemC-AMS TDF, no ONNX, no Python)
 * ─────────────────────────────────────────────────────
 *
 *   [AMS_DataSource]       streams (features, ground_truth, valid) per tick
 *          │
 *          ▼
 *   [RFF_Estimator_TDF]    per tick (online loop):
 *                            1. push(u(t))    slide history + update normaliser
 *                            2. predict()     normalise → RFF → z^T·theta
 *                            3. emit to sink  prediction / error / ready
 *                            4. update(y(t))  RLS in projected space
 *          │
 *          ▼
 *   [Sink_TDF]             logs per-tick CSV, prints final MAE/RMSE/R²
 *
 * Key hyperparameters
 * ───────────────────
 *   --D N          number of random Fourier features (def: 64)
 *   --sigma F      Gaussian kernel bandwidth in normalised units (def: 1.0)
 *   --na N         AR order (def: 2)
 *   --nb N         exogenous lag (def: 1)
 *   --lambda F     RLS forgetting factor (def: 0.99)
 *   --delta F      initial P = delta·I (def: 1e4)
 *   --norm-warmup  normaliser accumulation ticks before RLS starts (def: 10)
 *   --seed         RNG seed for Fourier frequencies (def: 42)
 *
 * Build:   bash build.sh rff
 * Run:     ./build/rff_sim --help
 *****************************************************************************/

#include "ams_data_source.h"
#include "csv_loader.h"
#include "feature_vector.h"
#include "rff_estimator_tdf.h"
#include "rff_rls_predictor.h"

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
// Feature columns — identical to ARX/RF pipelines (no zone2/zone3 leakage)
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
// Sink_TDF  (identical port contract and logic to the ARX sink)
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
             int  debug_every   = 0,
             bool debug_verbose = false,
             const RFFRLSPredictor* pred_ptr = nullptr)
      : sca_module(name),
        prediction_in  ("prediction_in"),
        ground_truth_in("ground_truth_in"),
        abs_error_in   ("abs_error_in"),
        ready_in       ("ready_in"),
        output_path_(output_csv), ts_(ts),
        debug_every_(debug_every), debug_verbose_(debug_verbose),
        pred_ptr_(pred_ptr)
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
        const double pred  = prediction_in   .read();
        const double truth = ground_truth_in .read();
        const double err   = abs_error_in    .read();
        const bool   ready = ready_in        .read();
        const double t     = get_time().to_seconds();
        const bool repeated = (truth == last_truth_ && pred == last_pred_);

        const char* tick_type =
            !ready && total_ticks_ < static_cast<std::size_t>(warmup_guard_) ?
                "warm-up"   :
            !ready ? "post-data" :
            repeated ? "repeated" : "new";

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
        {
            std::cout << std::fixed << std::setprecision(1)
                      << "[Sink|sample " << std::setw(6) << n_
                      << "  t=" << std::setw(10) << t << " s"
                      << "]  pred=" << std::setw(9) << pred
                      << " W  truth=" << std::setw(9) << truth
                      << " W  err=" << std::setw(8) << err
                      << " W  running_MAE="
                      << std::setw(8) << (sum_abs_ / n_) << " W\n";

            // Print convergence stats at each debug milestone
            if (pred_ptr_)
                pred_ptr_->print_convergence_stats();
        }
    }

    ~Sink_TDF() override
    { if (out_.is_open()) out_.close(); print_summary(); }

    // Called by sc_main after construction to set the warmup guard width
    void set_warmup_guard(int w) { warmup_guard_ = w; }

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
            << "      RFF-RLS Online  +  SystemC-AMS  results\n"
            << "=========================================================\n"
            << "  Logged samples : " << n_
            << "  (warm-up ticks excluded)\n"
            << "---------------------------------------------------------\n"
            << "  mean truth     : " << std::fixed << std::setprecision(2)
            << mt   << " W\n"
            << "  MAE            : " << mae  << " W\n"
            << "  RMSE           : " << rmse << " W\n"
            << "  R^2            : " << std::setprecision(4) << r2 << "\n"
            << "=========================================================\n";
    }

    std::string output_path_; double ts_;
    int debug_every_; bool debug_verbose_;
    const RFFRLSPredictor* pred_ptr_;
    std::ofstream out_;
    int warmup_guard_ = 15;  // default; overridden by set_warmup_guard()
    std::size_t n_=0, total_ticks_=0, sample_idx_=0;
    double sum_abs_=0, sum_sq_=0, sum_truth_=0, sum_t2_=0;
    double last_truth_=-1e300, last_pred_=-1e300;
};

// =============================================================================
// CLI
// =============================================================================

struct Args
{
    // Data
    std::string csv_path    = "models/rf/rf_artifacts/test_set.csv";
    std::string output_csv  = "rff_predictions.csv";
    double      period_sec  = 600.0;
    int         max_samples = -1;

    // RFF hyperparameters
    int      D           = 64;
    double   sigma       = 1.0;
    int      na          = 2;
    int      nb          = 1;
    double   lambda      = 0.99;
    double   delta       = 1e4;
    int      norm_warmup = 10;
    uint64_t seed        = 42;

    // Persistence
    std::string theta_load = "";
    std::string theta_save = "";

    // Debug
    int  debug_every   = 0;
    bool debug_verbose = false;
    int  log_every     = 0;
    std::string conv_log = "";
    int  mae_window    = 100;
};

static void print_help(const char* prog)
{
    std::cout
        << "usage: " << prog << " [options]\n\n"
        << "Data:\n"
        << "  --csv PATH          test set CSV (def: models/rf/rf_artifacts/test_set.csv)\n"
        << "  --output PATH       predictions CSV (def: rff_predictions.csv)\n"
        << "  --period SEC        TDF period in seconds (def: 600)\n"
        << "  --max-samples N     cap # of rows (def: all)\n\n"
        << "RFF-RLS hyperparameters:\n"
        << "  --D N               number of random Fourier features (def: 64)\n"
        << "  --sigma F           Gaussian kernel bandwidth, normalised units (def: 1.0)\n"
        << "  --na N              AR order: # past y values (def: 2)\n"
        << "  --nb N              exogenous lag: # past feature steps (def: 1)\n"
        << "  --lambda F          RLS forgetting factor in (0,1] (def: 0.99)\n"
        << "  --delta F           initial P = delta·I_D (def: 1e4)\n"
        << "  --norm-warmup N     normaliser accumulation ticks (def: 10)\n"
        << "  --seed N            RNG seed for Fourier frequencies (def: 42)\n\n"
        << "Persistence:\n"
        << "  --theta-load PATH   warm-start theta from file (D values)\n"
        << "  --theta-save PATH   save final theta to file\n\n"
        << "Debug:\n"
        << "  --debug-every N     print trace + convergence stats every N samples\n"
        << "  --debug-verbose     print every TDF tick\n"
        << "  --log-every N       RFF predictor per-update console log\n"
        << "  --conv-log PATH     write per-update convergence metrics CSV\n"
        << "  --mae-window N      windowed MAE window width (def: 100)\n\n"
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
        if      (k=="--csv")          { a.csv_path    = need(i); ++i; }
        else if (k=="--output")        { a.output_csv  = need(i); ++i; }
        else if (k=="--period")        { a.period_sec  = std::stod(need(i)); ++i; }
        else if (k=="--max-samples")   { a.max_samples = std::stoi(need(i)); ++i; }
        else if (k=="--D")             { a.D           = std::stoi(need(i)); ++i; }
        else if (k=="--sigma")         { a.sigma       = std::stod(need(i)); ++i; }
        else if (k=="--na")            { a.na          = std::stoi(need(i)); ++i; }
        else if (k=="--nb")            { a.nb          = std::stoi(need(i)); ++i; }
        else if (k=="--lambda")        { a.lambda      = std::stod(need(i)); ++i; }
        else if (k=="--delta")         { a.delta       = std::stod(need(i)); ++i; }
        else if (k=="--norm-warmup")   { a.norm_warmup = std::stoi(need(i)); ++i; }
        else if (k=="--seed")          { a.seed        = static_cast<uint64_t>(
                                             std::stoull(need(i))); ++i; }
        else if (k=="--theta-load")    { a.theta_load  = need(i); ++i; }
        else if (k=="--theta-save")    { a.theta_save  = need(i); ++i; }
        else if (k=="--debug-every")   { a.debug_every = std::stoi(need(i)); ++i; }
        else if (k=="--debug-verbose") { a.debug_verbose = true; }
        else if (k=="--log-every")     { a.log_every   = std::stoi(need(i)); ++i; }
        else if (k=="--conv-log")      { a.conv_log    = need(i); ++i; }
        else if (k=="--mae-window")    { a.mae_window  = std::stoi(need(i)); ++i; }
        else if (k=="-h"||k=="--help") { print_help(argv[0]); std::exit(0); }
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
              << "      RFF-RLS Online Learning  +  SystemC-AMS\n"
              << "=========================================================\n"
              << "  CSV         : " << args.csv_path   << "\n"
              << "  output      : " << args.output_csv << "\n"
              << "  period      : " << args.period_sec << " s\n"
              << "  D="      << args.D
              << "  sigma="  << args.sigma
              << "  na="     << args.na
              << "  nb="     << args.nb
              << "  lambda=" << args.lambda
              << "  delta="  << args.delta
              << "  norm_warmup=" << args.norm_warmup
              << "  seed="   << args.seed << "\n";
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

    // ── 2. Build RFF-RLS predictor ────────────────────────────────────────
    RFFRLSPredictor::Config pcfg;
    pcfg.n_features           = static_cast<int>(rfsim::kNumFeatures);
    pcfg.na                   = args.na;
    pcfg.nb                   = args.nb;
    pcfg.D                    = args.D;
    pcfg.sigma                = args.sigma;
    pcfg.lambda               = args.lambda;
    pcfg.delta                = args.delta;
    pcfg.norm_warmup          = args.norm_warmup;
    pcfg.seed                 = args.seed;
    pcfg.theta_save_path      = args.theta_save;
    pcfg.theta_init_path      = args.theta_load;
    pcfg.log_every            = args.log_every;
    pcfg.convergence_log_path = args.conv_log;
    pcfg.mae_window           = args.mae_window;

    std::unique_ptr<RFFRLSPredictor> predictor;
    try {
        predictor = std::make_unique<RFFRLSPredictor>(pcfg);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n"; return 1;
    }

    // Keep a raw pointer for the Sink diagnostic callbacks
    const RFFRLSPredictor* pred_raw = predictor.get();
    const int warmup_total = pred_raw->ticks_pushed() == 0
        ? args.na + args.nb + args.norm_warmup + 1   // best estimate pre-sim
        : 0;

    // ── 3. Instantiate TDF modules ────────────────────────────────────────
    AMS_DataSource  source   ("source",  std::move(samples), args.period_sec);
    RFF_Estimator_TDF estimator("rff_est", std::move(predictor), args.period_sec);
    Sink_TDF        sink     ("sink",
                               args.output_csv, args.period_sec,
                               args.debug_every, args.debug_verbose, pred_raw);
    sink.set_warmup_guard(warmup_total);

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
        p->print_convergence_stats();
        p->print_normaliser_stats();
        std::cout << "[main] RFF-RLS updates : " << p->num_updates() << "\n"
                  << "[main] running MAE     : " << p->running_mae() << " W\n";
    }

    return 0;
}