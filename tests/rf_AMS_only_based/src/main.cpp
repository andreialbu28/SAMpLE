/******************************************************************************
 * @file    main.cpp
 * @brief   sc_main wiring AMS_DataSource -> RF_Estimator_TDF -> Sink_TDF.
 *
 * Topology (pure SystemC-AMS, no TLM)
 * -----------------------------------
 *
 *      [AMS_DataSource]    sca_out<FeatureVector> features
 *                          sca_out<double>        ground_truth
 *                          sca_out<bool>          valid
 *           |
 *           v
 *      [RF_Estimator_TDF]  ONNX inference per tick
 *                          sca_out<double>        prediction
 *                          sca_out<double>        ground_truth (pass-through)
 *                          sca_out<double>        abs_error
 *                          sca_out<bool>          ready
 *           |
 *           v
 *      [Sink_TDF]          logs CSV, prints MAE / RMSE / R^2
 *
 * Timing
 * ------
 * The whole pipeline is one TDF cluster running at a single period
 * (--period, default 600 s, mimicking the 10-min Tetuan sampling rate).
 * Every module ticks once per period; one tick == one sample.
 *
 * Debug flags
 * -----------
 * --debug-every N   print a one-line trace every N logged samples.
 * --debug-verbose   print EVERY tick (including pre-data ones).
 *****************************************************************************/

#include "ams_data_source.h"
#include "csv_loader.h"
#include "feature_vector.h"
#include "onnx_rf_predictor.h"
#include "rf_estimator_tdf.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// =============================================================================
// FEATURE_COLS — must match train_rf.py exactly.
// =============================================================================
static const std::vector<std::string> kFeatureCols = {
    "temp_outdoor",
    "humidity",
    "wind_speed",
    "solar_rad",
    "rainfall",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
};
static_assert(rfsim::kNumFeatures == 11,
    "kNumFeatures must match the FEATURE_COLS list above and train_rf.py");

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
             const std::string&      output_csv,
             double                  timestep_seconds,
             int                     debug_every   = 0,
             bool                    debug_verbose = false)
      : sca_module(name),
        prediction_in  ("prediction_in"),
        ground_truth_in("ground_truth_in"),
        abs_error_in   ("abs_error_in"),
        ready_in       ("ready_in"),
        output_path_(output_csv),
        ts_(timestep_seconds),
        debug_every_(debug_every),
        debug_verbose_(debug_verbose)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        out_.open(output_path_);
        if (!out_.is_open())
        {
            std::cerr << "[Sink] cannot open " << output_path_ << "\n";
            return;
        }
        out_ << "t_sec,tdf_tick,sample_idx,"
             << "predicted_W,actual_W,abs_error_W,"
             << "tick_type\n";
        std::cout << "[Sink] writing -> " << output_path_ << "\n";

        if (debug_verbose_)
            std::cout << "[Sink] verbose debug ON — printing every TDF tick\n";
        else if (debug_every_ > 0)
            std::cout << "[Sink] debug every " << debug_every_ << " logged samples\n";
    }

    void processing() override
    {
        const double pred  = prediction_in   .read();
        const double truth = ground_truth_in .read();
        const double err   = abs_error_in    .read();
        const bool   ready = ready_in        .read();

        const double t        = get_time().to_seconds();
        const bool   repeated = (truth == last_logged_truth_ &&
                                 pred  == last_logged_pred_);

        // "pre-data"  : no valid sample on this tick (ready==false)
        // "repeated"  : same prediction/truth as the previous logged one
        // "new"       : fresh prediction
        const char* tick_type =
            !ready    ? "pre-data" :
            repeated  ? "repeated" : "new";

        ++total_ticks_;

        if (debug_verbose_)
        {
            std::cout << std::fixed << std::setprecision(1)
                      << "[Sink|tick " << std::setw(6) << total_ticks_
                      << "  t=" << std::setw(10) << t << " s"
                      << "  type=" << std::setw(9) << std::left << tick_type
                      << std::right
                      << "]  pred=" << std::setw(9) << std::setprecision(1) << pred
                      << " W  truth=" << std::setw(9) << truth
                      << " W  err=" << std::setw(8) << err << " W"
                      << "  ready=" << (ready ? "Y" : "N")
                      << "\n";
        }

        if (out_.is_open())
            out_ << std::fixed << std::setprecision(2)
                 << t              << ","
                 << total_ticks_   << ","
                 << sample_idx_    << ","
                 << pred           << ","
                 << truth          << ","
                 << err            << ","
                 << tick_type      << "\n";

        if (!ready || repeated) return;

        ++sample_idx_;
        ++n_;
        sum_abs_   += err;
        sum_sq_    += err * err;
        sum_truth_ += truth;
        sum_t2_    += truth * truth;

        last_logged_truth_ = truth;
        last_logged_pred_  = pred;

        if (debug_every_ > 0 && (n_ % static_cast<std::size_t>(debug_every_) == 0))
        {
            const double running_mae = sum_abs_ / n_;
            std::cout << std::fixed << std::setprecision(1)
                      << "[Sink|sample " << std::setw(6) << n_
                      << "  t=" << std::setw(10) << t << " s"
                      << "  tick=" << std::setw(6) << total_ticks_
                      << "]  pred=" << std::setw(9) << pred
                      << " W  truth=" << std::setw(9) << truth
                      << " W  err=" << std::setw(8) << err
                      << " W  running_MAE=" << std::setw(8) << running_mae << " W"
                      << "\n";
        }
    }

    ~Sink_TDF() override
    {
        if (out_.is_open()) out_.close();
        print_summary();
    }

private:
    void print_summary() const
    {
        if (n_ == 0)
        {
            std::cout << "[Sink] no samples logged\n";
            return;
        }
        const double mean_truth = sum_truth_ / n_;
        const double mae        = sum_abs_   / n_;
        const double rmse       = std::sqrt(sum_sq_ / n_);
        const double ss_tot     = sum_t2_ - n_ * mean_truth * mean_truth;
        const double r2         = (ss_tot > 0.0) ? (1.0 - sum_sq_ / ss_tot) : 0.0;

        const std::size_t skipped = total_ticks_ - n_;

        std::cout << "\n=========================================================\n"
                  << "                  SIMULATION SUMMARY\n"
                  << "=========================================================\n"
                  << "  TDF ticks total    : " << total_ticks_           << "\n"
                  << "  unique samples     : " << n_                     << "\n"
                  << "  skipped ticks      : " << skipped
                  << " (pre-data + repeated)\n"
                  << "  ticks/sample ratio : "
                  << std::fixed << std::setprecision(3)
                  << (n_ > 0 ? static_cast<double>(total_ticks_) / n_ : 0.0) << "\n"
                  << "---------------------------------------------------------\n"
                  << "  mean ground truth  : " << mean_truth << " W\n"
                  << "  MAE                : " << mae        << " W\n"
                  << "  RMSE               : " << rmse       << " W\n"
                  << "  R^2                : " << r2                     << "\n"
                  << "=========================================================\n";
    }

    // config
    std::string   output_path_;
    double        ts_;
    int           debug_every_;
    bool          debug_verbose_;

    // file
    std::ofstream out_;

    // stats
    std::size_t n_           = 0;
    std::size_t total_ticks_ = 0;
    std::size_t sample_idx_  = 0;
    double      sum_abs_     = 0.0;
    double      sum_sq_      = 0.0;
    double      sum_truth_   = 0.0;
    double      sum_t2_      = 0.0;

    double      last_logged_truth_ = -1e300;
    double      last_logged_pred_  = -1e300;
};

// =============================================================================
// CLI
// =============================================================================

struct Args
{
    std::string csv_path        = "rf_artifacts/test_set.csv";
    std::string onnx_path       = "rf_artifacts/rf_model.onnx";
    std::string norm_mean_path  = "rf_artifacts/rf_norm_mean.txt";
    std::string norm_std_path   = "rf_artifacts/rf_norm_std.txt";
    std::string target_mean_f   = "rf_artifacts/rf_target_mean.txt";
    std::string target_std_f    = "rf_artifacts/rf_target_std.txt";
    std::string output_csv      = "predictions.csv";
    double      period_sec      = 600.0;   // single TDF period
    int         max_samples     = -1;
    int         debug_every     = 0;       // 0 = off
    bool        debug_verbose   = false;
};

static void print_help(const char* progname)
{
    std::cout
        << "usage: " << progname << " [options]\n"
        << "  --csv PATH               test set CSV (def: rf_artifacts/test_set.csv)\n"
        << "  --onnx PATH              ONNX model  (def: rf_artifacts/rf_model.onnx)\n"
        << "  --norm-mean PATH         feature scaler means file\n"
        << "  --norm-std  PATH         feature scaler stds  file\n"
        << "  --target-mean-file PATH  target scaler mean   file\n"
        << "  --target-std-file  PATH  target scaler std    file\n"
        << "  --output PATH            predictions CSV out (def: predictions.csv)\n"
        << "  --period SEC             TDF tick period (def 600)\n"
        << "  --max-samples N          cap the # of samples (def: all)\n"
        << "  --debug-every N          print a trace line every N logged samples\n"
        << "  --debug-verbose          print EVERY TDF tick (pre-data/repeated/new)\n"
        << "  -h, --help               this help\n";
}

static double read_scalar_or(const std::string& path, double fallback)
{
    std::ifstream f(path);
    if (!f.is_open()) return fallback;
    double v; f >> v;
    return f ? v : fallback;
}

static Args parse_cli(int argc, char* argv[])
{
    Args a;
    auto need_value = [&](int i) {
        if (i + 1 >= argc) { print_help(argv[0]); std::exit(1); }
        return std::string(argv[i + 1]);
    };
    for (int i = 1; i < argc; ++i)
    {
        std::string k = argv[i];
        if      (k == "--csv")              { a.csv_path       = need_value(i); ++i; }
        else if (k == "--onnx")             { a.onnx_path      = need_value(i); ++i; }
        else if (k == "--norm-mean")        { a.norm_mean_path = need_value(i); ++i; }
        else if (k == "--norm-std")         { a.norm_std_path  = need_value(i); ++i; }
        else if (k == "--target-mean-file") { a.target_mean_f  = need_value(i); ++i; }
        else if (k == "--target-std-file")  { a.target_std_f   = need_value(i); ++i; }
        else if (k == "--output")           { a.output_csv     = need_value(i); ++i; }
        else if (k == "--period")           { a.period_sec     = std::stod(need_value(i)); ++i; }
        else if (k == "--max-samples")      { a.max_samples    = std::stoi(need_value(i)); ++i; }
        else if (k == "--debug-every")      { a.debug_every    = std::stoi(need_value(i)); ++i; }
        else if (k == "--debug-verbose")    { a.debug_verbose  = true; }
        else if (k == "-h" || k == "--help"){ print_help(argv[0]); std::exit(0); }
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
              << "         RF ONNX  +  SystemC-AMS  testbench\n"
              << "=========================================================\n"
              << "  CSV         : " << args.csv_path    << "\n"
              << "  ONNX        : " << args.onnx_path   << "\n"
              << "  output csv  : " << args.output_csv  << "\n"
              << "  period      : " << args.period_sec  << " s\n"
              << "  debug-every : " << args.debug_every << "\n"
              << "  debug-verbose: " << (args.debug_verbose ? "yes" : "no") << "\n";

    // ---------- 1. load CSV --------------------------------------------------
    std::vector<TestSample> samples;
    try {
        samples = CSVLoader::load(args.csv_path, kFeatureCols, kTargetCol);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
    if (samples.empty()) { std::cerr << "FATAL: no rows\n"; return 1; }

    if (args.max_samples > 0 &&
        static_cast<int>(samples.size()) > args.max_samples)
    {
        samples.resize(static_cast<std::size_t>(args.max_samples));
        std::cout << "[main] capped to " << samples.size() << " samples\n";
    }

    // ---------- 2. build predictor ------------------------------------------
    ONNXRFPredictor::Config pcfg;
    pcfg.onnx_path      = args.onnx_path;
    pcfg.norm_mean_path = args.norm_mean_path;
    pcfg.norm_std_path  = args.norm_std_path;
    pcfg.target_mean    = read_scalar_or(args.target_mean_f, 0.0);
    pcfg.target_std     = read_scalar_or(args.target_std_f,  1.0);
    pcfg.n_threads      = 1;

    std::unique_ptr<ONNXRFPredictor> predictor;
    try {
        predictor = std::make_unique<ONNXRFPredictor>(pcfg);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: predictor init failed — " << e.what() << "\n";
        return 1;
    }

    // ---------- 3. instantiate modules --------------------------------------
    AMS_DataSource   source ("source", std::move(samples), args.period_sec);
    RF_Estimator_TDF estimator("rf_est", std::move(predictor), args.period_sec);
    Sink_TDF         sink   ("sink",   args.output_csv,
                                       args.period_sec,
                                       args.debug_every,
                                       args.debug_verbose);

    // ---------- 4. wire up --------------------------------------------------
    // Source -> Estimator
    sca_tdf::sca_signal<rfsim::FeatureVector> sig_features;
    sca_tdf::sca_signal<double>               sig_src_truth;
    sca_tdf::sca_signal<bool>                 sig_src_valid;

    source.features_out    (sig_features);
    source.ground_truth_out(sig_src_truth);
    source.valid_out       (sig_src_valid);

    estimator.features_in    (sig_features);
    estimator.ground_truth_in(sig_src_truth);
    estimator.valid_in       (sig_src_valid);

    // Estimator -> Sink
    sca_tdf::sca_signal<double> sig_pred;
    sca_tdf::sca_signal<double> sig_truth;
    sca_tdf::sca_signal<double> sig_err;
    sca_tdf::sca_signal<bool>   sig_ready;

    estimator.prediction_out  (sig_pred);
    estimator.ground_truth_out(sig_truth);
    estimator.abs_error_out   (sig_err);
    estimator.ready_out       (sig_ready);

    sink.prediction_in  (sig_pred);
    sink.ground_truth_in(sig_truth);
    sink.abs_error_in   (sig_err);
    sink.ready_in       (sig_ready);

    // ---------- 5. run -------------------------------------------------------
    std::cout << "[main] starting simulation\n";
    sc_core::sc_start();
    std::cout << "[main] simulation finished at "
              << sc_core::sc_time_stamp() << "\n";
    std::cout << "[main] estimator processed "
              << estimator.num_received() << " samples\n";

    return 0;
}