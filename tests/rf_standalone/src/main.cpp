/******************************************************************************
 * @file    main.cpp
 * @brief   sc_main + DataSource and Sink TDF modules.
 *
 * Topology
 * --------
 *
 *      [DataSource_TDF] ----features---->   [RF_Estimator_TDF] ----prediction--> [Sink_TDF]
 *                       ----ground_truth-->                    ----abs_error--->
 *                                                              ----ready------->
 *
 * DataSource_TDF
 *   - Owns the in-memory vector of TestSample (loaded from CSV before sc_start)
 *   - On each TDF tick, drives the next sample on (features, ground_truth)
 *   - When the dataset is exhausted, calls sc_stop()
 *
 * Sink_TDF
 *   - Logs (t, predicted, actual, abs_error) to a CSV
 *   - Accumulates running statistics (sum_abs, sum_sq, min, max)
 *   - On simulation end, prints MAE / RMSE / R² / sample count
 *
 * The Estimator is the existing RF_Estimator_TDF (separate header).
 *****************************************************************************/

// CRITICAL: this header defines operator<< for std::vector<double> and MUST
// come before <systemc-ams.h>. See include/vector_ostream_fix.h for details.
#include "vector_ostream.h"

#include "csv_loader.h"
#include "onnx_rf_predictor.h"
#include "rf_estimator_tdf.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

// =============================================================================
// FEATURE_COLS — must match train_rf.py exactly. Order = order of values fed
// into the ONNX model.
// =============================================================================
static const std::vector<std::string> kFeatureCols = {
    "temp_outdoor", "humidity", "wind_speed", "solar_rad", "rainfall",
    "zone2_power", "zone3_power",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
};
static const std::string kTargetCol = "zone1_power";

// =============================================================================
// DataSource_TDF — drives features + ground truth from a CSV-loaded vector
// =============================================================================

SCA_TDF_MODULE(DataSource_TDF)
{
public:
    sca_tdf::sca_out<std::vector<double>> features_out;
    sca_tdf::sca_out<double>              ground_truth_out;

    DataSource_TDF(sc_core::sc_module_name name,
                   std::vector<TestSample> samples,
                   double timestep_seconds)
      : sca_module(name),
        samples_(std::move(samples)),
        ts_(timestep_seconds)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[DataSource] " << samples_.size()
                  << " samples queued (timestep=" << ts_ << "s)\n";
    }

    void processing() override
    {
        if (idx_ >= samples_.size())
        {
            // Drive one last innocuous value before stopping so the
            // downstream port has a defined sample for this tick.
            features_out    .write(std::vector<double>(kFeatureCols.size(), 0.0));
            ground_truth_out.write(0.0);
            sc_core::sc_stop();
            return;
        }
        const auto& s = samples_[idx_++];
        features_out    .write(s.features);
        ground_truth_out.write(s.ground_truth);
    }

private:
    std::vector<TestSample> samples_;
    double                  ts_;
    size_t                  idx_ = 0;
};

// =============================================================================
// Sink_TDF — logs to CSV and computes running stats
// =============================================================================

SCA_TDF_MODULE(Sink_TDF)
{
public:
    sca_tdf::sca_in<double> prediction_in;
    sca_tdf::sca_in<double> abs_error_in;
    sca_tdf::sca_in<double> ground_truth_in;
    sca_tdf::sca_in<bool>   ready_in;

    Sink_TDF(sc_core::sc_module_name name,
             const std::string& output_csv,
             double timestep_seconds)
      : sca_module(name),
        output_path_(output_csv),
        ts_(timestep_seconds)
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
        out_ << "t_sec,predicted_W,actual_W,abs_error_W\n";
        std::cout << "[Sink] writing -> " << output_path_ << "\n";
    }

    void processing() override
    {
        const double pred  = prediction_in.read();
        const double err   = abs_error_in.read();
        const double truth = ground_truth_in.read();
        const bool   ready = ready_in.read();

        // Use simulation time as t.
        const double t = get_time().to_seconds();

        if (ready)
        {
            // Skip the "drained" trailing sample produced by the source
            // when idx_ is already past the end. We detect it by truth==0
            // AND prediction roughly matching (rare in the real dataset
            // since zone1_power is always ~kW). A cleaner solution would
            // be a 'valid' bit on the data path; the heuristic is OK here.
            if (!(truth == 0.0 && pred == last_pred_drain_))
            {
                ++n_;
                sum_abs_  += err;
                sum_sq_   += err * err;
                sum_truth_+= truth;
                sum_t2_   += truth * truth;

                if (out_.is_open())
                    out_ << std::fixed << std::setprecision(2)
                         << t << "," << pred << "," << truth << "," << err << "\n";
            }
            last_pred_drain_ = pred;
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
        // R² = 1 - SS_res / SS_tot; SS_res = sum_sq_ (errors squared);
        // SS_tot = sum_t2_ - n*mean^2
        const double ss_tot = sum_t2_ - n_ * mean_truth * mean_truth;
        const double r2     = (ss_tot > 0.0) ? (1.0 - sum_sq_ / ss_tot) : 0.0;

        std::cout << "\n=========================================================\n"
                  << "                  SIMULATION SUMMARY\n"
                  << "=========================================================\n"
                  << "  samples            : " << n_                  << "\n"
                  << "  mean ground truth  : " << mean_truth << " W\n"
                  << "  MAE                : " << mae        << " W\n"
                  << "  RMSE               : " << rmse       << " W\n"
                  << "  R^2                : " << r2                  << "\n"
                  << "=========================================================\n";
    }

    std::string  output_path_;
    double       ts_;
    std::ofstream out_;

    size_t  n_ = 0;
    double  sum_abs_   = 0.0;
    double  sum_sq_    = 0.0;
    double  sum_truth_ = 0.0;
    double  sum_t2_    = 0.0;
    double  last_pred_drain_ = -1e300;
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
    double      period_sec      = 600.0;     // 10 min
    int         max_samples     = -1;        // -1 = all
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
        << "  --period SEC             TDF tick period seconds (def: 600)\n"
        << "  --max-samples N          cap the # of samples (def: all)\n"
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
        if (i + 1 >= argc)
        { print_help(argv[0]); std::exit(1); }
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
              << "          RF ONNX  +  SystemC-AMS  testbench\n"
              << "=========================================================\n"
              << "  CSV         : " << args.csv_path       << "\n"
              << "  ONNX        : " << args.onnx_path      << "\n"
              << "  norm mean   : " << args.norm_mean_path << "\n"
              << "  norm std    : " << args.norm_std_path  << "\n"
              << "  output csv  : " << args.output_csv     << "\n"
              << "  period [s]  : " << args.period_sec     << "\n";

    // ---------- 1. load CSV --------------------------------------------------
    std::vector<TestSample> samples;
    try
    {
        samples = CSVLoader::load(args.csv_path, kFeatureCols, kTargetCol);
    }
    catch (const std::exception& e)
    {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
    if (samples.empty()) { std::cerr << "FATAL: no rows\n"; return 1; }

    if (args.max_samples > 0 &&
        static_cast<int>(samples.size()) > args.max_samples)
    {
        samples.resize(static_cast<size_t>(args.max_samples));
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
    try
    {
        predictor = std::make_unique<ONNXRFPredictor>(pcfg);
    }
    catch (const std::exception& e)
    {
        std::cerr << "FATAL: predictor init failed — " << e.what() << "\n";
        return 1;
    }

    // ---------- 3. instantiate TDF modules ----------------------------------
    DataSource_TDF   source ("source",   std::move(samples), args.period_sec);
    RF_Estimator_TDF estimator("rf_est", std::move(predictor), args.period_sec);
    Sink_TDF         sink   ("sink",     args.output_csv, args.period_sec);

    // ---------- 4. wire up the signals --------------------------------------
    sca_tdf::sca_signal<std::vector<double>> sig_features;
    sca_tdf::sca_signal<double>              sig_truth;
    sca_tdf::sca_signal<double>              sig_pred;
    sca_tdf::sca_signal<double>              sig_err;
    sca_tdf::sca_signal<bool>                sig_ready;

    source.features_out    (sig_features);
    source.ground_truth_out(sig_truth);

    estimator.features_in    (sig_features);
    estimator.ground_truth_in(sig_truth);
    estimator.prediction_out (sig_pred);
    estimator.abs_error_out  (sig_err);
    estimator.ready_out      (sig_ready);

    sink.prediction_in  (sig_pred);
    sink.abs_error_in   (sig_err);
    sink.ground_truth_in(sig_truth);
    sink.ready_in       (sig_ready);

    // ---------- 5. run -------------------------------------------------------
    std::cout << "[main] starting simulation\n";
    sc_core::sc_start();   // runs until DataSource_TDF calls sc_stop()
    std::cout << "[main] simulation finished at "
              << sc_core::sc_time_stamp() << "\n";

    return 0;
}