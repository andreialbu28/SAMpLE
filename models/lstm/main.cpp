/******************************************************************************
 * @file    models/lstm/main.cpp
 * @brief   sc_main for the LSTM ONNX + SystemC-AMS testbench.
 *
 * All headers come from the shared include/ directory.
 * Build with:  bash build.sh lstm
 *****************************************************************************/

#include "base_predictor.h"
#include "csv_loader.h"
#include "lstm_data_source.h"
#include "lstm_estimator_tdf.h"
#include "lstm_feature_vector.h"
#include "onnx_lstm_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

// Feature columns — must match feature_columns in models/lstm/train_real.py.
static const std::vector<std::string> kFeatureCols = {
    "temp_outdoor", "humidity", "wind_speed", "solar_rad", "rainfall",
    "zone2_power", "zone3_power",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
};
static_assert(lstmsim::kNumFeatures == 11,
    "kNumFeatures must match kFeatureCols and train_real.py");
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
             int debug_every = 0, bool debug_verbose = false)
      : sca_module(name),
        prediction_in("prediction_in"), ground_truth_in("ground_truth_in"),
        abs_error_in("abs_error_in"),   ready_in("ready_in"),
        output_path_(output_csv), ts_(ts),
        debug_every_(debug_every), debug_verbose_(debug_verbose)
    {}

    void set_attributes() override
    { set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC)); }

    void initialize() override
    {
        out_.open(output_path_);
        if (!out_.is_open())
        { std::cerr << "[Sink] cannot open " << output_path_ << "\n"; return; }
        out_ << "t_sec,tdf_tick,sample_idx,predicted_W,actual_W,abs_error_W,tick_type\n";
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

        // warm-up: first 24 ticks (window filling); post-data: source exhausted
        const char* tick_type =
            !ready && total_ticks_ < 24 ? "warm-up"   :
            !ready                      ? "post-data" :
            repeated                    ? "repeated"  : "new";
        ++total_ticks_;

        if (debug_verbose_)
            std::cout << std::fixed << std::setprecision(1)
                      << "[Sink|tick " << std::setw(6) << total_ticks_
                      << "  t=" << std::setw(10) << t << " s"
                      << "  type=" << std::setw(10) << std::left << tick_type
                      << std::right
                      << "]  pred=" << std::setw(9) << pred
                      << " W  truth=" << std::setw(9) << truth
                      << " W  err=" << std::setw(8) << err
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
                      << "]  pred=" << pred << " W  truth=" << truth
                      << " W  err=" << err
                      << " W  running_MAE=" << (sum_abs_ / n_) << " W\n";
    }

    ~Sink_TDF() override { if (out_.is_open()) out_.close(); print_summary(); }

private:
    void print_summary() const
    {
        if (n_ == 0) { std::cout << "[Sink] no samples\n"; return; }
        const double mae  = sum_abs_ / n_;
        const double rmse = std::sqrt(sum_sq_ / n_);
        const double mt   = sum_truth_ / n_;
        const double sst  = sum_t2_ - n_ * mt * mt;
        const double r2   = sst > 0.0 ? 1.0 - (sum_sq_ / sst) : 0.0;
        std::cout << "\n=========================================================\n"
                  << "         LSTM ONNX  +  SystemC-AMS  results\n"
                  << "=========================================================\n"
                  << "  Logged samples  : " << n_ << "  (warm-up excluded)\n"
                  << "  MAE             : " << mae  << " W\n"
                  << "  RMSE            : " << rmse << " W\n"
                  << "  R^2             : " << r2   << "\n"
                  << "=========================================================\n";
    }

    std::string output_path_; double ts_; int debug_every_; bool debug_verbose_;
    std::ofstream out_;
    std::size_t n_=0, total_ticks_=0, sample_idx_=0;
    double sum_abs_=0, sum_sq_=0, sum_truth_=0, sum_t2_=0;
    double last_truth_=-1e300, last_pred_=-1e300;
};

// =============================================================================
// CLI + sc_main
// =============================================================================

struct Args {
    std::string csv_path      = "models/lstm/lstm_artifacts/test_set.csv";
    std::string onnx_path     = "models/lstm/lstm_artifacts/model.onnx";
    std::string norm_mean     = "models/lstm/lstm_artifacts/norm_mean.txt";
    std::string norm_std      = "models/lstm/lstm_artifacts/norm_std.txt";
    std::string target_norm   = "models/lstm/lstm_artifacts/target_norm.txt";
    std::string output_csv    = "lstm_predictions.csv";
    double      period_sec    = 600.0;
    int         max_samples   = -1;
    int         debug_every   = 0;
    bool        debug_verbose = false;
};

static void print_help(const char* prog)
{
    std::cout << "usage: " << prog << " [options]\n"
              << "  --csv PATH         test set CSV\n"
              << "  --onnx PATH        ONNX model\n"
              << "  --norm-mean PATH   feature means\n"
              << "  --norm-std PATH    feature stds\n"
              << "  --target-norm PATH target_norm.txt\n"
              << "  --output PATH      predictions CSV\n"
              << "  --period SEC       TDF period (def 600)\n"
              << "  --max-samples N\n"
              << "  --debug-every N\n"
              << "  --debug-verbose\n";
}

static Args parse_cli(int argc, char* argv[])
{
    Args a;
    auto need = [&](int i) -> std::string {
        if (i+1 >= argc){ print_help(argv[0]); std::exit(1); }
        return argv[i+1];
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if      (k=="--csv")          { a.csv_path    = need(i); ++i; }
        else if (k=="--onnx")         { a.onnx_path   = need(i); ++i; }
        else if (k=="--norm-mean")    { a.norm_mean   = need(i); ++i; }
        else if (k=="--norm-std")     { a.norm_std    = need(i); ++i; }
        else if (k=="--target-norm")  { a.target_norm = need(i); ++i; }
        else if (k=="--output")       { a.output_csv  = need(i); ++i; }
        else if (k=="--period")       { a.period_sec  = std::stod(need(i)); ++i; }
        else if (k=="--max-samples")  { a.max_samples = std::stoi(need(i)); ++i; }
        else if (k=="--debug-every")  { a.debug_every = std::stoi(need(i)); ++i; }
        else if (k=="--debug-verbose"){ a.debug_verbose = true; }
        else if (k=="-h"||k=="--help"){ print_help(argv[0]); std::exit(0); }
        else { std::cerr << "unknown: " << k << "\n"; print_help(argv[0]); std::exit(1); }
    }
    return a;
}

int sc_main(int argc, char* argv[])
{
    const Args args = parse_cli(argc, argv);
    std::cout << "=========================================================\n"
              << "         LSTM ONNX  +  SystemC-AMS  testbench\n"
              << "=========================================================\n";

    std::vector<TestSample> samples;
    try { samples = CSVLoader::load(args.csv_path, kFeatureCols, kTargetCol); }
    catch (const std::exception& e)
    { std::cerr << "FATAL: " << e.what() << "\n"; return 1; }
    if (samples.empty()) { std::cerr << "FATAL: no rows\n"; return 1; }
    if (args.max_samples > 0 &&
        static_cast<int>(samples.size()) > args.max_samples)
        samples.resize(static_cast<std::size_t>(args.max_samples));

    ONNXLSTMPredictor::Config pcfg;
    pcfg.onnx_path        = args.onnx_path;
    pcfg.norm_mean_path   = args.norm_mean;
    pcfg.norm_std_path    = args.norm_std;
    pcfg.target_norm_path = args.target_norm;
    pcfg.seq_len          = 24;
    pcfg.n_features       = static_cast<int>(lstmsim::kNumFeatures);
    pcfg.n_threads        = 1;

    std::unique_ptr<IPredictor> predictor;
    try { predictor = std::make_unique<ONNXLSTMPredictor>(pcfg); }
    catch (const std::exception& e)
    { std::cerr << "FATAL: " << e.what() << "\n"; return 1; }

    LSTM_DataSource    source   ("source",   std::move(samples), args.period_sec);
    LSTM_Estimator_TDF estimator("lstm_est", std::move(predictor), args.period_sec);
    Sink_TDF           sink     ("sink",     args.output_csv, args.period_sec,
                                             args.debug_every, args.debug_verbose);

    sca_tdf::sca_signal<lstmsim::LSTMFeatureVector> sig_features;
    sca_tdf::sca_signal<double>                     sig_src_truth;
    sca_tdf::sca_signal<bool>                       sig_src_valid;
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

    std::cout << "[main] starting simulation\n";
    sc_core::sc_start();
    std::cout << "[main] done — " << estimator.num_predicted()
              << " predictions, " << estimator.ticks_valid()
              << " valid ticks\n";
    return 0;
}