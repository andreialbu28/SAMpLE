/******************************************************************************
 * @file    main.cpp
 * @brief   sc_main — config loading, CLI override, Testbench launch.
 *
 * Precedence (highest → lowest):
 *   CLI flag  >  JSON config  >  SimConfig default
 *
 * Minimal usage (all paths from config):
 *   ./sim --config sim_rf.json
 *
 * Override a single key at runtime:
 *   ./sim --config sim_rf.json --max-samples 200 --debug-every 50
 *
 * No config file (pure CLI, backward compatible):
 *   ./sim --artifacts-dir ./training_output_rf \
 *         --target-col zone1_power \
 *         --feature-names-file ./training_output_rf/feature_names.txt
 ******************************************************************************/

#include "sim_config.h"
#include "testbench.h"

#include <systemc.h>

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

// =============================================================================
// CLI — every key is optional; present flags override the JSON config
// =============================================================================

// Sentinel: a CLI flag was not supplied (different from "" which is a valid value)
static const std::string kNotSet = "\x01__NOT_SET__\x01";

struct CliOverrides
{
    // [model]
    std::string model_type        = kNotSet;
    std::string artifacts_dir     = kNotSet;
    std::string onnx_path         = kNotSet;
    std::string norm_mean_path    = kNotSet;
    std::string norm_std_path     = kNotSet;
    std::string norm_target_path  = kNotSet;

    // [dataset]
    std::string csv_path           = kNotSet;
    std::string target_col         = kNotSet;
    std::string feature_names_file = kNotSet;
    std::string feature_names_str  = kNotSet;  // raw CSV string from CLI

    // [simulation]
    double      period_sec  = std::numeric_limits<double>::quiet_NaN();
    int         max_samples = std::numeric_limits<int>::min();
    std::string output_csv  = kNotSet;

    // [validation]
    double error_threshold = std::numeric_limits<double>::quiet_NaN();
    double target_min      = std::numeric_limits<double>::quiet_NaN();
    double target_max      = std::numeric_limits<double>::quiet_NaN();

    // [debug]
    int  debug_every   = std::numeric_limits<int>::min();
    bool debug_verbose = false;
};

static void print_help(const char* prog)
{
    std::cout
        << "usage: " << prog << " [--config FILE] [overrides]\n\n"
        << "CONFIG\n"
        << "  --config FILE            JSON config file (sim_rf.json, sim_xgb.json, …)\n"
        << "                           All keys have defaults — file is optional.\n\n"
        << "MODEL OVERRIDES\n"
        << "  --model-type TYPE        rf | xgb | lstm\n"
        << "  --artifacts-dir DIR      base dir for all artifact files\n"
        << "  --onnx PATH              ONNX model (overrides artifacts-dir default)\n"
        << "  --norm-mean PATH         norm_features_mean.txt\n"
        << "  --norm-std  PATH         norm_features_std.txt\n"
        << "  --norm-target PATH       norm_target_params.txt\n\n"
        << "DATASET OVERRIDES\n"
        << "  --csv PATH               test set CSV\n"
        << "  --target-col NAME        target column name\n"
        << "  --feature-names-file F   one feature name per line\n"
        << "  --feature-names LIST     comma-separated feature names\n\n"
        << "SIMULATION OVERRIDES\n"
        << "  --period SEC             TDF tick period in seconds\n"
        << "  --max-samples N          cap number of samples (-1 = all)\n"
        << "  --output PATH            predictions CSV\n\n"
        << "VALIDATION OVERRIDES\n"
        << "  --error-threshold X      warn if |error| > X\n"
        << "  --target-min X           warn if prediction < X\n"
        << "  --target-max X           warn if prediction > X\n\n"
        << "DEBUG OVERRIDES\n"
        << "  --debug-every N          running metrics every N samples\n"
        << "  --debug-verbose          print every TDF tick\n\n"
        << "  -h, --help               this help\n\n"
        << "EXAMPLES\n"
        << "  " << prog << " --config sim_rf.json\n"
        << "  " << prog << " --config sim_xgb.json --max-samples 500\n"
        << "  " << prog << " --config sim_rf.json --debug-every 100 --debug-verbose\n"
        << "  " << prog << " --artifacts-dir ./training_output_rf \\\n"
        << "      --target-col zone1_power \\\n"
        << "      --feature-names-file ./training_output_rf/feature_names.txt\n";
}

static std::pair<std::string, CliOverrides> parse_cli(int argc, char* argv[])
{
    std::string  config_path;
    CliOverrides cli;

    auto need = [&](int i) -> std::string {
        if (i + 1 >= argc) { print_help(argv[0]); std::exit(1); }
        return std::string(argv[i + 1]);
    };

    for (int i = 1; i < argc; ++i)
    {
        std::string k = argv[i];

        if      (k == "--config")             { config_path              = need(i); ++i; }
        else if (k == "--model-type")         { cli.model_type           = need(i); ++i; }
        else if (k == "--artifacts-dir")      { cli.artifacts_dir        = need(i); ++i; }
        else if (k == "--onnx")               { cli.onnx_path            = need(i); ++i; }
        else if (k == "--norm-mean")          { cli.norm_mean_path       = need(i); ++i; }
        else if (k == "--norm-std")           { cli.norm_std_path        = need(i); ++i; }
        else if (k == "--norm-target")        { cli.norm_target_path     = need(i); ++i; }
        else if (k == "--csv")                { cli.csv_path             = need(i); ++i; }
        else if (k == "--target-col")         { cli.target_col           = need(i); ++i; }
        else if (k == "--feature-names-file") { cli.feature_names_file   = need(i); ++i; }
        else if (k == "--feature-names")      { cli.feature_names_str    = need(i); ++i; }
        else if (k == "--output")             { cli.output_csv           = need(i); ++i; }
        else if (k == "--period")             { cli.period_sec           = std::stod(need(i)); ++i; }
        else if (k == "--max-samples")        { cli.max_samples          = std::stoi(need(i)); ++i; }
        else if (k == "--error-threshold")    { cli.error_threshold      = std::stod(need(i)); ++i; }
        else if (k == "--target-min")         { cli.target_min           = std::stod(need(i)); ++i; }
        else if (k == "--target-max")         { cli.target_max           = std::stod(need(i)); ++i; }
        else if (k == "--debug-every")        { cli.debug_every          = std::stoi(need(i)); ++i; }
        else if (k == "--debug-verbose")      { cli.debug_verbose        = true; }
        else if (k == "-h" || k == "--help")  { print_help(argv[0]); std::exit(0); }
        else {
            std::cerr << "unknown flag: " << k << "\n";
            print_help(argv[0]); std::exit(1);
        }
    }

    return {config_path, cli};
}

// =============================================================================
// Merge: JSON config + CLI overrides → SimConfig (CLI always wins)
// =============================================================================

static void apply_overrides(const CliOverrides& cli, SimConfig& cfg)
{
    auto ovr_str = [&](const std::string& cli_val, std::string& dst) {
        if (cli_val != kNotSet) dst = cli_val;
    };

    // [model]
    ovr_str(cli.model_type,       cfg.model_type);
    ovr_str(cli.artifacts_dir,    cfg.artifacts_dir);
    ovr_str(cli.onnx_path,        cfg.onnx_path);
    ovr_str(cli.norm_mean_path,   cfg.norm_mean_path);
    ovr_str(cli.norm_std_path,    cfg.norm_std_path);
    ovr_str(cli.norm_target_path, cfg.norm_target_path);

    // [dataset]
    ovr_str(cli.csv_path,           cfg.csv_path);
    ovr_str(cli.target_col,         cfg.target_col);
    ovr_str(cli.feature_names_file, cfg.feature_names_file);

    // Inline feature names from CLI override file-based ones
    if (cli.feature_names_str != kNotSet && !cli.feature_names_str.empty())
    {
        cfg.feature_names.clear();
        cfg.feature_names_file.clear();
        std::istringstream ss(cli.feature_names_str);
        std::string tok;
        while (std::getline(ss, tok, ','))
        {
            while (!tok.empty() && tok.front() == ' ') tok.erase(tok.begin());
            while (!tok.empty() && tok.back()  == ' ') tok.pop_back();
            if (!tok.empty()) cfg.feature_names.push_back(tok);
        }
    }

    // [simulation]
    ovr_str(cli.output_csv, cfg.output_csv);
    if (!std::isnan(cli.period_sec))
        cfg.period_sec  = cli.period_sec;
    if (cli.max_samples != std::numeric_limits<int>::min())
        cfg.max_samples = cli.max_samples;

    // [validation]
    if (!std::isnan(cli.error_threshold)) cfg.error_threshold = cli.error_threshold;
    if (!std::isnan(cli.target_min))      cfg.target_min      = cli.target_min;
    if (!std::isnan(cli.target_max))      cfg.target_max      = cli.target_max;

    // [debug]
    if (cli.debug_every != std::numeric_limits<int>::min())
        cfg.debug_every   = cli.debug_every;
    if (cli.debug_verbose)
        cfg.debug_verbose = true;
}

// =============================================================================
// Resolve feature names from config (file > inline list)
// =============================================================================

static std::vector<std::string> resolve_feature_names(const SimConfig& cfg)
{
    // File takes precedence
    if (!cfg.feature_names_file.empty())
    {
        std::ifstream f(cfg.feature_names_file);
        if (!f.is_open())
            throw std::runtime_error(
                "cannot open feature-names file: " + cfg.feature_names_file);
        std::vector<std::string> out;
        std::string line;
        while (std::getline(f, line))
        {
            while (!line.empty() &&
                   (line.back() == '\r' || line.back() == ' '))
                line.pop_back();
            if (!line.empty()) out.push_back(line);
        }
        return out;
    }

    // Inline list
    if (!cfg.feature_names.empty())
        return cfg.feature_names;

    throw std::runtime_error(
        "no feature names supplied — set dataset.feature_names_file "
        "in the config or pass --feature-names-file / --feature-names");
}

// =============================================================================
// sc_main
// =============================================================================

int sc_main(int argc, char* argv[])
{
    // 1. Parse CLI
    std::pair<std::string, CliOverrides> parse_result = parse_cli(argc, argv);
    std::string  config_path = parse_result.first;
    CliOverrides cli         = parse_result.second;

    // 2. Load JSON config (empty SimConfig if no file given)
    SimConfig cfg;
    if (!config_path.empty())
    {
        try {
            cfg = SimConfigLoader::load(config_path);
            std::cout << "[Config] loaded: " << config_path << "\n";
        } catch (const std::exception& e) {
            std::cerr << "FATAL: " << e.what() << "\n";
            return 1;
        }
    }
    else
    {
        std::cout << "[Config] no --config file — using defaults + CLI flags\n";
    }

    // 3. Apply CLI overrides (CLI always wins)
    apply_overrides(cli, cfg);

    // 4. Derive empty paths from artifacts_dir + model_type
    cfg.derive_paths();

    // 5. Resolve feature names
    std::vector<std::string> feature_names;
    try {
        feature_names = resolve_feature_names(cfg);
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }

    if (feature_names.empty()) {
        std::cerr << "FATAL: feature names list is empty\n";
        return 1;
    }

    // 6. Print final resolved config
    std::cout << "\n=========================================================\n"
              << "     ML ONNX  +  SystemC-AMS  testbench\n"
              << "=========================================================\n";
    cfg.print();
    std::cout << "  feature_names count : " << feature_names.size() << "\n"
              << "=========================================================\n\n";

    // 7. Build TestbenchConfig and run
    mlsim::TestbenchConfig tb_cfg;
    tb_cfg.onnx_path        = cfg.onnx_path;
    tb_cfg.norm_mean_path   = cfg.norm_mean_path;
    tb_cfg.norm_std_path    = cfg.norm_std_path;
    tb_cfg.norm_target_path = cfg.norm_target_path;
    tb_cfg.csv_path         = cfg.csv_path;
    tb_cfg.target_col       = cfg.target_col;
    tb_cfg.feature_names    = std::move(feature_names);
    tb_cfg.output_csv       = cfg.output_csv;
    tb_cfg.period_sec       = cfg.period_sec;
    tb_cfg.max_samples      = cfg.max_samples;
    tb_cfg.error_threshold = std::isnan(cfg.error_threshold) ? 0.0 : cfg.error_threshold;
    tb_cfg.debug_every      = cfg.debug_every;
    tb_cfg.debug_verbose    = cfg.debug_verbose;
    tb_cfg.target_min = std::isnan(cfg.target_min)
                        ? -std::numeric_limits<double>::infinity()
                        :  cfg.target_min;
    tb_cfg.target_max = std::isnan(cfg.target_max)
                        ?  std::numeric_limits<double>::infinity()
                        :  cfg.target_max;

    mlsim::Testbench tb(tb_cfg);
    return tb.run();
}