#ifndef SIM_CONFIG_H
#define SIM_CONFIG_H

/******************************************************************************
 * @file    sim_config.h
 * @brief   JSON config loader for the SystemC-AMS ML testbench.
 *
 * Parses a JSON config file with zero external dependencies — uses a
 * minimal hand-written parser that handles the subset of JSON needed:
 *   strings, numbers, booleans, null, flat objects, string arrays.
 * No nested arrays, no nested objects beyond one level deep.
 * For anything more complex, drop in nlohmann/json and replace parse().
 *
 * Schema (all keys optional — missing keys keep their default value):
 *
 * {
 *   "model": {
 *     "type"            : "rf",          // rf | xgb | lstm | ...
 *     "artifacts_dir"   : "./training_output_rf",
 *     "onnx_path"       : "",            // "" → derived from artifacts_dir
 *     "norm_mean_path"  : "",
 *     "norm_std_path"   : "",
 *     "norm_target_path": ""
 *   },
 *   "dataset": {
 *     "csv_path"          : "",          // "" → artifacts_dir/test_set.csv
 *     "target_col"        : "zone1_power",
 *     "feature_names_file": "",          // one name per line
 *     "feature_names"     : []           // inline list (alternative)
 *   },
 *   "simulation": {
 *     "period_sec" : 600.0,
 *     "max_samples": -1,
 *     "output_csv" : "predictions.csv"
 *   },
 *   "validation": {
 *     "error_threshold": 0.0,
 *     "target_min"     : -1e18,
 *     "target_max"     :  1e18
 *   },
 *   "debug": {
 *     "every_n_samples": 0,
 *     "verbose"        : false
 *   }
 * }
 *
 * Precedence (highest to lowest):
 *   CLI flag  >  JSON config  >  SimConfig default
 *
 * CLI flags always win — pass them after --config to override specific keys.
 ******************************************************************************/

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// =============================================================================
// SimConfig — mirrors the JSON schema, all fields have sane defaults
// =============================================================================

struct SimConfig
{
    // [model]
    std::string model_type        = "xgb";
    std::string artifacts_dir     = "/home/albu/FDL2026/01_offline_phase/train_model/Tetuan_Dataset/training_output_xgb";
    std::string onnx_path         = "";   // derived if empty
    std::string norm_mean_path    = "";
    std::string norm_std_path     = "";
    std::string norm_target_path  = "";

    // [dataset]
    std::string              csv_path           = "";
    std::string              target_col         = "zone1_power";
    std::string              feature_names_file = "";
    std::vector<std::string> feature_names      = {};

    // [simulation]
    double      period_sec  = 600.0;
    int         max_samples = -1;
    std::string output_csv  = "predictions.csv";

    // [validation]
    double error_threshold = 0.0;
    double target_min      = -std::numeric_limits<double>::infinity();
    double target_max      =  std::numeric_limits<double>::infinity();

    // [debug]
    int  debug_every   = 0;
    bool debug_verbose = false;

    // ------------------------------------------------------------------
    // Derive empty paths from artifacts_dir + model_type conventions.
    // Called after all overrides have been applied.
    // ------------------------------------------------------------------
    void derive_paths()
    {
        // ONNX filename depends on model type
        const std::string onnx_default =
            model_type == "rf"   ? "rf_model.onnx"   :
            model_type == "xgb"  ? "xgb_model.onnx"  :
            model_type == "lstm" ? "lstm_model.onnx"  :
                                   "model.onnx";

        auto fill = [&](std::string& field, const std::string& filename) {
            if (field.empty())
                field = artifacts_dir + "/" + filename;
        };

        fill(onnx_path,        onnx_default);
        fill(norm_mean_path,   "norm_features_mean.txt");
        fill(norm_std_path,    "norm_features_std.txt");
        fill(norm_target_path, "norm_target_params.txt");
        fill(csv_path,         "test_set.csv");
    }

    // ------------------------------------------------------------------
    // Print a human-readable summary
    // ------------------------------------------------------------------
    void print() const
    {
        std::cout
            << "  model.type          : " << model_type        << "\n"
            << "  artifacts_dir       : " << artifacts_dir     << "\n"
            << "  onnx_path           : " << onnx_path         << "\n"
            << "  norm_mean_path      : " << norm_mean_path    << "\n"
            << "  norm_std_path       : " << norm_std_path     << "\n"
            << "  norm_target_path    : " << norm_target_path  << "\n"
            << "  csv_path            : " << csv_path          << "\n"
            << "  target_col          : " << target_col        << "\n"
            << "  feature_names_file  : "
            << (feature_names_file.empty() ? "(none)" : feature_names_file) << "\n"
            << "  feature_names       : "
            << (feature_names.empty()
                ? "(from file)"
                : "[" + std::to_string(feature_names.size()) + " inline]") << "\n"
            << "  period_sec          : " << period_sec        << "\n"
            << "  max_samples         : "
            << (max_samples < 0 ? "all" : std::to_string(max_samples)) << "\n"
            << "  output_csv          : " << output_csv        << "\n"
            << "  error_threshold     : "
            << (error_threshold > 0.0 ? std::to_string(error_threshold) : "off") << "\n"
            << "  target_min          : "
            << (target_min == -std::numeric_limits<double>::infinity()
                ? "-inf" : std::to_string(target_min)) << "\n"
            << "  target_max          : "
            << (target_max ==  std::numeric_limits<double>::infinity()
                ? "+inf" : std::to_string(target_max)) << "\n"
            << "  debug_every         : "
            << (debug_every > 0 ? std::to_string(debug_every) : "off") << "\n"
            << "  debug_verbose       : " << (debug_verbose ? "yes" : "no") << "\n";
    }
};

// =============================================================================
// Minimal JSON parser — no external dependencies
// =============================================================================

namespace json_detail
{

// Tokeniser state
struct Parser
{
    const std::string& src;
    std::size_t        pos = 0;

    void skip_ws()
    {
        while (pos < src.size() && std::isspace((unsigned char)src[pos]))
            ++pos;
    }

    char peek() const { return pos < src.size() ? src[pos] : '\0'; }
    char next()       { return pos < src.size() ? src[pos++] : '\0'; }

    void expect(char c)
    {
        skip_ws();
        if (peek() != c)
            throw std::runtime_error(
                std::string("JSON: expected '") + c +
                "' at pos " + std::to_string(pos) +
                ", got '" + peek() + "'");
        ++pos;
    }

    std::string parse_string()
    {
        skip_ws();
        expect('"');
        std::string out;
        bool escape = false;
        while (pos < src.size())
        {
            char c = next();
            if (escape) { out += c; escape = false; }
            else if (c == '\\') { escape = true; }
            else if (c == '"') break;
            else out += c;
        }
        return out;
    }

    double parse_number()
    {
        skip_ws();
        std::size_t start = pos;
        if (peek() == '-') ++pos;
        while (pos < src.size() &&
               (std::isdigit((unsigned char)src[pos]) ||
                src[pos] == '.' || src[pos] == 'e' ||
                src[pos] == 'E' || src[pos] == '+' || src[pos] == '-'))
            ++pos;
        return std::stod(src.substr(start, pos - start));
    }

    bool parse_bool()
    {
        skip_ws();
        if (src.substr(pos, 4) == "true")  { pos += 4; return true;  }
        if (src.substr(pos, 5) == "false") { pos += 5; return false; }
        throw std::runtime_error(
            "JSON: expected bool at pos " + std::to_string(pos));
    }

    void parse_null()
    {
        if (src.substr(pos, 4) == "null") { pos += 4; return; }
        throw std::runtime_error(
            "JSON: expected null at pos " + std::to_string(pos));
    }

    std::vector<std::string> parse_string_array()
    {
        std::vector<std::string> out;
        skip_ws(); expect('[');
        skip_ws();
        if (peek() == ']') { ++pos; return out; }
        while (true)
        {
            out.push_back(parse_string());
            skip_ws();
            if (peek() == ']') { ++pos; break; }
            expect(',');
        }
        return out;
    }

    // Parse a flat key:value object; returns map of key → raw value string.
    // Values are stored as trimmed raw JSON text (string/number/bool/null).
    // Nested objects are stored as "{...}" for the caller to re-parse.
    std::map<std::string, std::string> parse_object_raw()
    {
        std::map<std::string, std::string> out;
        skip_ws(); expect('{');
        skip_ws();
        if (peek() == '}') { ++pos; return out; }
        while (true)
        {
            const std::string key = parse_string();
            skip_ws(); expect(':'); skip_ws();

            std::size_t val_start = pos;
            std::string raw;

            if (peek() == '"')
            {
                raw = "\"" + parse_string() + "\"";
            }
            else if (peek() == '[')
            {
                // Capture the array literally
                int depth = 0;
                std::size_t arr_start = pos;
                while (pos < src.size())
                {
                    char c = src[pos++];
                    if (c == '[') ++depth;
                    else if (c == ']') { if (--depth == 0) break; }
                }
                raw = src.substr(arr_start, pos - arr_start);
            }
            else if (peek() == '{')
            {
                // Nested object — capture literally
                int depth = 0;
                std::size_t obj_start = pos;
                while (pos < src.size())
                {
                    char c = src[pos++];
                    if (c == '{') ++depth;
                    else if (c == '}') { if (--depth == 0) break; }
                }
                raw = src.substr(obj_start, pos - obj_start);
            }
            else if (src.substr(pos, 4) == "null")
            {
                parse_null(); raw = "null";
            }
            else if (src.substr(pos, 4) == "true")
            {
                parse_bool(); raw = "true";
            }
            else if (src.substr(pos, 5) == "false")
            {
                parse_bool(); raw = "false";
            }
            else
            {
                // Number
                std::size_t ns = pos;
                parse_number();
                raw = src.substr(ns, pos - ns);
            }

            out[key] = raw;
            skip_ws();
            if (peek() == '}') { ++pos; break; }
            expect(',');
            skip_ws();
        }
        return out;
    }
};

// Helper: extract a string from a raw JSON string token ("value")
inline std::string unquote(const std::string& s)
{
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"')
        return s.substr(1, s.size() - 2);
    return s;
}

// Helper: parse a string array from raw JSON
inline std::vector<std::string> parse_str_array(const std::string& raw)
{
    Parser p{raw};
    return p.parse_string_array();
}

} // namespace json_detail


// =============================================================================
// SimConfigLoader — ties parser to SimConfig fields
// =============================================================================

class SimConfigLoader
{
public:
    /**
     * Load a JSON config file into a SimConfig.
     * Missing keys keep the SimConfig default.
     * Throws std::runtime_error on parse failure or file not found.
     */
    static SimConfig load(const std::string& path)
    {
        std::ifstream f(path);
        if (!f.is_open())
            throw std::runtime_error(
                "SimConfigLoader: cannot open config file: " + path);

        // Strip // and # comments (not standard JSON, but convenient)
        std::ostringstream buf;
        std::string line;
        while (std::getline(f, line))
        {
            const auto comment_pos = line.find("//");
            if (comment_pos != std::string::npos)
                line = line.substr(0, comment_pos);
            buf << line << "\n";
        }
        const std::string src = buf.str();

        SimConfig cfg;
        json_detail::Parser root{src};
        const auto top = root.parse_object_raw();

        // ── [model] ──────────────────────────────────────────────────
        if (top.count("model"))
        {
            json_detail::Parser mp{top.at("model")};
            const auto m = mp.parse_object_raw();

            set_str(m, "type",             cfg.model_type);
            set_str(m, "artifacts_dir",    cfg.artifacts_dir);
            set_str(m, "onnx_path",        cfg.onnx_path);
            set_str(m, "norm_mean_path",   cfg.norm_mean_path);
            set_str(m, "norm_std_path",    cfg.norm_std_path);
            set_str(m, "norm_target_path", cfg.norm_target_path);
        }

        // ── [dataset] ────────────────────────────────────────────────
        if (top.count("dataset"))
        {
            json_detail::Parser dp{top.at("dataset")};
            const auto d = dp.parse_object_raw();

            set_str(d, "csv_path",           cfg.csv_path);
            set_str(d, "target_col",         cfg.target_col);
            set_str(d, "feature_names_file", cfg.feature_names_file);

            if (d.count("feature_names"))
            {
                const auto& raw = d.at("feature_names");
                if (raw != "null" && raw != "[]")
                    cfg.feature_names =
                        json_detail::parse_str_array(raw);
            }
        }

        // ── [simulation] ─────────────────────────────────────────────
        if (top.count("simulation"))
        {
            json_detail::Parser sp{top.at("simulation")};
            const auto s = sp.parse_object_raw();

            set_dbl(s, "period_sec",  cfg.period_sec);
            set_int(s, "max_samples", cfg.max_samples);
            set_str(s, "output_csv",  cfg.output_csv);
        }

        // ── [validation] ─────────────────────────────────────────────
        if (top.count("validation"))
        {
            json_detail::Parser vp{top.at("validation")};
            const auto v = vp.parse_object_raw();

            set_dbl(v, "error_threshold", cfg.error_threshold);
            set_dbl(v, "target_min",      cfg.target_min);
            set_dbl(v, "target_max",      cfg.target_max);
        }

        // ── [debug] ──────────────────────────────────────────────────
        if (top.count("debug"))
        {
            json_detail::Parser dbp{top.at("debug")};
            const auto db = dbp.parse_object_raw();

            set_int (db, "every_n_samples", cfg.debug_every);
            set_bool(db, "verbose",         cfg.debug_verbose);
        }

        return cfg;
    }

private:
    using RawMap = std::map<std::string, std::string>;

    static void set_str(const RawMap& m, const std::string& k, std::string& out)
    {
        auto it = m.find(k);
        if (it == m.end() || it->second == "null") return;
        out = json_detail::unquote(it->second);
    }

    static void set_dbl(const RawMap& m, const std::string& k, double& out)
    {
        auto it = m.find(k);
        if (it == m.end() || it->second == "null") return;
        try { out = std::stod(it->second); }
        catch (...) {
            std::cerr << "[SimConfig] ⚠ cannot parse '" << k
                      << "' as double: " << it->second << "\n";
        }
    }

    static void set_int(const RawMap& m, const std::string& k, int& out)
    {
        auto it = m.find(k);
        if (it == m.end() || it->second == "null") return;
        try { out = std::stoi(it->second); }
        catch (...) {
            std::cerr << "[SimConfig] ⚠ cannot parse '" << k
                      << "' as int: " << it->second << "\n";
        }
    }

    static void set_bool(const RawMap& m, const std::string& k, bool& out)
    {
        auto it = m.find(k);
        if (it == m.end() || it->second == "null") return;
        out = (it->second == "true");
    }
};

#endif // SIM_CONFIG_H