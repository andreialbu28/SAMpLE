#ifndef ONLINE_CONFIG_H
#define ONLINE_CONFIG_H

#include <fstream>
#include <sstream>
#include <string>
#include <stdexcept>

struct ForecastCfg {
    bool        enabled       = false;
    int         horizon_steps = 0;
    int         weekly_lag    = 1008;
    std::string feature_mode  = "seasonal_replay"; // | "hold_last"
};

struct OnlineCfg {
    std::string input_csv;
    std::string output_csv   = "build/online_results.csv";
    std::string target_col   = "zone1_power";
    double      timestep_sec = 600.0;
    ForecastCfg forecast;
};

// Minimal key-scan parser: keys are unique across the file, so we look up
// each by name. Sufficient for this flat+1-nested schema (no full JSON parser).
class OnlineConfigLoader {
public:
    static OnlineCfg load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open config: " + path);
        std::stringstream ss; ss << f.rdbuf();
        const std::string s = ss.str();

        OnlineCfg c;
        find_str (s, "input_csv",     c.input_csv);
        find_str (s, "output_csv",    c.output_csv);
        find_str (s, "target_col",    c.target_col);
        find_num (s, "timestep_sec",  c.timestep_sec);

        find_bool(s, "enabled",       c.forecast.enabled);
        int hs = c.forecast.horizon_steps, wl = c.forecast.weekly_lag;
        find_int (s, "horizon_steps", hs);  c.forecast.horizon_steps = hs;
        find_int (s, "weekly_lag",    wl);  c.forecast.weekly_lag    = wl;
        find_str (s, "feature_mode",  c.forecast.feature_mode);
        return c;
    }

private:
    static long key_pos(const std::string& s, const std::string& k) {
        const std::string q = "\"" + k + "\"";
        const auto p = s.find(q);
        return (p == std::string::npos) ? -1 : static_cast<long>(p + q.size());
    }
    static void find_str(const std::string& s, const std::string& k, std::string& out) {
        long p = key_pos(s, k); if (p < 0) return;
        auto c = s.find(':', p); auto a = s.find('"', c + 1);
        if (a == std::string::npos) return;
        auto b = s.find('"', a + 1); out = s.substr(a + 1, b - a - 1);
    }
    static void find_num(const std::string& s, const std::string& k, double& out) {
        long p = key_pos(s, k); if (p < 0) return;
        auto c = s.find(':', p); out = std::strtod(s.c_str() + c + 1, nullptr);
    }
    static void find_int(const std::string& s, const std::string& k, int& out) {
        double d = out; find_num(s, k, d); out = static_cast<int>(d);
    }
    static void find_bool(const std::string& s, const std::string& k, bool& out) {
        long p = key_pos(s, k); if (p < 0) return;
        auto c = s.find(':', p); auto t = s.find("true",  c);
        auto fl = s.find("false", c);
        out = (t != std::string::npos && (fl == std::string::npos || t < fl));
    }
};

#endif // ONLINE_CONFIG_H