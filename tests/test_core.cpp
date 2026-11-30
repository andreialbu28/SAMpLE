// Unit tests of the SystemC-free core: JSON, Config, RunningMetrics, CsvReader.
#include "check.h"

#include <sample/core/config.h>
#include <sample/core/csv.h>
#include <sample/core/metrics.h>

#include <cstdio>
#include <fstream>

using namespace sample;

static void test_json()
{
    const json::Value v = json::parse(R"({
        // comment
        "a": 1.5, "b": "x\"y", "c": [true, false, null], "d": {"e": -2e3}
    })");
    CHECK_NEAR(v["a"].as_number(), 1.5, 0);
    CHECK(v["b"].as_string() == "x\"y");
    CHECK(v["c"].as_array().size() == 3 && v["c"].as_array()[2].is_null());
    CHECK_NEAR(v["d"]["e"].as_number(), -2000, 0);
    CHECK(v["missing"].is_null());
    CHECK(v.get("missing", 7) == 7);
    CHECK_THROWS(json::parse("{\"a\": }"));
    CHECK_THROWS(json::parse("[1, 2"));
}

static void test_config()
{
    const char* path = "test_core_cfg.json";
    std::ofstream(path) << R"({ "model": { "backend": "onnx", "artifacts_dir": "art" },
                               "dataset": { "csv_path": "/abs/data.csv", "feature_names": ["f1", "f2"] },
                               "simulation": { "period_sec": 600 } })";
    const Config c = Config::load(path, {"model.type=hedge", "model.params.eta=0.5", "debug.verbose=true"});
    CHECK(c.model.backend == "onnx");
    CHECK(c.model.type == "hedge");
    CHECK_NEAR(c.model.params.get("eta", 1.0), 0.5, 0);
    CHECK(c.debug.verbose);
    CHECK(c.model.artifacts_dir == "art");          // relative to "." (config in cwd)
    CHECK(c.dataset.csv_path == "/abs/data.csv");   // absolute paths untouched
    CHECK(c.feature_names().size() == 2);
    CHECK_NEAR(c.simulation.period_sec, 600, 0);
    CHECK(!std::isfinite(c.validation.target_max));
    std::remove(path);

    const Config d = Config::from_json(json::parse(R"({"dataset": {"csv_path": "x.csv"}})"), "/cfg/dir");
    CHECK(d.dataset.csv_path == "/cfg/dir/x.csv");  // relative to the config directory
    CHECK_THROWS(Config::load("does_not_exist.json"));
}

static void test_metrics()
{
    RunningMetrics m;
    const double y[] = {1, 2, 3, 4}, p[] = {1, 2, 4, 3};
    for (int i = 0; i < 4; ++i) m.add(p[i], y[i]);
    CHECK(m.count() == 4);
    CHECK_NEAR(m.mae(), 0.5, 1e-12);
    CHECK_NEAR(m.rmse(), std::sqrt(0.5), 1e-12);
    CHECK_NEAR(m.r2(), 1.0 - 2.0 / 5.0, 1e-12);     // SS_res = 2, SS_tot = 5
}

static void test_csv()
{
    const char* path = "test_core.csv";
    std::ofstream(path) << "t,a,b,y\n0,1,2,3\n1,4,,6\n";
    const std::vector<Sample> rows = CsvReader::load(path, {"b", "a"}, "y");
    CHECK(rows.size() == 2);
    CHECK_NEAR(rows[0].features[0], 2, 0);
    CHECK_NEAR(rows[0].features[1], 1, 0);
    CHECK(std::isnan(rows[1].features[0]));          // empty cell → NaN
    CHECK_NEAR(rows[1].target, 6, 0);
    CHECK_THROWS(CsvReader::load(path, {"zzz"}, "y"));
    std::remove(path);
}

int main()
{
    test_json();
    test_config();
    test_metrics();
    test_csv();
    return TEST_RESULT();
}
