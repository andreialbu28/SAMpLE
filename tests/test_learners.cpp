// Every built-in online learner, driven through IMLModel on a synthetic
// 10-minute load profile (daily + weekly seasonality, AR(1) dynamics, noise).
#include "check.h"

#include <sample/core/metrics.h>
#include <sample/online/online_backend.h>

#include <random>

using namespace sample;

int main()
{
    const std::vector<std::string> names = {"temp", "hour_sin", "hour_cos", "dow_sin", "dow_cos"};
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 1.0);

    // Required accuracy per learner (R² on the last 4000 of 6000 samples)
    const std::vector<std::pair<std::string, double>> learners = {
        {"nlms_arx", 0.9}, {"ewrls_arx", 0.9}, {"hedge", 0.9}, {"ghmm", 0.9},
        {"ekf_mlp", 0.5},  {"krls_ald", 0.5},  {"gbt", 0.5},   {"gp", 0.5}};

    for (const auto& l : learners) {
        Config cfg;
        cfg.model.type = l.first;
        cfg.simulation.period_sec = 600.0;
        const online::LearnerContext ctx{cfg.model.params, names, 600.0};
        online::OnlineModel model(online::LearnerRegistry::instance().make(l.first, ctx), names.size());
        CHECK(model.supports_training());
        CHECK(model.required_window_size() == 1);

        RunningMetrics m;
        double prev = 30000.0;
        rng.seed(42);
        for (int t = 0; t < 6000; ++t) {
            const double h = 2 * M_PI * (t % 144) / 144.0, d = 2 * M_PI * ((t / 144) % 7) / 7.0;
            const double temp = 20 + 5 * std::sin(h - 1) + noise(rng);
            const double y = 0.6 * prev + 0.4 * (30000 + 6000 * std::sin(h) + 2000 * std::sin(d) +
                                                 150 * temp) + 300 * noise(rng);
            prev = y;
            const Window w{FeatureVector{temp, std::sin(h), std::cos(h), std::sin(d), std::cos(d)}};
            const double pred = model.predict(w);          // before seeing y
            if (model.ready() && t >= 2000) m.add(pred, y);
            model.update(y);
        }
        std::cout << "  " << model.name() << ": R2 = " << m.r2() << " over " << m.count() << " samples\n";
        CHECK(m.count() > 3900);
        CHECK(m.r2() > l.second);
    }
    CHECK_THROWS(online::LearnerRegistry::instance().make(
        "nope", online::LearnerContext{json::Value(), names, 600.0}));
    return TEST_RESULT();
}
