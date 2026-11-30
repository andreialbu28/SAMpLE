/**
 * custom_testbench — embedding sample::MLModule in your own SystemC-AMS design.
 *
 *   [Sensor] ──features──▶ [MLModule] ──prediction, ready──▶ [PowerManager]
 *      └──────── measured power (ground truth) ──▶ ┘
 *
 * The sensor produces a synthetic daily load profile (10-minute samples) and
 * its features (outdoor temperature + time-of-day encoding). An EW-RLS-ARX
 * learner is trained online during the simulation; a user-defined
 * PowerManager consumes the prediction to choose a power mode.
 *
 * Swap the model by editing the JSON below, e.g.
 *   "model": { "backend": "online", "type": "hedge" }
 * or, with an ONNX artefact produced by sample_ml (see the case studies):
 *   "model": { "backend": "onnx", "artifacts_dir": "path/to/artifact" }
 */

#include <sample/sample.h>

#include <cmath>
#include <iostream>
#include <random>

// ── a sensor of the virtual platform ────────────────────────────────────────
SCA_TDF_MODULE(Sensor)
{
    sca_tdf::sca_out<sample::FeatureVector> features;   // [temperature, hour_sin, hour_cos]
    sca_tdf::sca_out<double>                power;      // measured power (ground truth)

    SCA_CTOR(Sensor) : features("features"), power("power"), rng_(1), noise_(0.0, 15.0) {}

    void set_attributes() override { set_timestep(600.0, sc_core::SC_SEC); }

    void processing() override
    {
        const double hour = std::fmod(get_time().to_seconds() / 3600.0, 24.0);
        const double ang  = 2.0 * M_PI * hour / 24.0;
        const double temp = 18.0 + 8.0 * std::sin(ang - 2.0) + noise_(rng_) * 0.05;
        const double load = 400.0 + 150.0 * std::sin(ang - 1.5) + 12.0 * (temp - 18.0);
        prev_ = 0.7 * prev_ + 0.3 * load;                // the load has inertia (AR dynamics)
        features.write(sample::FeatureVector{temp, std::sin(ang), std::cos(ang)});
        power.write(prev_ + noise_(rng_));
    }

private:
    std::mt19937                     rng_;
    std::normal_distribution<double> noise_;
    double                           prev_ = 400.0;
};

// ── a consumer of the prediction ────────────────────────────────────────────
SCA_TDF_MODULE(PowerManager)
{
    sca_tdf::sca_in<double> predicted_power;
    sca_tdf::sca_in<bool>   ready;

    SCA_CTOR(PowerManager) : predicted_power("predicted_power"), ready("ready") {}

    void processing() override
    {
        if (!ready.read()) return;                       // the model is still warming up
        const bool high = predicted_power.read() > 500.0;
        if (high != high_mode_) ++switches_;
        high_mode_ = high;
        high_ticks_ += high;
        ++ticks_;
    }

    void end_of_simulation() override
    {
        std::cout << "[PowerManager] high-power mode in " << high_ticks_ << " of " << ticks_
                  << " ticks, " << switches_ << " mode switches\n";
    }

private:
    bool        high_mode_ = false;
    std::size_t high_ticks_ = 0, ticks_ = 0, switches_ = 0;
};

int sc_main(int, char*[])
{
    // The configuration can come from a file (sample::Config::load) or be built in code.
    const sample::Config cfg = sample::Config::from_json(sample::json::parse(R"({
        "model":      { "backend": "online", "type": "ewrls_arx", "params": { "na": 4 } },
        "dataset":    { "feature_names": ["temperature", "hour_sin", "hour_cos"] },
        "validation": { "target_min": 0, "target_max": 1200 }
    })"));

    Sensor              sensor("sensor");
    sample::MLModule    ml("ml", cfg, sample::MLModule::Ports::Evaluation);
    PowerManager        pm("power_manager");

    sca_tdf::sca_signal<sample::FeatureVector> features;
    sca_tdf::sca_signal<double>                measured, predicted;
    sca_tdf::sca_signal<bool>                  ready, valid;

    sensor.features(features);
    sensor.power(measured);
    ml.features(features);
    ml.ground_truth()(measured);   // optional: enables online training and metrics
    ml.prediction(predicted);
    ml.ready(ready);
    ml.valid()(valid);             // optional: acceptance flag
    pm.predicted_power(predicted);
    pm.ready(ready);

    sc_core::sc_start(14 * 24 * 3600.0, sc_core::SC_SEC);   // two simulated weeks
    sc_core::sc_stop();                                       // triggers end_of_simulation()
    return ml.failed() ? 1 : 0;
}
