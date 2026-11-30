// sample::MLModule inside a TDF cluster: window handling, `ready`, predict-before-
// update ordering, `valid`, metrics, and a user-defined IMLModel.
#include "check.h"

#include <sample/sample.h>

#include <vector>

using namespace sample;

/** Predicts the mean of the first feature over the window; records every call. */
class SpyModel : public IMLModel
{
public:
    std::vector<double> updates;
    std::size_t         predictions = 0;
    double              last_truth_seen_in_predict = -1;

    std::size_t required_window_size() const override { return 3; }
    std::size_t num_features() const override { return 1; }
    std::string name() const override { return "spy"; }
    bool supports_training() const override { return true; }

    double predict(const Window& w) override
    {
        ++predictions;
        last_truth_seen_in_predict = updates.empty() ? -1 : updates.back();
        double s = 0;
        for (const auto& fv : w) s += fv[0];
        return s / static_cast<double>(w.size());
    }
    void update(double t) override { updates.push_back(t); }
};

SCA_TDF_MODULE(Probe)
{
    sca_tdf::sca_in<double> prediction;
    sca_tdf::sca_in<bool>   ready, valid;
    std::vector<double>     preds;
    std::vector<bool>       readies, valids;
    SCA_CTOR(Probe) : prediction("prediction"), ready("ready"), valid("valid") {}
    void processing() override
    {
        preds.push_back(prediction.read());
        readies.push_back(ready.read());
        valids.push_back(valid.read());
    }
};

int sc_main(int, char*[])
{
    // rows: feature x = t, target y = 10 * t
    std::vector<Sample> rows;
    for (int t = 0; t < 6; ++t) rows.push_back(Sample{{double(t)}, 10.0 * t});

    Config cfg = Config::from_json(json::parse(R"({ "validation": { "target_max": 3.5 } })"));
    SpyModel* spy = new SpyModel;

    CsvSource src("src", rows, 1.0);
    MLModule  ml("ml", cfg, std::unique_ptr<IMLModel>(spy));
    Probe     probe("probe");
    sca_tdf::sca_signal<FeatureVector> f;
    sca_tdf::sca_signal<double> y, p;
    sca_tdf::sca_signal<bool> r, v;
    src.features(f); src.ground_truth(y);
    ml.features(f); ml.ground_truth()(y); ml.prediction(p); ml.ready(r); ml.valid()(v);
    probe.prediction(p); probe.ready(r); probe.valid(v);
    ml.set_print_summary(false);

    sc_core::sc_start();

    // window of 3 → not ready on ticks 0 and 1
    CHECK(probe.readies.size() == 6);
    CHECK(!probe.readies[0] && !probe.readies[1] && probe.readies[2]);
    CHECK_NEAR(probe.preds[2], 1.0, 1e-12);          // mean(0,1,2)
    CHECK_NEAR(probe.preds[5], 4.0, 1e-12);          // mean(3,4,5)
    // update() only after predict(), with the truth of the same tick
    CHECK(spy->predictions == 4);
    CHECK(spy->updates.size() == 4);
    CHECK_NEAR(spy->updates.front(), 20.0, 0);        // tick 2
    CHECK_NEAR(spy->last_truth_seen_in_predict, 40.0, 0); // at tick 5 only y(4) was known
    // valid: ready and prediction <= target_max (3.5)
    CHECK(probe.valids[2] && probe.valids[4] && !probe.valids[5] && !probe.valids[0]);
    CHECK(ml.metrics().count() == 4);
    CHECK(ml.rejected() == 1);
    CHECK(!ml.failed());
    return TEST_RESULT();
}
