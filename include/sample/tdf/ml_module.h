#ifndef SAMPLE_TDF_ML_MODULE_H
#define SAMPLE_TDF_ML_MODULE_H

/**
 * @file  ml_module.h
 * @brief sample::MLModule — the SystemC-AMS TDF primitive that hosts an ML model.
 *
 *                 ┌───────────────────────── MLModule ─────────────────────────┐
 *   features ────▶│ sliding window ─▶ IMLModel::predict() ─▶ prediction        │────▶ prediction
 *                 │                    (created by IMLBackend)   ready         │────▶ ready
 *   ground_truth ▶│ (optional) IMLModel::update(), metrics       valid         │────▶ valid (optional)
 *                 └────────────────────────────────────────────────────────────┘
 *
 * Lifecycle (standard TDF semantics):
 *   constructor       stores the configuration
 *   set_attributes()  sets the timestep from simulation.period_sec (if > 0)
 *   initialize()      builds the model through the backend named by model.backend,
 *                     runs its validity checks (on failure: message + sc_stop()),
 *                     and optionally warms an online learner up on dataset.train_csv
 *   processing()      one prediction per activation; `ready` becomes true once the
 *                     window holds required_window_size() vectors and the model's
 *                     own warm-up is over. With ground truth, the model is updated
 *                     (after predicting) and metrics are accumulated
 *   end_of_simulation() prints MAE / RMSE / R² / P95
 *
 * `valid` is true when the prediction is ready and meets the acceptance criteria
 * of the `validation` section (target range and, with ground truth, maximum error).
 *
 * The optional ports exist only when the module is built with Ports::Evaluation.
 */

#include "../core/config.h"
#include "../core/csv.h"
#include "../core/feature_vector.h"
#include "../core/metrics.h"
#include "../core/ml_backend.h"
#include "../core/ml_model.h"
#include "../online/online_backend.h"
#ifdef SAMPLE_WITH_ONNX
#include "../onnx/onnx_backend.h"
#endif

#include <systemc-ams.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace sample {

/** Register the backends compiled into this translation unit (idempotent). */
inline void register_builtin_backends()
{
    BackendRegistry& r = BackendRegistry::instance();
    if (!r.has("online"))
        r.add("online", [] { return std::unique_ptr<IMLBackend>(new online::OnlineBackend()); });
#ifdef SAMPLE_WITH_ONNX
    if (!r.has("onnx"))
        r.add("onnx", [] { return std::unique_ptr<IMLBackend>(new onnx::OnnxBackend()); });
#endif
}

class MLModule : public sca_tdf::sca_module
{
public:
    enum class Ports { Inference, Evaluation };

    sca_tdf::sca_in<FeatureVector> features;
    sca_tdf::sca_out<double>       prediction;
    sca_tdf::sca_out<bool>         ready;

    /** The model is created in initialize() by the backend named in cfg.model.backend. */
    MLModule(sc_core::sc_module_name nm, const Config& cfg, Ports ports = Ports::Evaluation)
        : sca_tdf::sca_module(nm), features("features"), prediction("prediction"),
          ready("ready"), cfg_(cfg)
    {
        create_optional_ports(ports);
    }

    /** Use a model built by the caller (custom IMLModel); the backend is bypassed. */
    MLModule(sc_core::sc_module_name nm, const Config& cfg, std::unique_ptr<IMLModel> model,
             Ports ports = Ports::Evaluation)
        : MLModule(nm, cfg, ports)
    {
        model_ = std::move(model);
    }

    /** Optional input: ground truth of the current tick (NaN = not available). */
    sca_tdf::sca_in<double>& ground_truth() { return *require(ground_truth_, "ground_truth"); }
    /** Optional output: prediction ready and within the acceptance criteria. */
    sca_tdf::sca_out<bool>&  valid()        { return *require(valid_, "valid"); }

    const RunningMetrics& metrics()      const { return metrics_; }
    const IMLModel*       model()        const { return model_.get(); }
    bool                  failed()       const { return failed_; }
    std::size_t           ticks()        const { return ticks_; }
    std::size_t           rejected()     const { return rejected_; }
    void                  set_print_summary(bool on) { print_summary_ = on; }

protected:
    void set_attributes() override
    {
        if (cfg_.simulation.period_sec > 0.0)
            set_timestep(cfg_.simulation.period_sec, sc_core::SC_SEC);
    }

    void initialize() override
    {
        try {
            if (!model_) {
                register_builtin_backends();
                std::unique_ptr<IMLBackend> backend = BackendRegistry::instance().make(cfg_.model.backend);
                model_ = backend->create(cfg_, cfg_.feature_names());
            }
            window_size_ = model_->required_window_size();
            if (window_size_ == 0) throw std::runtime_error("required_window_size() must be >= 1");
            std::cout << "[" << name() << "] model: " << model_->name()
                      << "  (window " << window_size_ << ", "
                      << (model_->supports_training() ? "trains online" : "inference only") << ")\n";
            warm_up();
        } catch (const std::exception& e) {
            std::cerr << "[" << name() << "] ERROR: " << e.what() << "\n"
                      << "[" << name() << "] stopping the simulation\n";
            failed_ = true;
            sc_core::sc_stop();
        }
    }

    void processing() override
    {
        const double truth = ground_truth_ ? ground_truth_->read()
                                           : std::numeric_limits<double>::quiet_NaN();
        if (failed_) {
            prediction.write(0.0);
            ready.write(false);
            if (valid_) valid_->write(false);
            return;
        }
        ++ticks_;
        const Step s = step(features.read(), truth);
        prediction.write(s.ready ? s.prediction : 0.0);
        ready.write(s.ready);

        bool ok = false;
        if (s.ready) {
            const bool in_range = s.prediction >= cfg_.validation.target_min &&
                                  s.prediction <= cfg_.validation.target_max;
            const bool small_error = !std::isfinite(truth) || cfg_.validation.error_threshold <= 0.0 ||
                                     std::abs(s.prediction - truth) <= cfg_.validation.error_threshold;
            ok = in_range && small_error;
            if (!ok && ++rejected_ <= 5)
                std::cerr << "[" << name() << "] tick " << ticks_ << ": prediction " << s.prediction
                          << (in_range ? " exceeds error_threshold" : " outside [target_min, target_max]")
                          << (rejected_ == 5 ? " (further warnings suppressed)" : "") << "\n";
            if (std::isfinite(truth)) metrics_.add(s.prediction, truth);
        }
        if (valid_) valid_->write(ok);

        if (cfg_.debug.verbose)
            std::cout << "[" << name() << "] t=" << get_time().to_seconds() << " ready=" << s.ready
                      << " pred=" << s.prediction << " truth=" << truth << "\n";
        if (cfg_.debug.every_n_samples > 0 && s.ready && std::isfinite(truth) &&
            metrics_.count() % static_cast<std::size_t>(cfg_.debug.every_n_samples) == 0)
            std::cout << "[" << name() << "] " << metrics_.count() << " samples  MAE=" << metrics_.mae()
                      << "  RMSE=" << metrics_.rmse() << "  R2=" << metrics_.r2() << "\n";
    }

    void end_of_simulation() override
    {
        if (!print_summary_ || failed_ || !model_) return;
        std::cout << "\n";
        metrics_.print(std::string(name()) + " — " + model_->name());
        std::cout << "  ticks   : " << ticks_ << "\n";
        if (rejected_) std::cout << "  rejected: " << rejected_ << " (see `validation`)\n";
    }

private:
    struct Step { bool ready; double prediction; };

    /** One activation: slide the window, predict, then learn from the ground truth. */
    Step step(const FeatureVector& fv, double truth)
    {
        if (fv.size() != model_->num_features())
            throw std::runtime_error(std::string(name()) + ": feature vector of size " +
                                     std::to_string(fv.size()) + ", model expects " +
                                     std::to_string(model_->num_features()));
        window_.push_back(fv);
        while (window_.size() > window_size_) window_.pop_front();
        if (window_.size() < window_size_) return {false, 0.0};

        const double pred = model_->predict(window_);
        const bool   ok   = model_->ready() && std::isfinite(pred);
        if (model_->supports_training()) {
            if (std::isfinite(truth))                    model_->update(truth);
            else if (ok && model_->is_autoregressive())  model_->update(pred);  // closed loop
        }
        return {ok, pred};
    }

    /** Pre-train an online learner on dataset.train_csv (no metrics, no outputs). */
    void warm_up()
    {
        if (cfg_.dataset.train_csv.empty()) return;
        if (!model_->supports_training()) {
            std::cout << "[" << name() << "] dataset.train_csv ignored: the model does not train\n";
            return;
        }
        const std::vector<Sample> rows =
            CsvReader::load(cfg_.dataset.train_csv, cfg_.feature_names(), cfg_.dataset.target_col);
        for (const Sample& r : rows) step(FeatureVector(r.features), r.target);
        std::cout << "[" << name() << "] warm-up on " << rows.size() << " rows of "
                  << cfg_.dataset.train_csv << "\n";
    }

    void create_optional_ports(Ports ports)
    {
        if (ports != Ports::Evaluation) return;
        ground_truth_.reset(new sca_tdf::sca_in<double>("ground_truth"));
        valid_.reset(new sca_tdf::sca_out<bool>("valid"));
    }

    template <typename P>
    P* require(const std::unique_ptr<P>& p, const char* port) const
    {
        if (!p) throw std::logic_error(std::string(name()) + ": port '" + port +
                                       "' exists only with MLModule::Ports::Evaluation");
        return p.get();
    }

    Config                                   cfg_;
    std::unique_ptr<IMLModel>                model_;
    std::unique_ptr<sca_tdf::sca_in<double>> ground_truth_;
    std::unique_ptr<sca_tdf::sca_out<bool>>  valid_;
    Window                                   window_;
    std::size_t                              window_size_ = 1;
    RunningMetrics                           metrics_;
    std::size_t                              ticks_ = 0, rejected_ = 0;
    bool                                     failed_ = false, print_summary_ = true;
};

} // namespace sample

#endif // SAMPLE_TDF_ML_MODULE_H
