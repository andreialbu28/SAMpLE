#ifndef SAMPLE_TESTBENCH_H
#define SAMPLE_TESTBENCH_H

/**
 * @file  testbench.h
 * @brief Reference testbench: CsvSource → MLModule → CsvLogger, from one config.
 *
 *   int sc_main(int argc, char* argv[]) {
 *       sample::Testbench tb(sample::Config::load("sim.json"));
 *       return tb.run();
 *   }
 *
 * Use it to evaluate a model on a dataset; to put a model inside your own
 * virtual platform, instantiate sample::MLModule directly instead.
 */

#include "core/config.h"
#include "tdf/csv_logger.h"
#include "tdf/csv_source.h"
#include "tdf/ml_module.h"

#include <systemc-ams.h>

#include <iostream>
#include <memory>

namespace sample {

class Testbench
{
public:
    explicit Testbench(const Config& cfg)
        : cfg_(cfg),
          source_("source", cfg),
          ml_("ml", cfg, MLModule::Ports::Evaluation)
    {
        source_.features(sig_features_);
        source_.ground_truth(sig_truth_);
        ml_.features(sig_features_);
        ml_.ground_truth()(sig_truth_);
        ml_.prediction(sig_prediction_);
        ml_.ready(sig_ready_);
        ml_.valid()(sig_valid_);
        if (!cfg.simulation.output_csv.empty()) {
            logger_.reset(new CsvLogger("logger", cfg.simulation.output_csv, cfg.dataset.target_col));
            logger_->prediction(sig_prediction_);
            logger_->ground_truth(sig_truth_);
            logger_->ready(sig_ready_);
            logger_->valid(sig_valid_);
        }
    }

    /** Run to completion. Returns 0 on success, 1 if the model could not be built. */
    int run()
    {
        std::cout << "[sample] " << source_.rows() << " rows, period "
                  << cfg_.simulation.period_sec << " s\n";
        sc_core::sc_start();
        if (ml_.failed()) return 1;
        if (logger_) std::cout << "[sample] predictions → " << cfg_.simulation.output_csv << "\n";
        return 0;
    }

    const MLModule&  module() const { return ml_; }
    const CsvSource& source() const { return source_; }

private:
    Config                             cfg_;
    sca_tdf::sca_signal<FeatureVector> sig_features_;
    sca_tdf::sca_signal<double>        sig_truth_, sig_prediction_;
    sca_tdf::sca_signal<bool>          sig_ready_, sig_valid_;
    CsvSource                          source_;
    MLModule                           ml_;
    std::unique_ptr<CsvLogger>         logger_;
};

} // namespace sample

#endif // SAMPLE_TESTBENCH_H
