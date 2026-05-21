#ifndef SINK_TDF_H
#define SINK_TDF_H

/******************************************************************************
 * @file    sink_tdf.h
 * @brief   TDF sink: logs predictions to CSV and accumulates metrics.
 *
 * Extracted from main.cpp. The Sink_TDF module now delegates all metric
 * computation to RunningMetrics — it is purely responsible for:
 *   - TDF port binding and timing
 *   - CSV file I/O
 *   - Distinguishing tick types (pre-data / repeated / new)
 *   - Forwarding to RunningMetrics and printing the final summary
 *
 * Runtime validation:
 *   [V-SINK-1] Out-of-threshold samples counted by RunningMetrics
 *              (threshold set via --error-threshold CLI flag)
 *   [V-SINK-2] CSV write failure detection (open + every write checked)
 ******************************************************************************/

#include "running_metrics.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace mlsim
{

SCA_TDF_MODULE(Sink_TDF)
{
public:
    sca_tdf::sca_in<double> prediction_in;
    sca_tdf::sca_in<double> ground_truth_in;
    sca_tdf::sca_in<double> abs_error_in;
    sca_tdf::sca_in<bool>   ready_in;

    Sink_TDF(sc_core::sc_module_name name,
             const std::string&      output_csv,
             const std::string&      target_col,
             double                  timestep_seconds,
             double                  error_threshold = 0.0,
             int                     debug_every     = 0,
             bool                    debug_verbose   = false)
      : sca_module(name),
        prediction_in  ("prediction_in"),
        ground_truth_in("ground_truth_in"),
        abs_error_in   ("abs_error_in"),
        ready_in       ("ready_in"),
        output_path_   (output_csv),
        target_col_    (target_col),
        ts_            (timestep_seconds),
        metrics_       (error_threshold),
        debug_every_   (debug_every),
        debug_verbose_ (debug_verbose)
    {}

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        // [V-SINK-2] Open CSV, check immediately
        out_.open(output_path_);
        if (!out_.is_open())
        {
            std::cerr << "[Sink] [V-SINK-2] FATAL: cannot open output CSV: "
                      << output_path_ << "\n";
            sc_core::sc_stop();
            return;
        }

        out_ << "t_sec,tdf_tick,sample_idx,"
             << "predicted,actual_" << target_col_ << ",abs_error,"
             << "tick_type\n";

        if (!out_.good())
        {
            std::cerr << "[Sink] [V-SINK-2] FATAL: write failed on CSV header\n";
            sc_core::sc_stop();
            return;
        }

        std::cout << "[Sink] writing  → " << output_path_  << "\n";

        if (debug_verbose_)
            std::cout << "[Sink] verbose debug ON\n";
        else if (debug_every_ > 0)
            std::cout << "[Sink] debug every " << debug_every_ << " samples\n";
    }

    void processing() override
    {
        const double pred  = prediction_in .read();
        const double truth = ground_truth_in.read();
        const double err   = abs_error_in  .read();
        const bool   ready = ready_in      .read();
        const double t     = get_time().to_seconds();

        const bool repeated = (truth == last_truth_ && pred == last_pred_);

        const char* tick_type =
            !ready   ? "pre-data" :
            repeated ? "repeated" : "new";

        ++total_ticks_;

        if (debug_verbose_)
            print_tick(pred, truth, err, ready, tick_type, t);

        // [V-SINK-2] Check write health periodically
        if (out_.is_open())
        {
            out_ << std::fixed << std::setprecision(2)
                 << t            << ","
                 << total_ticks_ << ","
                 << sample_idx_  << ","
                 << pred         << ","
                 << truth        << ","
                 << err          << ","
                 << tick_type    << "\n";

            if (!out_.good() && !csv_error_reported_)
            {
                std::cerr << "[Sink] [V-SINK-2] ⚠ CSV write error at tick "
                          << total_ticks_ << "\n";
                csv_error_reported_ = true;
            }
        }

        if (!ready || repeated) return;

        // New valid sample — update metrics
        ++sample_idx_;
        metrics_.update(pred, truth);

        last_truth_ = truth;
        last_pred_  = pred;

        if (debug_every_ > 0)
            metrics_.print_running(
                static_cast<std::size_t>(debug_every_),
                pred, truth, err, total_ticks_, t);
    }

    ~Sink_TDF() override
    {
        if (out_.is_open()) out_.close();
        metrics_.print_summary(target_col_, total_ticks_);

        // [V-SINK-1] Report out-of-threshold count
        if (metrics_.out_of_threshold_count() > 0)
            std::cout << "[Sink] [V-SINK-1] "
                      << metrics_.out_of_threshold_count()
                      << " predictions exceeded the error threshold\n";
    }

    // Accessors for Testbench post-simulation checks
    const RunningMetrics& metrics()    const noexcept { return metrics_; }
    std::size_t           total_ticks()const noexcept { return total_ticks_; }

private:
    void print_tick(double pred, double truth, double err,
                    bool ready, const char* tick_type, double t) const
    {
        std::cout << std::fixed << std::setprecision(1)
                  << "[Sink|tick "  << std::setw(6) << total_ticks_
                  << "  t="        << std::setw(10) << t << " s"
                  << "  type="     << std::setw(9)  << std::left << tick_type
                  << std::right
                  << "]  pred="    << std::setw(9)  << pred
                  << "  truth="    << std::setw(9)  << truth
                  << "  err="      << std::setw(8)  << err
                  << "  ready="    << (ready ? "Y" : "N")
                  << "\n";
    }

    std::string   output_path_;
    std::string   target_col_;
    double        ts_;

    RunningMetrics metrics_;

    int           debug_every_;
    bool          debug_verbose_;

    std::ofstream out_;
    bool          csv_error_reported_ = false;

    std::size_t total_ticks_  = 0;
    std::size_t sample_idx_   = 0;

    double last_truth_ = -1e300;
    double last_pred_  = -1e300;
};

} // namespace mlsim

#endif // SINK_TDF_H