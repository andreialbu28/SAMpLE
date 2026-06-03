#ifndef RUNNING_METRICS_H
#define RUNNING_METRICS_H

/******************************************************************************
 * @file    running_metrics.h
 * @brief   Online regression metrics accumulator.
 *
 * Extracted from Sink_TDF so it can be:
 *   - unit-tested standalone (no SystemC dependency)
 *   - reused by any future sink or logger module
 *   - extended without touching the TDF plumbing
 *
 * Metrics maintained:
 *   MAE   = mean absolute error
 *   RMSE  = root mean squared error
 *   R²    = coefficient of determination  (Welford-style, numerically stable)
 *   P95   = 95th-percentile absolute error (requires storing all errors)
 *   OOT   = count of samples where |error| > error_threshold
 *
 * All metrics are computed in the original (denormalised) target units.
 *
 * Usage:
 *   RunningMetrics m(threshold);
 *   m.update(predicted, actual);
 *   m.print_summary("zone1_power");
 ******************************************************************************/

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <iomanip>
#include <limits>
#include <string>
#include <vector>

namespace mlsim
{

class RunningMetrics
{
public:
    explicit RunningMetrics(double error_threshold = 0.0)
        : threshold_(error_threshold)
    {}

    /**
     * Add one (prediction, truth) pair.
     * Both values must be in the original (denormalised) scale.
     */
    void update(double pred, double truth)
    {
        const double err     = pred - truth;
        const double abs_err = std::abs(err);

        ++n_;
        sum_abs_  += abs_err;
        sum_sq_   += err * err;

        // Welford online mean/variance for truth (needed for R²)
        const double delta  = truth - mean_truth_;
        mean_truth_         += delta / static_cast<double>(n_);
        const double delta2 = truth - mean_truth_;
        m2_truth_           += delta * delta2;

        // Welford for pred (for completeness / diagnostics)
        const double dp = pred - mean_pred_;
        mean_pred_     += dp / static_cast<double>(n_);

        // P95: store all absolute errors
        abs_errors_.push_back(abs_err);

        // [V-SINK-1] Out-of-threshold count
        if (threshold_ > 0.0 && abs_err > threshold_)
            ++oot_count_;

        // Track min/max prediction for diagnostics
        if (pred < pred_min_) pred_min_ = pred;
        if (pred > pred_max_) pred_max_ = pred;
    }

    // ------------------------------------------------------------------
    // Accessors
    // ------------------------------------------------------------------

    std::size_t count()     const noexcept { return n_; }
    bool        empty()     const noexcept { return n_ == 0; }

    double mae()  const noexcept
    {
        return n_ ? sum_abs_ / n_ : 0.0;
    }

    double rmse() const noexcept
    {
        return n_ ? std::sqrt(sum_sq_ / n_) : 0.0;
    }

    double r2() const noexcept
    {
        if (n_ < 2) return std::numeric_limits<double>::quiet_NaN();
        const double ss_tot = m2_truth_;
        return ss_tot > 0.0 ? 1.0 - sum_sq_ / ss_tot : 0.0;
    }

    /** 95th-percentile absolute error (sorts a copy of the error list). */
    double p95() const
    {
        if (abs_errors_.empty()) return 0.0;
        std::vector<double> sorted = abs_errors_;
        std::sort(sorted.begin(), sorted.end());
        const std::size_t idx =
            static_cast<std::size_t>(0.95 * (sorted.size() - 1));
        return sorted[idx];
    }

    std::size_t out_of_threshold_count() const noexcept { return oot_count_; }
    double      pred_min() const noexcept { return pred_min_; }
    double      pred_max() const noexcept { return pred_max_; }
    double      mean_pred()const noexcept { return mean_pred_; }
    double      mean_truth()const noexcept{ return mean_truth_; }

    // ------------------------------------------------------------------
    // Printing
    // ------------------------------------------------------------------

    void print_running(std::size_t every_n,
                       double pred, double truth, double abs_err,
                       std::size_t total_ticks, double t_sec) const
    {
        if (n_ == 0 || (n_ % every_n != 0)) return;

        std::cout << std::fixed << std::setprecision(1)
                  << "[Metrics|sample " << std::setw(6) << n_
                  << "  t=" << std::setw(10) << t_sec << " s"
                  << "  tick=" << std::setw(6) << total_ticks
                  << "]  pred=" << std::setw(9) << pred
                  << "  truth=" << std::setw(9) << truth
                  << "  err="   << std::setw(8) << abs_err
                  << "  MAE="   << std::setw(8) << mae()
                  << "  R²="    << std::setprecision(4) << r2()
                  << "\n";
    }

    void print_summary(const std::string& target_col,
                       std::size_t total_ticks) const
    {
        if (n_ == 0) { std::cout << "[Metrics] no samples logged\n"; return; }

        const std::size_t skipped = total_ticks - n_;

        std::cout << "\n=========================================================\n"
                  << "                  SIMULATION SUMMARY\n"
                  << "=========================================================\n"
                  << "  Target             : " << target_col        << "\n"
                  << "  TDF ticks total    : " << total_ticks       << "\n"
                  << "  Unique samples     : " << n_                << "\n"
                  << "  Skipped ticks      : " << skipped
                  << " (pre-data + repeated)\n"
                  << "  Ticks/sample ratio : "
                  << std::fixed << std::setprecision(3)
                  << static_cast<double>(total_ticks) / n_          << "\n"
                  << "---------------------------------------------------------\n"
                  << "  Mean ground truth  : " << std::setprecision(2)
                                               << mean_truth_       << "\n"
                  << "  Mean prediction    : " << mean_pred_        << "\n"
                  << "  Pred range         : [" << pred_min_
                                               << ", " << pred_max_ << "]\n"
                  << "---------------------------------------------------------\n"
                  << "  MAE                : " << mae()             << "\n"
                  << "  RMSE               : " << rmse()            << "\n"
                  << "  R²                 : " << std::setprecision(4)
                                               << r2()              << "\n"
                  << "  P95 abs error      : " << std::setprecision(2)
                                               << p95()             << "\n";

        if (threshold_ > 0.0)
            std::cout
                  << "  |err| > " << std::setw(8) << threshold_
                  << " : " << oot_count_ << " samples ("
                  << std::setprecision(1)
                  << (100.0 * oot_count_ / n_) << " %)\n";

        std::cout << "=========================================================\n";
    }

private:
    double      threshold_ = 0.0;

    std::size_t n_          = 0;
    double      sum_abs_    = 0.0;
    double      sum_sq_     = 0.0;

    // Welford online accumulators (numerically stable mean / variance)
    double      mean_truth_ = 0.0;
    double      m2_truth_   = 0.0;
    double      mean_pred_  = 0.0;

    std::size_t oot_count_  = 0;

    double      pred_min_   =  std::numeric_limits<double>::infinity();
    double      pred_max_   = -std::numeric_limits<double>::infinity();

    // For P95 — stored in original scale
    std::vector<double> abs_errors_;
};

} // namespace mlsim

#endif // RUNNING_METRICS_H