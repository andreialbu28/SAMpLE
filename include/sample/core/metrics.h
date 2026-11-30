#ifndef SAMPLE_CORE_METRICS_H
#define SAMPLE_CORE_METRICS_H

/**
 * @file  metrics.h
 * @brief Streaming regression metrics (MAE, RMSE, R², P95 |error|).
 *        No SystemC dependency, so it can be unit-tested on its own.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace sample {

class RunningMetrics
{
public:
    void add(double prediction, double truth)
    {
        const double err = prediction - truth;
        ++n_;
        sum_abs_ += std::abs(err);
        sum_sq_  += err * err;
        // Welford running variance of the truth (denominator of R²)
        const double delta = truth - mean_truth_;
        mean_truth_ += delta / static_cast<double>(n_);
        m2_truth_   += delta * (truth - mean_truth_);
        abs_errors_.push_back(std::abs(err));
    }

    std::size_t count() const noexcept { return n_; }
    double mae()  const noexcept { return n_ ? sum_abs_ / static_cast<double>(n_) : 0.0; }
    double rmse() const noexcept { return n_ ? std::sqrt(sum_sq_ / static_cast<double>(n_)) : 0.0; }
    double r2()   const noexcept
    {
        if (n_ < 2 || m2_truth_ <= 0.0) return std::numeric_limits<double>::quiet_NaN();
        return 1.0 - sum_sq_ / m2_truth_;
    }
    double p95() const
    {
        if (abs_errors_.empty()) return 0.0;
        std::vector<double> e = abs_errors_;
        const std::size_t k = static_cast<std::size_t>(0.95 * static_cast<double>(e.size() - 1));
        std::nth_element(e.begin(), e.begin() + static_cast<long>(k), e.end());
        return e[k];
    }

    void print(const std::string& title, std::ostream& os = std::cout) const
    {
        os << std::fixed << std::setprecision(4)
           << "── " << title << " " << std::string(title.size() < 50 ? 50 - title.size() : 0, '-') << "\n"
           << "  samples : " << n_ << "\n"
           << "  MAE     : " << mae()  << "\n"
           << "  RMSE    : " << rmse() << "\n"
           << "  R2      : " << r2()   << "\n"
           << "  P95|e|  : " << p95()  << "\n";
        os.unsetf(std::ios::fixed);
    }

private:
    std::size_t         n_ = 0;
    double              sum_abs_ = 0.0, sum_sq_ = 0.0;
    double              mean_truth_ = 0.0, m2_truth_ = 0.0;
    std::vector<double> abs_errors_;
};

} // namespace sample

#endif // SAMPLE_CORE_METRICS_H
