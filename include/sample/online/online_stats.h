#ifndef SAMPLE_ONLINE_ONLINE_STATS_H
#define SAMPLE_ONLINE_ONLINE_STATS_H

/******************************************************************************
 * @file    online_stats.h
 * @brief   Welford online mean/variance, shared by every online predictor.
 *
 * All online ARX-style predictors in this framework normalise their inputs
 * and target on the fly: there is no offline training pass, so the scaler
 * must be estimated incrementally from the stream itself.
 *
 * RunningScalar tracks a single signal (the target y).
 * RunningVector tracks a fixed-width feature vector (the exogenous inputs u).
 *
 * Both expose:
 *   update(x)      — fold one new observation into the running stats
 *   mean(), std()  — current estimates (std floored to avoid div-by-zero)
 *   normalise(x)   — (x - mean) / std       using current stats
 *   denormalise(z) — z * std  + mean        inverse transform
 *   count()        — number of observations folded in so far
 *
 * C++14 only — no std::optional, no structured bindings (SystemC ABI).
 *****************************************************************************/

#include <cmath>
#include <cstddef>
#include <vector>

namespace sample {
namespace online {

/** Numerically-stable running mean/variance for one scalar signal. */
class RunningScalar
{
public:
    void update(double x)
    {
        ++n_;
        const double delta = x - mean_;
        mean_ += delta / static_cast<double>(n_);
        m2_   += delta * (x - mean_);
    }

    std::size_t count() const { return n_; }
    double      mean()  const { return mean_; }

    double std() const
    {
        if (n_ < 2) return 1.0;                 // not enough data yet
        const double var = m2_ / static_cast<double>(n_ - 1);
        const double s   = std::sqrt(var);
        return (s > kFloor) ? s : kFloor;       // never return ~0
    }

    double normalise(double x)   const { return (x - mean_) / std(); }
    double denormalise(double z) const { return z * std() + mean_;   }

private:
    static constexpr double kFloor = 1e-9;
    std::size_t n_    = 0;
    double      mean_ = 0.0;
    double      m2_   = 0.0;
};

/** Per-dimension running mean/variance for a fixed-width feature vector. */
class RunningVector
{
public:
    explicit RunningVector(std::size_t dim = 0) { resize(dim); }

    void resize(std::size_t dim)
    {
        dim_ = dim;
        s_.assign(dim, RunningScalar{});
    }

    void update(const std::vector<double>& x)
    {
        const std::size_t n = (x.size() < dim_) ? x.size() : dim_;
        for (std::size_t i = 0; i < n; ++i) s_[i].update(x[i]);
    }

    /** Write (x - mean)/std for each dimension into out (resized if needed). */
    void normalise(const std::vector<double>& x, std::vector<double>& out) const
    {
        out.resize(dim_);
        for (std::size_t i = 0; i < dim_; ++i)
            out[i] = (i < x.size()) ? s_[i].normalise(x[i]) : 0.0;
    }

    std::size_t count() const { return s_.empty() ? 0 : s_[0].count(); }
    std::size_t dim()   const { return dim_; }

private:
    std::size_t                dim_ = 0;
    std::vector<RunningScalar> s_;
};

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_ONLINE_STATS_H
