#ifndef FEATURE_VECTOR_H
#define FEATURE_VECTOR_H

/******************************************************************************
 * @file    feature_vector.h
 * @brief   Fixed-size feature struct for the RF TDF signal bus.
 *
 * Why a dedicated type instead of std::vector<double>
 * ---------------------------------------------------
 * SystemC-AMS instantiates a tracing helper for every sca_tdf::sca_signal<T>
 * which calls `ostr << value`. There is no std::operator<< for vectors, and
 * adding one in namespace std is UB. FeatureVector is a fixed-size struct in
 * our own namespace with an ADL-visible operator<<, so the tracing helper
 * compiles cleanly.
 *
 * Feature set — must match FEATURE_COLS in models/rf/train_rf.py exactly:
 *  0  temp_outdoor
 *  1  humidity
 *  2  wind_speed
 *  3  solar_rad
 *  4  rainfall
 *  5  hour_sin
 *  6  hour_cos
 *  7  dow_sin
 *  8  dow_cos
 *  9  month_sin
 * 10  month_cos
 *
 * kNumFeatures = 11 must equal len(FEATURE_COLS) in train_rf.py.
 *****************************************************************************/

#include <array>
#include <cstddef>
#include <ostream>

namespace rfsim
{

constexpr std::size_t kNumFeatures = 13;

struct FeatureVector
{
    std::array<double, kNumFeatures> data{};

    constexpr std::size_t size() const noexcept { return kNumFeatures; }

    double&       operator[](std::size_t i)       noexcept { return data[i]; }
    const double& operator[](std::size_t i) const noexcept { return data[i]; }

    auto begin()       noexcept { return data.begin(); }
    auto end()         noexcept { return data.end();   }
    auto begin() const noexcept { return data.begin(); }
    auto end()   const noexcept { return data.end();   }
};

// operator<< in the same namespace as the type so ADL finds it from
// any template instantiation context, including SystemC-AMS internals.
inline std::ostream& operator<<(std::ostream& os, const FeatureVector& fv)
{
    os << "[";
    for (std::size_t i = 0; i < fv.size(); ++i)
    {
        if (i) os << ",";
        os << fv[i];
    }
    os << "]";
    return os;
}

} // namespace rfsim

#endif // FEATURE_VECTOR_H