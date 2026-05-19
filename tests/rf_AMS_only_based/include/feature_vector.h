#ifndef FEATURE_VECTOR_H
#define FEATURE_VECTOR_H

/******************************************************************************
 * @file    feature_vector.h
 * @brief   Wrapper struct used as the payload of multi-feature TDF signals.
 *
 * Why a dedicated type instead of std::vector<double>
 * ---------------------------------------------------
 * SystemC-AMS internally instantiates a tracing helper for every
 * sca_tdf::sca_signal<T>:
 *
 *     sca_util::sca_implementation::print_value(ostream&, const T&)
 *
 * which calls `ostr << value`. For T = std::vector<double>:
 *
 *   1. there is no standard operator<< for vectors;
 *   2. adding overloads in namespace std is undefined behaviour;
 *   3. an overload in the global namespace is *not* found by ADL inside
 *      sca_util::sca_implementation::print_value because both ostream and
 *      std::vector live in std, so ADL only looks in std and the global
 *      namespace's operator<< is hidden by SFINAE-disabled std overloads.
 *
 * The clean, standard-compliant fix is to define the payload as a
 * user-defined type sitting in *our* namespace. ADL then finds the
 * operator<< that is sibling to the type, regardless of where the
 * tracing helper is instantiated. This is the Right Way.
 *
 * Feature set (must match FEATURE_COLS in train_rf.py exactly)
 * -------------------------------------------------------------
 *  0  temp_outdoor
 *  1  humidity
 *  2  wind_speed
 *  3  solar_rad
 *  4  rainfall
 *  5  hour_sin
 *  6  hour_cos
 *  7  dow_sin
 *  8  dow_cos
 *  9  month_sin   <- seasonal feature, replaces former zone2_power slot
 * 10  month_cos   <- seasonal feature, replaces former zone3_power slot
 *
 * zone2_power and zone3_power have been removed: they were not available
 * at real prediction time and constituted data leakage.
 *****************************************************************************/

#include <array>
#include <cstddef>
#include <ostream>

namespace rfsim
{

// Number of features carried by the signal.
// Must match len(FEATURE_COLS) in train_rf.py and len(kFeatureCols) in main.cpp.
constexpr std::size_t kNumFeatures = 11;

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