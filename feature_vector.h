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
 * tracing helper is instantiated.
 *
 * Feature set (must match FEATURE_COLS in train_lstm.py exactly)
 * --------------------------------------------------------------
 *  0  current_A        Corrected current in Amps
 *  1  power_W          Instantaneous power in Watts  (* used by Δ-power
 *                                                       estimator to
 *                                                       reconstruct P[t]
 *                                                       from the predicted
 *                                                       Δ — see
 *                                                       lstm_estimator_tdf.h)
 *  2  status_at_work   1.0 = "At Work", 0.0 = "Not at Work"
 *
 * voltage_V is dropped from the feature set in v2: it's a constant 5V on
 * this dataset (the Tetuan-style RF model used voltage too because it
 * varied; here it doesn't), so it carries zero information and the
 * StandardScaler would have to fall back to std=1.
 *
 * Note: status_at_work is BOTH a feature (used as input alongside I/P)
 * AND a prediction target. The estimator predicts the status one step
 * ahead from the windowed input that includes the current status.
 *****************************************************************************/

#include <array>
#include <cstddef>
#include <ostream>

namespace rfsim   // namespace name kept from previous project
{

// Number of features carried by the signal.
// Must match len(FEATURE_COLS) in train_lstm.py and len(kFeatureCols) in main.cpp.
constexpr std::size_t kNumFeatures = 3;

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