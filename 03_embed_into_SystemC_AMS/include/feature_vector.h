#ifndef FEATURE_VECTOR_H
#define FEATURE_VECTOR_H

/******************************************************************************
 * @file    feature_vector.h
 * @brief   Runtime-sized feature vector for sca_tdf::sca_signal<T> payloads.
 *
 * Design rationale
 * ----------------
 * The original version used std::array<double, kNumFeatures> where
 * kNumFeatures was a compile-time constant (11).  That made the entire
 * SystemC-AMS pipeline specific to one feature set at build time.
 *
 * This version stores data in a std::vector<double>, sized at construction.
 * The dimension is set once by AMS_DataSource (which receives n_features from
 * the CLI / artifact files) and never changes during a simulation run.
 *
 * SystemC-AMS sca_signal<T> requirements satisfied:
 *   - DefaultConstructible  : FeatureVector()  → empty vector (size 0)
 *   - CopyConstructible     : std::vector copy semantics
 *   - operator==            : element-wise comparison (required by TDF delta)
 *   - operator<<            : required by the AMS tracing helper
 *
 * Namespace: mlsim  (replaces rfsim — model-agnostic)
 ******************************************************************************/

#include <cstddef>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace mlsim
{

class FeatureVector
{
public:
    // DefaultConstructible (required by sca_signal<T>)
    FeatureVector() = default;

    // Construct a zero-filled vector of size n
    explicit FeatureVector(std::size_t n) : data_(n, 0.0) {}

    // Construct from an existing vector (e.g. from CSVLoader)
    explicit FeatureVector(std::vector<double> v) : data_(std::move(v)) {}

    // Element access
    double&       operator[](std::size_t i)       { return data_[i]; }
    const double& operator[](std::size_t i) const { return data_[i]; }

    std::size_t size() const noexcept { return data_.size(); }
    bool        empty() const noexcept { return data_.empty(); }

    auto begin()       noexcept { return data_.begin(); }
    auto end()         noexcept { return data_.end(); }
    auto begin() const noexcept { return data_.begin(); }
    auto end()   const noexcept { return data_.end(); }

    const std::vector<double>& raw() const noexcept { return data_; }

    // Required by SystemC-AMS TDF delta / signal comparison
    bool operator==(const FeatureVector& o) const noexcept
    {
        return data_ == o.data_;
    }
    bool operator!=(const FeatureVector& o) const noexcept
    {
        return !(*this == o);
    }

private:
    std::vector<double> data_;
};

// ADL-visible operator<< — found by the SystemC-AMS tracing helper
// regardless of the namespace it is instantiated in.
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

} // namespace mlsim

#endif // FEATURE_VECTOR_H