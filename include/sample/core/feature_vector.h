#ifndef SAMPLE_CORE_FEATURE_VECTOR_H
#define SAMPLE_CORE_FEATURE_VECTOR_H

/**
 * @file  feature_vector.h
 * @brief Payload of the `features` port of sample::MLModule.
 *
 * A runtime-sized vector of doubles that satisfies what SystemC-AMS requires
 * from a TDF signal type: default/copy constructible, comparable, and
 * printable through an ADL-visible operator<< (used by the tracing helpers).
 */

#include <cstddef>
#include <initializer_list>
#include <ostream>
#include <utility>
#include <vector>

namespace sample {

class FeatureVector
{
public:
    FeatureVector() = default;
    explicit FeatureVector(std::size_t n) : data_(n, 0.0) {}
    explicit FeatureVector(std::vector<double> v) : data_(std::move(v)) {}
    FeatureVector(std::initializer_list<double> v) : data_(v) {}

    double&       operator[](std::size_t i)       { return data_[i]; }
    const double& operator[](std::size_t i) const { return data_[i]; }

    std::size_t size()  const noexcept { return data_.size(); }
    bool        empty() const noexcept { return data_.empty(); }

    std::vector<double>::iterator       begin()       noexcept { return data_.begin(); }
    std::vector<double>::iterator       end()         noexcept { return data_.end(); }
    std::vector<double>::const_iterator begin() const noexcept { return data_.begin(); }
    std::vector<double>::const_iterator end()   const noexcept { return data_.end(); }

    const std::vector<double>& values() const noexcept { return data_; }

    bool operator==(const FeatureVector& o) const noexcept { return data_ == o.data_; }
    bool operator!=(const FeatureVector& o) const noexcept { return data_ != o.data_; }

private:
    std::vector<double> data_;
};

inline std::ostream& operator<<(std::ostream& os, const FeatureVector& fv)
{
    os << "[";
    for (std::size_t i = 0; i < fv.size(); ++i)
        os << (i ? "," : "") << fv[i];
    return os << "]";
}

} // namespace sample

#endif // SAMPLE_CORE_FEATURE_VECTOR_H
