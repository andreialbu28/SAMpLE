#ifndef LSTM_FEATURE_VECTOR_H
#define LSTM_FEATURE_VECTOR_H

/******************************************************************************
 * @file    lstm_feature_vector.h
 * @brief   Fixed-size feature struct for the LSTM TDF signal bus.
 *
 * Same ADL rationale as feature_vector.h (RF pipeline). The type lives in
 * namespace lstmsim so its operator<< is found by ADL inside the SystemC-AMS
 * tracing helper without touching namespace std.
 *
 * Feature set — must match feature_columns in models/lstm/train_real.py:
 *  0  temp_outdoor
 *  1  humidity
 *  2  wind_speed
 *  3  solar_rad
 *  4  rainfall
 *  5  zone2_power   ← present in training CSV; replace with month_sin/cos
 *  6  zone3_power      for a leakage-free real-time deployment.
 *  7  hour_sin
 *  8  hour_cos
 *  9  dow_sin
 * 10  dow_cos
 *
 * kNumFeatures = 11 must equal len(feature_columns) in train_real.py.
 *****************************************************************************/

#include <array>
#include <cstddef>
#include <ostream>

namespace lstmsim
{

constexpr std::size_t kNumFeatures = 11;

struct LSTMFeatureVector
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

inline std::ostream& operator<<(std::ostream& os, const LSTMFeatureVector& fv)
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

} // namespace lstmsim

#endif // LSTM_FEATURE_VECTOR_H