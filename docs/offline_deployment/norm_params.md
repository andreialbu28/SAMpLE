# feature_vector.h

**Namespace:** `mlsim`

Runtime-sized payload type for the TDF signals that carry feature data between
`AMS_DataSource` and `ML_Estimator_TDF`.

## Why not a fixed-size array?

The original design used `std::array<double, kNumFeatures>` with a compile-time
constant. This locked the binary to one feature dimensionality — changing the model
required a recompile with a different `kNumFeatures`.

`FeatureVector` wraps a `std::vector<double>` sized at construction from the artifact
files. The binary adapts to any dimensionality at runtime.

## SystemC-AMS requirements

SystemC-AMS requires the TDF signal payload type to satisfy:

| Requirement | Implementation |
|-------------|----------------|
| Default-constructible | `FeatureVector()` → empty vector |
| Copy-constructible | Compiler-generated copy ctor |
| `operator==` | Element-wise comparison |
| `operator<<` | ADL-visible stream operator (for tracing) |

All four are provided.

## Interface

```cpp
namespace mlsim {

class FeatureVector {
public:
    explicit FeatureVector(std::size_t n = 0);   // n=0 for default construct
    FeatureVector(std::vector<double> data);

    double&       operator[](std::size_t i);
    const double& operator[](std::size_t i) const;
    std::size_t   size() const;
    bool          empty() const;

    bool operator==(const FeatureVector& o) const;

    // ADL-visible (required by SystemC-AMS tracer)
    friend std::ostream& operator<<(std::ostream&, const FeatureVector&);

private:
    std::vector<double> data_;
};

} // namespace mlsim
```