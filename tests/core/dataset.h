#ifndef DATASET_H
#define DATASET_H

/******************************************************************************
 * @file    dataset.h
 * @brief   Uniform data container passed to IMLModel::train().
 *
 * Holds:
 *   - features:      matrix [N samples x F features], numeric
 *   - targets_num:   vector [N], numeric (regression)
 *   - targets_cat:   vector [N], categorical labels (HMM, classification)
 *   - feature_names: column labels (for diagnostics and ONNX input mapping)
 *   - target_name:   target column label
 *
 * A model uses whichever target field it needs:
 *   - LinearRegressionModel  -> targets_num
 *   - HMMModel               -> targets_cat (and uses features as observations)
 *   - ONNXModel              -> targets_num (training not supported anyway)
 *****************************************************************************/

#include <string>
#include <vector>

struct Dataset
{
    std::vector<std::vector<double>> features;     // [N][F]
    std::vector<double>              targets_num;  // [N]
    std::vector<std::string>         targets_cat;  // [N]
    std::vector<std::string>         feature_names;
    std::string                      target_name;

    size_t num_samples()  const { return features.size(); }
    size_t num_features() const { return features.empty() ? 0 : features[0].size(); }

    bool valid() const
    {
        if (features.empty()) return false;
        const size_t F = features[0].size();
        for (const auto& row : features)
            if (row.size() != F) return false;
        return true;
    }
};

#endif // DATASET_H