#ifndef LINEAR_REGRESSION_MODEL_H
#define LINEAR_REGRESSION_MODEL_H

/******************************************************************************
 * @file    linear_regression_model.h
 * @brief   Linear Regression as an IMLModel implementation.
 *
 * Reference implementation that demonstrates how to wrap an algorithm
 * to plug it into the framework.
 *
 * Algorithm: closed-form OLS via normal equations (theta = (X^T X)^-1 X^T y),
 * with optional gradient descent fallback if num_features is large.
 *
 * Capabilities:
 *   - supports_training()    -> true (online/offline both work)
 *   - requires_window()      -> false (instantaneous predictions)
 *   - required_window_size() -> 1
 *
 * Hyperparameters (read from ModelParams):
 *   - "use_gradient_descent" (bool, default false)
 *   - "alpha"                (double, default 0.01) - learning rate
 *   - "iters"                (int, default 1000)    - GD iterations
 *   - "add_intercept"        (bool, default true)   - prepend bias column
 *****************************************************************************/

#include "core/i_ml_model.h"

#include <eigen3/Eigen/Dense>
#include <iostream>
#include <stdexcept>

class LinearRegressionModel : public IMLModel
{
public:
    LinearRegressionModel() = default;

    // -------------------------------------------------------------------------
    // IMLModel interface
    // -------------------------------------------------------------------------

    bool train(const Dataset& data, const ModelParams& params) override
    {
        if (!data.valid())
        {
            std::cerr << "[LinReg] Invalid dataset.\n";
            return false;
        }
        if (data.targets_num.size() != data.num_samples())
        {
            std::cerr << "[LinReg] targets_num size mismatch.\n";
            return false;
        }

        add_intercept_  = params.get_bool  ("add_intercept", true);
        bool use_gd     = params.get_bool  ("use_gradient_descent", false);
        double alpha    = params.get_double("alpha", 0.01);
        int    iters    = params.get_int   ("iters", 1000);

        // Build X and y as Eigen objects
        const int N = static_cast<int>(data.num_samples());
        const int F = static_cast<int>(data.num_features());
        const int cols = add_intercept_ ? F + 1 : F;

        Eigen::MatrixXd X(N, cols);
        Eigen::VectorXd y(N);

        for (int i = 0; i < N; ++i)
        {
            int c = 0;
            if (add_intercept_) X(i, c++) = 1.0;
            for (int j = 0; j < F; ++j) X(i, c++) = data.features[i][j];
            y(i) = data.targets_num[i];
        }

        // Solve theta
        if (use_gd)
        {
            theta_ = Eigen::VectorXd::Zero(cols);
            for (int it = 0; it < iters; ++it)
            {
                Eigen::VectorXd grad = X.transpose() * (X * theta_ - y) / N;
                theta_ -= alpha * grad;
            }
        }
        else
        {
            // Closed-form OLS using a numerically stable solver
            theta_ = X.colPivHouseholderQr().solve(y);
        }

        num_features_in_ = F;
        trained_         = true;

        std::cout << "[LinReg] Trained on " << N << " samples, "
                  << F << " features"
                  << (add_intercept_ ? " (+ intercept)" : "")
                  << ".\n";
        return true;
    }

    bool is_ready() const override { return trained_; }

    std::vector<double> predict(
        const std::vector<std::vector<double>>& input) override
    {
        if (!trained_)
        {
            std::cerr << "[LinReg] predict() called before train().\n";
            return {};
        }
        if (input.size() != 1)
        {
            std::cerr << "[LinReg] expects window_size=1, got "
                      << input.size() << ".\n";
            return {};
        }
        if (static_cast<int>(input[0].size()) != num_features_in_)
        {
            std::cerr << "[LinReg] expected " << num_features_in_
                      << " features, got " << input[0].size() << ".\n";
            return {};
        }

        const int cols = add_intercept_ ? num_features_in_ + 1 : num_features_in_;
        Eigen::VectorXd x(cols);
        int c = 0;
        if (add_intercept_) x(c++) = 1.0;
        for (int j = 0; j < num_features_in_; ++j) x(c++) = input[0][j];

        return { x.dot(theta_) };
    }

    bool supports_training()    const override { return true;  }
    bool requires_window()      const override { return false; }
    int  required_window_size() const override { return 1;     }
    int  num_features_in()      const override { return num_features_in_; }
    int  num_outputs()          const override { return 1; }

    std::string name() const override { return "LinearRegression"; }

private:
    Eigen::VectorXd theta_;
    int             num_features_in_ = 0;
    bool            trained_         = false;
    bool            add_intercept_   = true;
};

#endif // LINEAR_REGRESSION_MODEL_H