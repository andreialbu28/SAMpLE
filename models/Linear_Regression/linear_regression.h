#ifndef LINEAR_REGRESSION_H
#define LINEAR_REGRESSION_H

#include <eigen3/Eigen/Dense>
#include <tuple>
#include <vector>

class LinearRegression {
public:
    LinearRegression() = default;

    double OLS_Cost(const Eigen::MatrixXd& X, const Eigen::VectorXd& y, const Eigen::VectorXd& theta) const;

    std::tuple<Eigen::VectorXd, std::vector<double>>
    
    GradientDescent(const Eigen::MatrixXd& X,
                    const Eigen::VectorXd& y,
                    Eigen::VectorXd theta,
                    double alpha,
                    int iters) const;

    double RSquared(const Eigen::VectorXd& y,
                    const Eigen::VectorXd& y_hat) const;
};

// ─────────────────────────────────────────────

double LinearRegression::OLS_Cost(const Eigen::MatrixXd& X,
                                  const Eigen::VectorXd& y,
                                  const Eigen::VectorXd& theta) const {
    Eigen::VectorXd error = X * theta - y;
    return error.squaredNorm() / (2.0 * X.rows());
}

// ─────────────────────────────────────────────

std::tuple<Eigen::VectorXd, std::vector<double>>
LinearRegression::GradientDescent(const Eigen::MatrixXd& X,
                                  const Eigen::VectorXd& y,
                                  Eigen::VectorXd theta,
                                  double alpha,
                                  int iters) const {

    std::vector<double> cost;
    cost.reserve(iters + 1);

    int m = X.rows();

    for (int i = 0; i < iters; ++i) {
        Eigen::VectorXd error = X * theta - y;

        // Vectorized gradient update (MUCH faster)
        theta -= (alpha / m) * (X.transpose() * error);

        cost.push_back(OLS_Cost(X, y, theta));
    }

    return {theta, cost};
}

// ─────────────────────────────────────────────

double LinearRegression::RSquared(const Eigen::VectorXd& y,
                                  const Eigen::VectorXd& y_hat) const {
    double ss_res = (y - y_hat).squaredNorm();
    double ss_tot = (y.array() - y.mean()).square().sum();

    return 1.0 - (ss_res / ss_tot);
}

#endif