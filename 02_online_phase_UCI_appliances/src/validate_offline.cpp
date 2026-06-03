#include "../include/nlms_arx_predictor.h"
#include "../include/ewrls_arx_predictor.h"
#include "../include/hedge_ensemble_predictor.h"
#include "../include/ghmm_regime_predictor.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <string>

// Synthetic Tetuan-like signal: daily + weekly seasonality + AR(1) + noise.
// 11 exogenous features mimic temp/humidity/.../cyclical encodings.
struct Sample { std::vector<double> u; double y; };

static std::vector<Sample> make_data(std::size_t N)
{
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 300.0);
    std::vector<Sample> data;
    data.reserve(N);

    const int daily = 144;      // 24h @ 10min
    const int weekly = 1008;    // 7d
    double prev = 30000.0;

    for (std::size_t t = 0; t < N; ++t)
    {
        const double hour_ang = 2*M_PI*(static_cast<double>(t % daily))/daily;
        const double dow_ang  = 2*M_PI*(static_cast<double>((t/daily) % 7))/7.0;
        const double mon_ang  = 2*M_PI*(static_cast<double>((t/weekly) % 12))/12.0;

        // ground truth: base + daily swing + weekly swing + AR + noise
        double y = 30000.0
                 + 9000.0*std::sin(hour_ang - 1.2)      // daily peak afternoon
                 + 2500.0*std::sin(dow_ang)             // weekly pattern
                 + 4000.0*std::sin(mon_ang)             // seasonal
                 + 0.3*(prev - 30000.0)                 // autoregressive
                 + noise(rng);
        prev = y;

        std::vector<double> u(11);
        u[0] = 15.0 + 8.0*std::sin(mon_ang);   // temp
        u[1] = 60.0 + 20.0*std::cos(hour_ang); // humidity
        u[2] = 2.0;                            // wind
        u[3] = std::max(0.0, std::sin(hour_ang)); // solar
        u[4] = 0.0;                            // rain
        u[5] = std::sin(hour_ang);             // hour_sin  (idx 5)
        u[6] = std::cos(hour_ang);             // hour_cos  (idx 6)
        u[7] = std::sin(dow_ang);              // dow_sin
        u[8] = std::cos(dow_ang);              // dow_cos
        u[9] = std::sin(mon_ang);              // month_sin
        u[10]= std::cos(mon_ang);              // month_cos

        data.push_back({u, y});
    }
    return data;
}

template <typename P>
void run(const char* tag, P& pred, const std::vector<Sample>& data)
{
    // Evaluate on the *second half* (after warm-up + learning).
    double ss_res = 0.0, ss_tot = 0.0, sum_y = 0.0, sum_abs = 0.0;
    std::size_t neval = 0;
    const std::size_t eval_start = data.size() / 2;

    // first pass: mean of y over eval window
    for (std::size_t t = eval_start; t < data.size(); ++t) sum_y += data[t].y;
    const double mean_y = sum_y / static_cast<double>(data.size() - eval_start);

    for (std::size_t t = 0; t < data.size(); ++t)
    {
        pred.push(data[t].u);
        double yhat = 0.0;
        if (pred.ready()) yhat = pred.predict();
        if (pred.ready() && t >= eval_start)
        {
            const double e = yhat - data[t].y;
            ss_res += e*e;
            const double d = data[t].y - mean_y;
            ss_tot += d*d;
            sum_abs += std::fabs(e);
            ++neval;
        }
        pred.update(data[t].y);
    }

    const double r2  = (ss_tot > 0) ? 1.0 - ss_res/ss_tot : 0.0;
    const double mae = (neval>0) ? sum_abs/neval : 0.0;
    const double rmse= (neval>0) ? std::sqrt(ss_res/neval) : 0.0;
    std::printf("  %-16s  eval=%5zu  R2=%7.4f  RMSE=%8.1f  MAE=%8.1f\n",
                tag, neval, r2, rmse, mae);
}

int main()
{
    auto data = make_data(8000);
    std::printf("Synthetic Tetuan-like stream: %zu samples\n", data.size());
    std::printf("Online learning, evaluated on 2nd half:\n");

    { NLMSARXPredictor       p(11, 4, 0.5, 16);              run("NLMS-ARX", p, data); }
    { EWRLSARXPredictor      p(11, 4, 0.999, 1e-2, 16);      run("EW-RLS-ARX", p, data); }
    { HedgeEnsemblePredictor p(11, 1.0, 144, 1008, 5, 6);    run("Hedge-Ensemble", p, data); }
    { GHMMRegimePredictor    p(11, 3, 3, 0.4, 24);           run("GHMM-Regime", p, data); }

    return 0;
}