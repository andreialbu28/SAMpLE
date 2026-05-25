/******************************************************************************
 * @file    main_online.cpp
 * @brief   Example sc_main wiring an online predictor into the existing
 *          AMS_DataSource → OnlineEstimatorTDF<P> → Sink_TDF pipeline.
 *
 * This mirrors the structure of the RF/ARX/RFF mains already in the project.
 * Select the backend at the top via the MODEL macro (or adapt to your CLI).
 *
 * Build (adjust paths to your install — same flags as the existing pipeline):
 *
 *   g++ -std=c++14 -O2 \
 *       -I${SYSTEMC_HOME}/include -I${SYSTEMC_AMS_HOME}/include -Iinclude \
 *       src/main_online.cpp \
 *       -L${SYSTEMC_HOME}/lib-linux64     -lsystemc \
 *       -L${SYSTEMC_AMS_HOME}/lib-linux64 -lsystemc-ams \
 *       -o build/online_sim
 *
 * NOTE: online models need NO ONNX, NO artifacts beyond test_set.csv.
 *       There is no offline training phase — the model learns from the stream.
 *****************************************************************************/

#include "csv_loader.h"
#include "feature_vector.h"
#include "ams_data_source.h"
#include "sink_tdf.h"                 // your existing sink

#include "online_estimator_tdf.h"
#include "nlms_arx_predictor.h"
#include "ewrls_arx_predictor.h"
#include "hedge_ensemble_predictor.h"
#include "ghmm_regime_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <iostream>
#include <memory>
#include <string>
#include <vector>

// ── pick the backend here (or wire to argv) ────────────────────────────────
//   0 = NLMS-ARX     1 = EW-RLS-ARX     2 = Hedge-Ensemble     3 = GHMM-Regime
#ifndef MODEL
#define MODEL 1
#endif

int sc_main(int argc, char* argv[])
{
    // ── 1. paths / params (replace with your CLI or config loader) ─────────
    const std::string csv_path =
        (argc > 1) ? argv[1]
                   : "models/online/test_set.csv";
    const std::string target_col = "zone1_power";

    // Must match feature_vector.h ordering (kNumFeatures = 11)
    const std::vector<std::string> feature_names = {
        "temp_outdoor", "humidity", "wind_speed", "solar_rad", "rainfall",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"
    };

    const double timestep_s = 600.0;   // 10-minute Tetuan interval

    // ── 2. load test set ───────────────────────────────────────────────────
    std::vector<TestSample> samples =
        CSVLoader::load(csv_path, feature_names, target_col);

    // ── 3. build modules ───────────────────────────────────────────────────
    AMS_DataSource source("source", samples, timestep_s);

#if   MODEL == 0
    using Predictor = NLMSARXPredictor;
    auto predictor  = std::unique_ptr<Predictor>(new Predictor(
                          /*num_features*/ rfsim::kNumFeatures,
                          /*na*/ 4, /*mu*/ 0.5, /*norm_warmup*/ 16));
#elif MODEL == 1
    using Predictor = EWRLSARXPredictor;
    auto predictor  = std::unique_ptr<Predictor>(new Predictor(
                          rfsim::kNumFeatures,
                          /*na*/ 4, /*lambda*/ 0.999, /*delta*/ 1e-2,
                          /*norm_warmup*/ 16));
#elif MODEL == 2
    using Predictor = HedgeEnsemblePredictor;
    auto predictor  = std::unique_ptr<Predictor>(new Predictor(
                          rfsim::kNumFeatures,
                          /*eta*/ 1.0, /*daily_lag*/ 144, /*weekly_lag*/ 1008,
                          /*hour_sin_idx*/ 5, /*hour_cos_idx*/ 6));
#else
    using Predictor = GHMMRegimePredictor;
    auto predictor  = std::unique_ptr<Predictor>(new Predictor(
                          rfsim::kNumFeatures,
                          /*num_states*/ 3, /*na*/ 3, /*mu_step*/ 0.4,
                          /*norm_warmup*/ 24));
#endif

    OnlineEstimatorTDF<Predictor> estimator(
        "estimator", std::move(predictor), timestep_s);

    Sink_TDF sink("sink", /* your sink's constructor args */);

    // ── 4. signals ─────────────────────────────────────────────────────────
    sca_tdf::sca_signal<rfsim::FeatureVector> sig_features;
    sca_tdf::sca_signal<double>               sig_truth;
    sca_tdf::sca_signal<bool>                 sig_valid;
    sca_tdf::sca_signal<double>               sig_pred;
    sca_tdf::sca_signal<double>               sig_truth_out;
    sca_tdf::sca_signal<double>               sig_abserr;
    sca_tdf::sca_signal<bool>                 sig_ready;

    // ── 5. wiring (identical port contract to ARX/RFF) ─────────────────────
    source.features_out(sig_features);
    source.ground_truth_out(sig_truth);
    source.valid_out(sig_valid);

    estimator.features_in(sig_features);
    estimator.ground_truth_in(sig_truth);
    estimator.valid_in(sig_valid);
    estimator.prediction_out(sig_pred);
    estimator.ground_truth_out(sig_truth_out);
    estimator.abs_error_out(sig_abserr);
    estimator.ready_out(sig_ready);

    sink.prediction_in(sig_pred);
    sink.ground_truth_in(sig_truth_out);
    sink.abs_error_in(sig_abserr);
    sink.ready_in(sig_ready);

    // ── 6. run ─────────────────────────────────────────────────────────────
    std::cout << "[main] online backend = "
              << estimator.predictor()->backend_name() << "\n";

    sc_core::sc_start();

    std::cout << "[main] predicted " << estimator.num_predicted()
              << " samples, warm-up ticks " << estimator.ticks_warmup() << "\n";

    return 0;
}