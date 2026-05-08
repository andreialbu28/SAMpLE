/******************************************************************************
 * @file    main_minimal.cpp
 * @brief   Minimal example: framework usage in sc_main.
 *
 * Shows the entire flow:
 *   1. Build a Dataset (here from CSV; in real code, use CSV_reader).
 *   2. Choose a model (LinearRegressionModel here).
 *   3. Train it.
 *   4. Hand it to MLEstimator_TDF.
 *   5. Run the simulation.
 *
 * To swap to HMM or ONNX, only the model construction line changes.
 * The rest of the file is identical.
 *****************************************************************************/

#include "core/dataset.h"
#include "core/model_params.h"
#include "models/native/linear_regression_model.h"
#include "systemc_ams_module/ml_estimator_tdf.h"

#include <systemc-ams.h>
#include <memory>

int sc_main(int /*argc*/, char* /*argv*/[])
{
    // --- 1. Build dataset (replace with CSV_reader in production) -----------
    Dataset data;
    data.feature_names = { "x1", "x2" };
    data.target_name   = "y";
    data.features      = { {1.0, 2.0}, {2.0, 3.0}, {3.0, 5.0}, {4.0, 7.0} };
    data.targets_num   = { 5.0, 8.0, 13.0, 19.0 };

    // --- 2. Choose model ----------------------------------------------------
    auto model = std::make_unique<LinearRegressionModel>();

    // --- 3. Train -----------------------------------------------------------
    ModelParams params;
    params.set_bool("add_intercept", true);
    if (!model->train(data, params))
    {
        std::cerr << "Training failed.\n";
        return 1;
    }

    // --- 4. Build the AMS module with the trained model ---------------------
    sca_tdf::sca_signal<double> sig_in("sig_in");
    sca_tdf::sca_signal<double> sig_out("sig_out");
    sca_tdf::sca_signal<bool>   sig_ready("sig_ready");

    MLEstimator_TDF estimator("estimator",
                              std::move(model),
                              /*timestep_seconds=*/1.0,
                              /*fallback=*/0.0);
    // (You'd also need a stimulus generator + sink here; omitted for brevity.)
    estimator.feature_in    (sig_in);
    estimator.prediction_out(sig_out);
    estimator.ready_out     (sig_ready);

    // --- 5. Run -------------------------------------------------------------
    sc_core::sc_start(10.0, sc_core::SC_SEC);
    return 0;
}