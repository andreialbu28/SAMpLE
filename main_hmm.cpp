/******************************************************************************
 * @file    main_hmm_dvcon.cpp
 * @brief   DVCon power profiling case study using HMMModel.
 *
 * Compare with main_minimal.cpp: ONLY the model construction line differs.
 * Everything else (signals, TDF binding, sc_start) is identical.
 *
 * This is the central paper claim demonstrated:
 *   "Swapping ML models requires no changes to the SystemC-AMS layer."
 *****************************************************************************/

#include "core/dataset.h"
#include "core/model_params.h"
#include "models/native/hmm/hmm_model.h"
#include "systemc_ams_module/ml_estimator_tdf.h"
#include "io/csv_reader.h"          // your existing reader, adapted

#include <systemc-ams.h>
#include <memory>

int sc_main(int argc, char* argv[])
{
    if (argc < 2) { std::cerr << "Usage: " << argv[0] << " <csv>\n"; return 1; }
    const std::string csv_path = argv[1];

    // --- 1. Load dataset (CSV_reader returns a Dataset directly) ------------
    Dataset data;
    if (!CSV_reader::load(csv_path, data))
    {
        std::cerr << "Cannot load dataset.\n";
        return 1;
    }

    // --- 2. Choose HMM and configure its hyperparameters --------------------
    auto model = std::make_unique<HMMModel>();

    ModelParams params;
    params.set_int   ("num_bins",     50);
    params.set_int   ("max_iter",     100);
    params.set_double("tol",          1e-6);
    params.set_int   ("patience",     2);
    params.set_double("train_ratio",  0.8);
    params.set_int   ("sparse_min_n", 30);

    // --- 3. Train -----------------------------------------------------------
    if (!model->train(data, params)) return 1;

    model->print_parameters();   // HMM-specific diagnostics

    // --- 4. Build the TDF chain (IDENTICAL to the LinReg example) ----------
    sca_tdf::sca_signal<double> sig_state_idx;
    sca_tdf::sca_signal<double> sig_power_pred;
    sca_tdf::sca_signal<bool>   sig_ready;

    // Replay generator emits the state index as a double (HMM expects this).
    DatasetReplayGen replay("replay", data, /*Ts=*/1.0);

    // The fallback for the warm-up phase: empirical mean over the dataset.
    double emp_mean = 0.0;
    for (double p : data.targets_num) emp_mean += p;
    emp_mean /= data.targets_num.size();

    MLEstimator_TDF estimator("estimator",
                              std::move(model),
                              /*Ts=*/1.0,
                              /*fallback=*/emp_mean);

    EnergyIntegrator_TDF integrator("integrator", /*Ts=*/1.0);

    replay.state_idx_out  (sig_state_idx);
    estimator.feature_in  (sig_state_idx);
    estimator.prediction_out(sig_power_pred);
    estimator.ready_out   (sig_ready);
    integrator.power_in   (sig_power_pred);

    // --- 5. Run -------------------------------------------------------------
    sc_core::sc_start(static_cast<double>(data.targets_cat.size()),
                      sc_core::SC_SEC);

    integrator.print_report();
    return 0;
}