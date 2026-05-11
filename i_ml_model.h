#ifndef I_ML_MODEL_H
#define I_ML_MODEL_H

/******************************************************************************
 * @file    i_ml_model.h
 * @brief   Abstract interface for ML models in the SystemC-AMS framework.
 *
 * This is the SINGLE EXTENSION POINT of the framework.
 * Any new ML model must implement this interface to be usable as a
 * SystemC-AMS block.
 *
 * Design choices (documented for paper Section 3.2):
 *
 *   - predict() takes vector<vector<double>> = [time_steps][features].
 *     Instantaneous models use time_steps=1; sequential models use N.
 *     Same signature works for both -> no special-casing in the TDF wrapper.
 *
 *   - predict() returns vector<double> -> supports scalar and multi-output
 *     models with a single signature.
 *
 *   - is_ready() handles warm-up: sequential models return false until their
 *     internal window is full. The TDF wrapper substitutes a fallback value
 *     during warm-up. This avoids burying warm-up logic inside each model.
 *
 *   - Capability flags as individual methods (not a struct) keep call sites
 *     readable: if (model->supports_training()) { ... }.
 *
 *   - Errors as bool + log (not exceptions). A simulation that aborts via
 *     uncaught exception inside sc_start() is hard to debug; bool returns
 *     allow graceful degradation and clear error messages.
 *****************************************************************************/

#include "core/dataset.h"
#include "core/model_params.h"

#include <string>
#include <vector>

class IMLModel
{
public:
    virtual ~IMLModel() = default;

    // -------------------------------------------------------------------------
    // Lifecycle
    // -------------------------------------------------------------------------

    /**
     * @brief Train the model on the provided dataset.
     *
     * Synchronous (blocking) call. Intended to be invoked once during
     * SystemC-AMS module initialize() before sc_start().
     *
     * @return true on success, false on any failure (with stderr log).
     *
     * Models that cannot be trained (e.g. ONNXModel which is pretrained)
     * MUST return false and log a clear message. The caller is expected
     * to check supports_training() first.
     */
    virtual bool train(const Dataset& data, const ModelParams& params) = 0;

    /**
     * @brief Persist trained parameters to disk.
     * Optional: models can return false if not implemented.
     */
    virtual bool save(const std::string& path) const { (void)path; return false; }

    /**
     * @brief Load trained parameters from disk.
     * Optional: models can return false if not implemented.
     */
    virtual bool load(const std::string& path) { (void)path; return false; }

    // -------------------------------------------------------------------------
    // Inference
    // -------------------------------------------------------------------------

    /**
     * @brief Returns true when predict() can produce meaningful output.
     *
     * Sequential models (LSTM, HMM with history) return false until their
     * internal buffer / state is sufficiently warmed up.
     * Instantaneous models (LinearRegression) always return true after
     * train() has succeeded.
     */
    virtual bool is_ready() const = 0;

    /**
     * @brief Run inference on a single input.
     *
     * @param input Shape [time_steps][features].
     *              - For instantaneous models: time_steps == 1.
     *              - For sequential models: time_steps == required_window_size().
     *
     * @return Predicted output(s). Shape [num_outputs()].
     *
     * Behavior on failure: returns empty vector and logs to stderr.
     * Callers should check the return size before using.
     */
    virtual std::vector<double> predict(
        const std::vector<std::vector<double>>& input) = 0;

    // -------------------------------------------------------------------------
    // Capability introspection
    // -------------------------------------------------------------------------

    virtual bool supports_training()      const = 0;
    virtual bool requires_window()        const = 0;
    virtual int  required_window_size()   const = 0;  // 1 for instantaneous
    virtual int  num_features_in()        const = 0;
    virtual int  num_outputs()            const = 0;

    // -------------------------------------------------------------------------
    // Diagnostics
    // -------------------------------------------------------------------------

    virtual std::string name() const = 0;
};

#endif // I_ML_MODEL_H