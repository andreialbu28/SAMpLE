#ifndef BASE_PREDICTOR_H
#define BASE_PREDICTOR_H

/******************************************************************************
 * @file    base_predictor.h
 * @brief   Abstract predictor interface shared by all ML backends.
 *
 * Any new model (RF, LSTM, XGBoost, ARX …) must implement this interface
 * so it can be owned by the TDF estimator modules via unique_ptr<IPredictor>.
 *
 * Design notes
 * ------------
 * The interface is intentionally minimal and framework-agnostic:
 *   - No SystemC types, no ONNX types, no torch types.
 *   - push() / ready() / predict() map to the most general inference contract:
 *       single-step models (RF, XGB) call push() once then predict() once.
 *       sequence models (LSTM, TCN) accumulate ticks until ready() returns true.
 *   - Single-step models should always return ready() = true after the first
 *     push(), so the TDF estimator can treat all backends uniformly.
 *
 * Usage pattern in the TDF estimator's processing() method:
 * ----------------------------------------------------------
 *   predictor_->push(scratch_);          // one feature vector per tick
 *   if (!predictor_->ready()) { ... }    // emit zeros + ready=false
 *   double pred = predictor_->predict(); // denormalised output in Watts
 *
 * Thread safety
 * -------------
 * Implementations are not required to be thread-safe. The SystemC-AMS
 * scheduler is single-threaded, so no locking is needed.
 *****************************************************************************/

#include <string>
#include <vector>

struct IPredictor
{
    virtual ~IPredictor() = default;

    // ------------------------------------------------------------------
    // Core inference contract
    // ------------------------------------------------------------------

    /**
     * @brief Push one raw (un-normalised) feature vector.
     *
     * For single-step models the call is a no-op internally; the vector
     * is stored and used on the next predict() call.
     * For sequence models it is appended to a sliding window.
     *
     * @param raw  Un-normalised feature values, length == num_features().
     */
    virtual void push(const std::vector<double>& raw) = 0;

    /**
     * @brief True when enough data has been accumulated for inference.
     *
     * Single-step models: always true after the first push().
     * Sequence models:    true only after seq_len pushes.
     */
    virtual bool ready() const = 0;

    /**
     * @brief Run inference on the current input state.
     *
     * Must only be called when ready() == true.
     *
     * @return Denormalised prediction in the original unit (Watts).
     */
    virtual double predict() = 0;

    /**
     * @brief Return the last computed prediction (used for tick replay).
     *
     * Called on invalid ticks (valid_in == false) to fill TDF output ports
     * without running new inference.
     */
    virtual double last_prediction() const = 0;

    /**
     * @brief True for models that maintain an internal y(t) history buffer.
     *
     * Controls closed-loop feedback during the forecast horizon: autoregressive
     * models need update(pred) to fill y_hist_ for the next step; non-AR models
     * (pure feature → target maps) must NOT receive it or their weights corrupt.
     */
    virtual bool is_autoregressive() const { return false; }

    
    // ------------------------------------------------------------------
    // Metadata
    // ------------------------------------------------------------------

    /** Number of features expected per push() call. */
    virtual int num_features() const = 0;

    /**
     * @brief Human-readable backend name for logging (e.g. "RF", "LSTM").
     *
     * Default implementation returns "unknown". Override in each backend.
     */
    virtual std::string backend_name() const { return "unknown"; }
};

#endif // BASE_PREDICTOR_H