#ifndef SAMPLE_ONLINE_LEARNER_H
#define SAMPLE_ONLINE_LEARNER_H

/**
 * @file  learner.h
 * @brief ILearner — native C++ online learner used by the "online" backend.
 *
 * Learners keep their own state (lag buffers, normalisers, parameters).
 * sample::online::OnlineModel adapts them to sample::IMLModel:
 *
 *   push(features) → ready()? → predict() → update(ground truth)
 *
 * update() is always called after predict() for the same tick, so every
 * reported prediction is strictly one step ahead.
 */

#include <string>
#include <vector>

namespace sample {
namespace online {


struct ILearner
{
    virtual ~ILearner() = default;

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
     * @brief Incremental learning step with the observed target of this tick.
     *        Also called during warm-up, to fill lag buffers and normalisers.
     */
    virtual void update(double y_true) = 0;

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

} // namespace online
} // namespace sample

#endif // SAMPLE_ONLINE_LEARNER_H
