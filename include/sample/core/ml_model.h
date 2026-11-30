#ifndef SAMPLE_CORE_ML_MODEL_H
#define SAMPLE_CORE_ML_MODEL_H

/**
 * @file  ml_model.h
 * @brief IMLModel — the single interface through which the TDF primitive
 *        (sample::MLModule) talks to every model, whatever its backend.
 *
 * Contract (one call sequence per TDF activation):
 *
 *   1. the module appends the current feature vector to a sliding window and,
 *      once it holds required_window_size() vectors, calls predict(window);
 *   2. if ready() is true the returned value is a valid one-step-ahead
 *      prediction of the target at the current tick;
 *   3. if supports_training() is true, the module then calls update(target)
 *      with the ground truth of the same tick (strictly after predict, so the
 *      model never sees the value it is asked to predict).
 *
 * An ONNX-exported Random Forest and a native online learner are therefore
 * indistinguishable from the simulation's point of view.
 */

#include "feature_vector.h"

#include <cstddef>
#include <deque>
#include <string>

namespace sample {

/** Past feature vectors, oldest first; size() == required_window_size(). */
using Window = std::deque<FeatureVector>;

class IMLModel
{
public:
    virtual ~IMLModel() = default;

    // ── interface defined in the SAMpLE paper ────────────────────────────

    /** Feature vectors the model needs per prediction (1 = current tick only). */
    virtual std::size_t required_window_size() const = 0;

    /** Map the window of past feature vectors to the prediction for this tick. */
    virtual double predict(const Window& window) = 0;

    /** Incremental parameter step against the ground truth of this tick. */
    virtual void update(double /*target*/) {}

    /** Whether update() adapts the model (online training in the simulation). */
    virtual bool supports_training() const { return false; }

    // ── extensions ───────────────────────────────────────────────────────

    /** Model-internal warm-up (e.g. normalisers, lag buffers) is complete. */
    virtual bool ready() const { return true; }

    /**
     * Autoregressive models use past targets. When no ground truth is
     * available (free-running forecast) they are fed their own prediction
     * through update(); other models are not updated.
     */
    virtual bool is_autoregressive() const { return false; }

    /** Number of features expected in each vector of the window. */
    virtual std::size_t num_features() const = 0;

    /** Human-readable name, e.g. "EW-RLS-ARX" or "ONNX (rf_model.onnx)". */
    virtual std::string name() const = 0;
};

} // namespace sample

#endif // SAMPLE_CORE_ML_MODEL_H
