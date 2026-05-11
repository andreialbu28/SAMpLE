#ifndef POWER_ENGINE_BASE_H
#define POWER_ENGINE_BASE_H

/******************************************************************************
 * @file    power_engine_base.h
 * @brief   Abstract interface that every power-prediction engine must satisfy.
 *
 * Both HMMOnlineEngine and ONNXPowerEngine implement this interface.
 * HMM_Estimator_TDF now holds a std::unique_ptr<IPowerEngine> so the
 * caller can swap engines at construction time with zero changes to the
 * TDF wiring in sc_main.
 *
 * Contract
 * --------
 *   predict(state)            – called BEFORE push_sample on each tick;
 *                               returns estimated power for the given state
 *                               name.  Must not modify any model weights.
 *
 *   push_sample(state, power) – ingest the ground-truth observation after
 *                               the prediction has been committed.
 *
 *   retrain_if_due()          – optional: run a training step if the engine
 *                               decides one is needed.  Returns true when a
 *                               training pass actually executed.  Engines
 *                               that use a static pre-trained model return
 *                               false unconditionally.
 *
 *   predict_next_state(state) – return the name of the most likely next
 *                               state (used for the next_state_id TDF
 *                               output).  Engines that have no transition
 *                               model should return the current state.
 *
 *   retrain_count()           – cumulative number of training steps that
 *                               have been executed.
 *****************************************************************************/

#include <string>

struct IPowerEngine
{
    virtual ~IPowerEngine() = default;

    virtual double      predict           (const std::string& state)         = 0;
    virtual void        push_sample       (const std::string& state,
                                           double power)                      = 0;
    virtual bool        retrain_if_due    ()                                  = 0;
    virtual std::string predict_next_state(const std::string& current) const  = 0;
    virtual int         retrain_count     () const                            = 0;
};

#endif // POWER_ENGINE_BASE_H