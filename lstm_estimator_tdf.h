#ifndef LSTM_ESTIMATOR_TDF_H
#define LSTM_ESTIMATOR_TDF_H

/******************************************************************************
 * @file    lstm_estimator_tdf.h
 * @brief   Multi-task LSTM estimator as a single SystemC-AMS TDF module.
 *
 * Replacement of RF_Estimator_TDF for the windowed, dual-output LSTM:
 *
 *   inputs  (from AMS_DataSource)
 *     - features_in       : sca_in<FeatureVector>  current sample
 *     - truth_power_in    : sca_in<double>         current sample's power
 *     - truth_status_in   : sca_in<double>         current sample's status
 *     - valid_in          : sca_in<bool>
 *
 *   outputs (to Sink_TDF)
 *     - power_pred_out    : sca_out<double>        predicted ABSOLUTE power
 *     - status_pred_out   : sca_out<double>        predicted status (0/1)
 *     - status_prob_out   : sca_out<double>        sigmoid prob in [0,1]
 *     - truth_power_out   : sca_out<double>        ground truth at THIS tick
 *     - truth_status_out  : sca_out<double>        ground truth at THIS tick
 *     - power_abs_err_out : sca_out<double>        |pred_power - truth_power|
 *     - ready_out         : sca_out<bool>          true once warm-up has elapsed
 *
 * Inference protocol (one-step-ahead alignment)
 * ---------------------------------------------
 * Window covers samples [t-W, t-1] (the W most recent samples we've seen
 * BEFORE the current tick t). The LSTM predicts the value AT tick t.
 * We then compare that prediction to the truth_*_in we read AT tick t.
 *
 * Delta-power vs absolute-power models
 * ------------------------------------
 * If the model was trained to predict Δpower = P[t]-P[t-1] (the v2
 * default), the predictor returns Δpower in Watts and the estimator
 * reconstructs absolute power as
 *     P_pred[t] = P[t-1] + Δpower
 * where P[t-1] is the "previous observed power" — i.e. the power value
 * stored in the most recent sample we pushed into the ring buffer
 * (feature index kPowerFeatureIndex of that sample). For absolute-power
 * models the predictor's output is used directly.
 *
 * The choice is controlled at construction time via the `predicts_delta`
 * flag, which the caller derives from lstm_target_kind.txt.
 *
 * Ring-buffer life cycle:
 *   tick 0 .. W-1  : buffer is filling, ready=false. We push the current
 *                    sample into the buffer (after potentially using it as
 *                    a target — but predictions aren't valid yet).
 *   tick W onward  : we have W past samples; predict, compare to current
 *                    truth, then push current sample for the NEXT tick.
 *****************************************************************************/

#include "feature_vector.h"
#include "lstm_onnx_predictor.h"

#include <systemc-ams.h>
#include <systemc.h>

#include <cmath>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

SCA_TDF_MODULE(LSTM_Estimator_TDF)
{
public:
    // Inputs — from AMS_DataSource
    sca_tdf::sca_in<rfsim::FeatureVector> features_in;
    sca_tdf::sca_in<double>               truth_power_in;
    sca_tdf::sca_in<double>               truth_status_in;
    sca_tdf::sca_in<bool>                 valid_in;

    // Outputs — to Sink_TDF
    sca_tdf::sca_out<double> power_pred_out;
    sca_tdf::sca_out<double> status_pred_out;     // 0.0 or 1.0
    sca_tdf::sca_out<double> status_prob_out;     // sigmoid prob
    sca_tdf::sca_out<double> truth_power_out;
    sca_tdf::sca_out<double> truth_status_out;
    sca_tdf::sca_out<double> power_abs_err_out;
    sca_tdf::sca_out<bool>   ready_out;

    /**
     * @param predicts_delta     true  -> predictor returns Δpower in W;
     *                                    estimator adds prev observed P
     *                                    to reconstruct absolute prediction.
     *                           false -> predictor returns absolute P in W.
     * @param power_feature_idx  Index of the absolute-power feature inside
     *                           a FeatureVector. Used (only when
     *                           predicts_delta=true) to pull P[t-1] from
     *                           the most recently pushed ring slot.
     *                           Must be < rfsim::kNumFeatures.
     */
    LSTM_Estimator_TDF(sc_core::sc_module_name             name,
                       std::unique_ptr<LSTMOnnxPredictor>  predictor,
                       int                                 window_size,
                       double                              timestep_seconds,
                       bool                                predicts_delta,
                       std::size_t                         power_feature_idx)
      : sca_module(name),
        features_in      ("features_in"),
        truth_power_in   ("truth_power_in"),
        truth_status_in  ("truth_status_in"),
        valid_in         ("valid_in"),
        power_pred_out   ("power_pred_out"),
        status_pred_out  ("status_pred_out"),
        status_prob_out  ("status_prob_out"),
        truth_power_out  ("truth_power_out"),
        truth_status_out ("truth_status_out"),
        power_abs_err_out("power_abs_err_out"),
        ready_out        ("ready_out"),
        predictor_(std::move(predictor)),
        window_size_(window_size),
        ts_(timestep_seconds),
        predicts_delta_(predicts_delta),
        power_feature_idx_(power_feature_idx)
    {
        if (window_size_ <= 0)
            throw std::runtime_error("LSTM_Estimator_TDF: window_size must be > 0");
        if (power_feature_idx_ >= rfsim::kNumFeatures)
            throw std::runtime_error(
                "LSTM_Estimator_TDF: power_feature_idx out of range");

        ring_.assign(static_cast<size_t>(window_size_), rfsim::FeatureVector{});
        flat_window_.assign(
            static_cast<size_t>(window_size_) * rfsim::kNumFeatures, 0.0);
    }

    void set_attributes() override
    {
        set_timestep(sca_core::sca_time(ts_, sc_core::SC_SEC));
    }

    void initialize() override
    {
        std::cout << "[LSTM_Estimator] active, timestep=" << ts_
                  << " s, window=" << window_size_
                  << ", target=" << (predicts_delta_ ? "Δpower" : "absolute power")
                  << "\n";
        if (predicts_delta_)
            std::cout << "[LSTM_Estimator] reconstructing P[t] = P[t-1] + Δpower; "
                      << "power_feature_idx=" << power_feature_idx_ << "\n";
        if (predictor_)
            std::cout << "[LSTM_Estimator] predictor "
                      << predictor_->num_features() << " features, "
                      << "W=" << predictor_->window_size() << "\n";
    }

    void processing() override
    {
        const rfsim::FeatureVector fv     = features_in    .read();
        const double               truthP = truth_power_in .read();
        const double               truthS = truth_status_in.read();
        const bool                 valid  = valid_in       .read();

        if (!valid)
        {
            // Replay last valid prediction so sink's "repeated" detection
            // works; mark ready=false.
            power_pred_out   .write(last_abs_power_pred_);
            status_pred_out  .write(last_pred_.status_class);
            status_prob_out  .write(last_pred_.status_prob);
            truth_power_out  .write(last_truth_power_);
            truth_status_out .write(last_truth_status_);
            power_abs_err_out.write(last_abs_err_);
            ready_out        .write(false);
            return;
        }

        // ---- (1) If the buffer is full, predict P[t] from samples [t-W, t-1]
        bool produced_prediction = false;
        if (samples_seen_ >= static_cast<size_t>(window_size_))
        {
            // Flatten ring buffer in chronological order. Oldest slot is at
            // ring_head_; W slots clockwise from there. The NEWEST slot
            // (containing P[t-1]) is at index (ring_head_ + W - 1) % W.
            for (int t = 0; t < window_size_; ++t)
            {
                const size_t src = (ring_head_ + static_cast<size_t>(t))
                                 % static_cast<size_t>(window_size_);
                const rfsim::FeatureVector& src_fv = ring_[src];
                for (std::size_t f = 0; f < rfsim::kNumFeatures; ++f)
                {
                    flat_window_[static_cast<size_t>(t) * rfsim::kNumFeatures + f]
                        = src_fv[f];
                }
            }

            const auto pred = predictor_->predict(flat_window_);

            // Reconstruct absolute power. For Δ-models we need P[t-1],
            // which lives in the newest ring slot (raw, un-normalised
            // feature value at power_feature_idx_).
            double abs_power_pred;
            if (predicts_delta_)
            {
                const size_t newest = (ring_head_ + static_cast<size_t>(window_size_) - 1)
                                    % static_cast<size_t>(window_size_);
                const double prev_observed_power =
                    ring_[newest][power_feature_idx_];
                abs_power_pred = prev_observed_power + pred.power_domain_W;
            }
            else
            {
                abs_power_pred = pred.power_domain_W;
            }

            const double err = std::abs(abs_power_pred - truthP);

            last_pred_           = pred;
            last_abs_power_pred_ = abs_power_pred;
            last_truth_power_    = truthP;
            last_truth_status_   = truthS;
            last_abs_err_        = err;

            power_pred_out   .write(abs_power_pred);
            status_pred_out  .write(pred.status_class);
            status_prob_out  .write(pred.status_prob);
            truth_power_out  .write(truthP);
            truth_status_out .write(truthS);
            power_abs_err_out.write(err);
            ready_out        .write(true);

            ++num_predictions_;
            produced_prediction = true;
        }

        if (!produced_prediction)
        {
            // Warm-up: not enough history yet. Sink sees ready=false and
            // skips these in its statistics.
            power_pred_out   .write(0.0);
            status_pred_out  .write(0.0);
            status_prob_out  .write(0.0);
            truth_power_out  .write(truthP);
            truth_status_out .write(truthS);
            power_abs_err_out.write(0.0);
            ready_out        .write(false);
        }

        // ---- (2) Push current sample into the ring buffer ------------
        // After prediction, so the prediction at tick t uses [t-W, t-1].
        if (samples_seen_ < static_cast<size_t>(window_size_))
        {
            ring_[samples_seen_] = fv;
        }
        else
        {
            ring_[ring_head_] = fv;
            ring_head_ = (ring_head_ + 1) % static_cast<size_t>(window_size_);
        }
        ++samples_seen_;
    }

    std::size_t num_samples_seen () const { return samples_seen_;     }
    std::size_t num_predictions  () const { return num_predictions_;  }

private:
    std::unique_ptr<LSTMOnnxPredictor> predictor_;
    int                                window_size_;
    double                             ts_;
    bool                               predicts_delta_;
    std::size_t                        power_feature_idx_;

    std::vector<rfsim::FeatureVector>  ring_;
    size_t                             ring_head_     = 0;
    size_t                             samples_seen_  = 0;

    std::vector<double>                flat_window_;

    LSTMOnnxPredictor::Prediction      last_pred_{0.0, 0.0, 0.0};
    double                             last_abs_power_pred_ = 0.0;
    double                             last_truth_power_    = 0.0;
    double                             last_truth_status_   = 0.0;
    double                             last_abs_err_        = 0.0;

    std::size_t                        num_predictions_ = 0;
};

#endif // LSTM_ESTIMATOR_TDF_H