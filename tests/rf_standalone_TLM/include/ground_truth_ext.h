#ifndef GROUND_TRUTH_EXT_H
#define GROUND_TRUTH_EXT_H

/******************************************************************************
 * @file    ground_truth_ext.h
 * @brief   TLM-2.0 extension carrying the ground-truth value alongside the
 *          feature payload.
 *
 * Design rationale
 * ----------------
 * The TLM payload's data_ptr / data_length carry only the 11 feature floats
 * (44 bytes), exactly as requested. Ground truth is auxiliary metadata —
 * it is needed for evaluation/logging, not for prediction. The idiomatic
 * TLM-2.0 way to attach side-data to a transaction is a generic_payload
 * extension: a small struct that derives from
 * tlm::tlm_extension<DerivedExtension>.
 *
 * The extension is owned by the initiator and lives as long as the payload;
 * the target reads it via payload.get_extension<GroundTruthExt>().
 *
 * Required CRTP virtuals (clone / copy_from) are implemented inline.
 *****************************************************************************/

#include <tlm.h>

namespace rfsim
{

class GroundTruthExt
    : public tlm::tlm_extension<GroundTruthExt>
{
public:
    GroundTruthExt() = default;
    explicit GroundTruthExt(double v) : value(v) {}

    double value = 0.0;

    tlm_extension_base* clone() const override
    {
        return new GroundTruthExt(value);
    }

    void copy_from(const tlm_extension_base& ext) override
    {
        value = static_cast<const GroundTruthExt&>(ext).value;
    }
};

} // namespace rfsim

#endif // GROUND_TRUTH_EXT_H
