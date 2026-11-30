#ifndef SAMPLE_SAMPLE_H
#define SAMPLE_SAMPLE_H

/**
 * @file  sample.h
 * @brief SAMpLE — SystemC-AMS Machine LEarning framework (umbrella header).
 *
 * Header-only. Link SystemC and SystemC-AMS; for the ONNX backend also link
 * ONNX Runtime and define SAMPLE_WITH_ONNX (the CMake target
 * SAMpLE::sample_onnx does both).
 */

#define SAMPLE_VERSION_MAJOR 1
#define SAMPLE_VERSION_MINOR 0
#define SAMPLE_VERSION_PATCH 0

#include "core/config.h"
#include "core/csv.h"
#include "core/feature_vector.h"
#include "core/metrics.h"
#include "core/ml_backend.h"
#include "core/ml_model.h"
#include "online/online_backend.h"
#ifdef SAMPLE_WITH_ONNX
#include "onnx/onnx_backend.h"
#endif
#include "tdf/csv_logger.h"
#include "tdf/csv_source.h"
#include "tdf/ml_module.h"
#include "testbench.h"

#endif // SAMPLE_SAMPLE_H
