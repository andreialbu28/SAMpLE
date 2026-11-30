# FindONNXRuntime
# ---------------
# Locates a prebuilt ONNX Runtime (C/C++ API).
#
# Hint (CMake or environment variable): ONNXRUNTIME_HOME.
# Default search order: hint, <SAMpLE>/deps/onnxruntime, /usr/local, /opt/onnxruntime.
#
# Imported target: ONNXRuntime::onnxruntime

if(NOT ONNXRUNTIME_HOME AND DEFINED ENV{ONNXRUNTIME_HOME})
  set(ONNXRUNTIME_HOME "$ENV{ONNXRUNTIME_HOME}")
endif()
set(_sample_deps "${CMAKE_CURRENT_LIST_DIR}/../deps")

find_path(ONNXRuntime_INCLUDE_DIR onnxruntime_cxx_api.h
  HINTS ${ONNXRUNTIME_HOME} ${_sample_deps}/onnxruntime
  PATHS /usr/local /opt/onnxruntime
  PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session)
find_library(ONNXRuntime_LIBRARY NAMES onnxruntime
  HINTS ${ONNXRUNTIME_HOME} ${_sample_deps}/onnxruntime
  PATHS /usr/local /opt/onnxruntime
  PATH_SUFFIXES lib lib64)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(ONNXRuntime REQUIRED_VARS ONNXRuntime_LIBRARY ONNXRuntime_INCLUDE_DIR)

if(ONNXRuntime_FOUND AND NOT TARGET ONNXRuntime::onnxruntime)
  add_library(ONNXRuntime::onnxruntime UNKNOWN IMPORTED)
  set_target_properties(ONNXRuntime::onnxruntime PROPERTIES
    IMPORTED_LOCATION "${ONNXRuntime_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${ONNXRuntime_INCLUDE_DIR}")
endif()
mark_as_advanced(ONNXRuntime_INCLUDE_DIR ONNXRuntime_LIBRARY)
