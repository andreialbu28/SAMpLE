cmake_minimum_required(VERSION 3.7)
project(SAMpLE VERSION 1.0.0
        DESCRIPTION "SystemC-AMS Machine LEarning framework"
        LANGUAGES CXX)

# ── options ──────────────────────────────────────────────────────────────────
option(SAMPLE_WITH_ONNX       "Build the ONNX Runtime backend (target SAMpLE::sample_onnx)" ON)
option(SAMPLE_BUILD_TOOLS     "Build the sample_sim reference testbench"                    ${PROJECT_IS_TOP_LEVEL})
option(SAMPLE_BUILD_EXAMPLES  "Build the examples"                                          ${PROJECT_IS_TOP_LEVEL})
option(SAMPLE_BUILD_TESTS     "Build the unit tests"                                        ${PROJECT_IS_TOP_LEVEL})

# SystemC encodes the C++ standard in its ABI: everything that includes
# systemc.h must use the standard SystemC was compiled with (C++14 for the
# versions installed by scripts/install_deps.sh). Override with
# -DCMAKE_CXX_STANDARD=17 if your SystemC was built with C++17.
if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(SystemCAMS REQUIRED)
if(SAMPLE_WITH_ONNX)
  find_package(ONNXRuntime)
  if(NOT ONNXRuntime_FOUND)
    message(WARNING "ONNX Runtime not found (set ONNXRUNTIME_HOME): building without the ONNX backend")
    set(SAMPLE_WITH_ONNX OFF)
  endif()
endif()

# ── library (header-only) ────────────────────────────────────────────────────
include(GNUInstallDirs)

add_library(sample INTERFACE)
add_library(SAMpLE::sample ALIAS sample)
target_include_directories(sample INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(sample INTERFACE SystemC::systemc-ams SystemC::systemc)
target_compile_features(sample INTERFACE cxx_std_14)

if(SAMPLE_WITH_ONNX)
  add_library(sample_onnx INTERFACE)
  add_library(SAMpLE::sample_onnx ALIAS sample_onnx)
  target_link_libraries(sample_onnx INTERFACE sample ONNXRuntime::onnxruntime)
  target_compile_definitions(sample_onnx INTERFACE SAMPLE_WITH_ONNX)
  set(SAMPLE_TARGET sample_onnx)
else()
  set(SAMPLE_TARGET sample)
endif()

# ── tools / examples / tests ─────────────────────────────────────────────────
if(SAMPLE_BUILD_TOOLS)
  add_executable(sample_sim tools/sample_sim.cpp)
  target_link_libraries(sample_sim PRIVATE ${SAMPLE_TARGET})
  set_target_properties(sample_sim PROPERTIES BUILD_RPATH_USE_LINK_PATH ON)
endif()
if(SAMPLE_BUILD_EXAMPLES)
  add_subdirectory(examples/custom_testbench)
endif()
if(SAMPLE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# ── install / package ────────────────────────────────────────────────────────
include(CMakePackageConfigHelpers)
set(_targets sample)
if(SAMPLE_WITH_ONNX)
  list(APPEND _targets sample_onnx)
endif()
install(TARGETS ${_targets} EXPORT SAMpLETargets)
install(DIRECTORY include/sample DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT SAMpLETargets NAMESPACE SAMpLE:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SAMpLE)
configure_package_config_file(cmake/SAMpLEConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/SAMpLEConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SAMpLE)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/SAMpLEConfigVersion.cmake"
  COMPATIBILITY SameMajorVersion)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/SAMpLEConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/SAMpLEConfigVersion.cmake"
  cmake/FindSystemCAMS.cmake cmake/FindONNXRuntime.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/SAMpLE)
if(SAMPLE_BUILD_TOOLS)
  install(TARGETS sample_sim RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
