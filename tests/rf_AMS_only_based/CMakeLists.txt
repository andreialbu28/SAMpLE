cmake_minimum_required(VERSION 3.16)
project(rf_systemc_testbench CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type defaults to Release for predictable inference timing
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# -----------------------------------------------------------------------------
# SystemC + SystemC-AMS
# -----------------------------------------------------------------------------
# Override with: -DSYSTEMC_HOME=/path/to/systemc  -DSYSTEMC_AMS_HOME=/path/to/ams
# -----------------------------------------------------------------------------
set(SYSTEMC_HOME     "$ENV{SYSTEMC_HOME}"     CACHE PATH "SystemC root")
set(SYSTEMC_AMS_HOME "$ENV{SYSTEMC_AMS_HOME}" CACHE PATH "SystemC-AMS root")

if(NOT SYSTEMC_HOME)
    set(SYSTEMC_HOME "/usr/local/systemc-2.3.3" CACHE PATH "SystemC root" FORCE)
endif()
if(NOT SYSTEMC_AMS_HOME)
    set(SYSTEMC_AMS_HOME "${SYSTEMC_HOME}" CACHE PATH "SystemC-AMS root" FORCE)
endif()

message(STATUS "SystemC home     : ${SYSTEMC_HOME}")
message(STATUS "SystemC-AMS home : ${SYSTEMC_AMS_HOME}")

find_path(SYSTEMC_INCLUDE_DIR systemc.h
    HINTS ${SYSTEMC_HOME}/include
    REQUIRED)
find_path(SYSTEMC_AMS_INCLUDE_DIR systemc-ams.h
    HINTS ${SYSTEMC_AMS_HOME}/include
    REQUIRED)

find_library(SYSTEMC_LIB systemc
    HINTS ${SYSTEMC_HOME}/lib ${SYSTEMC_HOME}/lib-linux64 ${SYSTEMC_HOME}/lib64
    REQUIRED)
find_library(SYSTEMC_AMS_LIB systemc-ams
    HINTS ${SYSTEMC_AMS_HOME}/lib ${SYSTEMC_AMS_HOME}/lib-linux64
          ${SYSTEMC_AMS_HOME}/lib64
    REQUIRED)

message(STATUS "SystemC lib      : ${SYSTEMC_LIB}")
message(STATUS "SystemC-AMS lib  : ${SYSTEMC_AMS_LIB}")

# -----------------------------------------------------------------------------
# ONNX Runtime
# -----------------------------------------------------------------------------
# Override with: -DONNXRUNTIME_HOME=/path/to/onnxruntime
# -----------------------------------------------------------------------------
set(ONNXRUNTIME_HOME "$ENV{ONNXRUNTIME_HOME}" CACHE PATH "ONNX Runtime root")

if(NOT ONNXRUNTIME_HOME)
    # Common defaults: tarball extracted as onnxruntime-linux-x64-*
    file(GLOB CANDIDATES
        /opt/onnxruntime*
        /usr/local/onnxruntime*
        $ENV{HOME}/onnxruntime*
        $ENV{HOME}/FDL2026/deps/onnxruntime*)
    if(CANDIDATES)
        list(GET CANDIDATES 0 ONNXRUNTIME_HOME)
    endif()
endif()

message(STATUS "ONNX Runtime home: ${ONNXRUNTIME_HOME}")

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS ${ONNXRUNTIME_HOME}/include
    REQUIRED)
find_library(ONNXRUNTIME_LIB onnxruntime
    HINTS ${ONNXRUNTIME_HOME}/lib
    REQUIRED)

# -----------------------------------------------------------------------------
# Target
# -----------------------------------------------------------------------------
add_executable(rf_sim src/main.cpp)

target_include_directories(rf_sim
    PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${SYSTEMC_INCLUDE_DIR}
        ${SYSTEMC_AMS_INCLUDE_DIR}
        ${ONNXRUNTIME_INCLUDE_DIR})

target_link_libraries(rf_sim
    PRIVATE
        ${SYSTEMC_AMS_LIB}
        ${SYSTEMC_LIB}
        ${ONNXRUNTIME_LIB}
        pthread)

# Set rpath so the binary can locate .so files at runtime without LD_LIBRARY_PATH
set_target_properties(rf_sim PROPERTIES
    BUILD_RPATH    "${SYSTEMC_HOME}/lib;${SYSTEMC_HOME}/lib-linux64;${SYSTEMC_AMS_HOME}/lib;${SYSTEMC_AMS_HOME}/lib-linux64;${ONNXRUNTIME_HOME}/lib"
    INSTALL_RPATH  "${SYSTEMC_HOME}/lib;${SYSTEMC_HOME}/lib-linux64;${SYSTEMC_AMS_HOME}/lib;${SYSTEMC_AMS_HOME}/lib-linux64;${ONNXRUNTIME_HOME}/lib")

target_compile_options(rf_sim PRIVATE
    -Wall -Wextra -Wno-unused-parameter)

message(STATUS "----------------------------------------------------------------")
message(STATUS "Configured rf_sim. Build with:  cmake --build . -j")
message(STATUS "----------------------------------------------------------------")
