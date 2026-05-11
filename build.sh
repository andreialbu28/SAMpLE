#!/bin/bash
# build_with_scams.sh

echo "Building with SystemC-AMS..."

# ONNX Runtime paths
ONNX_DIR="/home/andrei28/FDL2026/deps/onnxruntime-linux-x64-1.20.0"
ONNX_INCLUDE="$ONNX_DIR/include"
ONNX_LIB="$ONNX_DIR/lib"

# SystemC-AMS paths
SYSTEMC_HOME="/usr/local/systemc-2.3.3"
SYSTEMC_AMS_HOME="/usr/local/systemc-ams-2.3.4"

# Verify libraries exist
if [ ! -f "$ONNX_LIB/libonnxruntime.so" ]; then
    echo "ERROR: Cannot find libonnxruntime.so"
    exit 1
fi

if [ ! -f "$SYSTEMC_HOME/lib-linux64/libsystemc.so" ]; then
    echo "ERROR: Cannot find libsystemc.so"
    exit 1
fi

# Check for SystemC-AMS library (may be in build directory)
SCAMS_LIB=""
if [ -f "$SYSTEMC_AMS_HOME/build/src/scams/libsystemc-ams.a" ]; then
    SCAMS_LIB="$SYSTEMC_AMS_HOME/build/src/scams/libsystemc-ams.a"
elif [ -f "$SYSTEMC_AMS_HOME/lib-linux64/libsystemc-ams.so" ]; then
    SCAMS_LIB="$SYSTEMC_AMS_HOME/lib-linux64/libsystemc-ams.so"
elif [ -f "/usr/local/lib/libsystemc-ams.so" ]; then
    SCAMS_LIB="/usr/local/lib/libsystemc-ams.so"
else
    echo "WARNING: SystemC-AMS library not found. Building without AMS..."
    SCAMS_LIB=""
fi

echo "Found ONNX Runtime"
echo "Found SystemC"

if [ -n "$SCAMS_LIB" ]; then
    echo "Found SystemC-AMS: $SCAMS_LIB"
fi

# Compiler flags
CXX=g++
CXXFLAGS="-I. -I$ONNX_INCLUDE -I$SYSTEMC_HOME/include -I$SYSTEMC_AMS_HOME/include -std=c++17"
LDFLAGS="-L$ONNX_LIB -L$SYSTEMC_HOME/lib-linux64 -Wl,-rpath,$ONNX_LIB -Wl,-rpath,$SYSTEMC_HOME/lib-linux64 -lonnxruntime -lsystemc -lpthread -lm"

if [ -n "$SCAMS_LIB" ]; then
    LDFLAGS="$LDFLAGS $SCAMS_LIB"
fi

# Build
echo "Compiling..."
$CXX $CXXFLAGS -c main.cpp -o test_power_engine_scams.o

if [ $? -ne 0 ]; then
    echo "Error compiling"
    exit 1
fi

echo "Linking..."
$CXX test_power_engine_scams.o -o test_power_engine_scams $LDFLAGS

if [ $? -ne 0 ]; then
    echo "Error linking"
    exit 1
fi

echo ""
echo "Build successful! Run with: ./test_power_engine_scams"