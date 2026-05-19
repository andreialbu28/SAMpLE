#!/bin/bash

# Get the absolute path to the project directory
PROJECT_DIR="$(pwd)"

# ONNX Runtime paths (using the extracted folder)
ONNX_DIR="/home/andrei28/FDL2026/deps/onnxruntime-linux-x64-1.20.0"
ONNX_INCLUDE="$ONNX_DIR/include"
ONNX_LIB="$ONNX_DIR/lib"

# SystemC paths
SYSTEMC_HOME="/usr/local/systemc-2.3.3"

# Verify ONNX files exist
if [ ! -f "$ONNX_INCLUDE/onnxruntime_cxx_api.h" ]; then
    echo "ERROR: Cannot find onnxruntime_cxx_api.h in $ONNX_INCLUDE"
    echo "Please extract ONNX Runtime first: tar -xzf onnxruntime-linux-x64-1.20.0.tgz"
    exit 1
fi

if [ ! -f "$ONNX_LIB/libonnxruntime.so" ]; then
    echo "ERROR: Cannot find libonnxruntime.so in $ONNX_LIB"
    exit 1
fi

echo "Found ONNX Runtime headers in: $ONNX_INCLUDE"
echo "Found ONNX Runtime library in: $ONNX_LIB"

# Compiler flags
CXX=g++
CXXFLAGS="-I. -I$SYSTEMC_HOME/include -I$ONNX_INCLUDE -std=c++17"
LDFLAGS="-L$SYSTEMC_HOME/lib-linux64 -L$ONNX_LIB -Wl,-rpath,$SYSTEMC_HOME/lib-linux64 -Wl,-rpath,$ONNX_LIB -lsystemc -lonnxruntime -lpthread -lm"

# Build directory
BUILD_DIR=build
TARGET=$BUILD_DIR/out
OBJS="$BUILD_DIR/main.o"

# Create build directory
mkdir -p $BUILD_DIR

echo "Compiling main.cpp..."
$CXX $CXXFLAGS -c main.cpp -o $OBJS

if [ $? -ne 0 ]; then
    echo "Error compiling main.cpp"
    exit 1
fi

echo "Linking..."
$CXX $OBJS -o $TARGET $LDFLAGS

if [ $? -ne 0 ]; then
    echo "Error linking"
    exit 1
fi

echo "Build successful! Run with: ./$TARGET"