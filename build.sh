#!/bin/bash
echo "Building Neural Network..."

mkdir -p build
cd build

cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)

echo "Build completed!"
echo "Run with: ./neural_network"