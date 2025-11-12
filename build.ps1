Write-Host "Building Neural Network..."

mkdir -Force build
cd build

cmake -DCMAKE_BUILD_TYPE=Release ..
make -j

cd ..
Write-Host "Build completed!"
Write-Host "Run with: .\build\neural_network.exe"