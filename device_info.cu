
#include <iostream>
#include <cuda_runtime.h>

int main() {
    int deviceCount = 0;

    cudaError_t error = cudaGetDeviceCount(&deviceCount);

    if (error != cudaSuccess) {
        std::cout << "CUDA Error: "
                  << cudaGetErrorString(error) << std::endl;
        return 1;
    }

    std::cout << "Number of CUDA GPUs: "
              << deviceCount << std::endl;

    for (int i = 0; i < deviceCount; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);

        std::cout << "\nGPU " << i << std::endl;
        std::cout << "Name: " << prop.name << std::endl;
        std::cout << "Compute Capability: "
                  << prop.major << "." << prop.minor << std::endl;
        std::cout << "Multiprocessors: "
                  << prop.multiProcessorCount << std::endl;
        std::cout << "Global Memory: "
                  << prop.totalGlobalMem / (1024 * 1024)
                  << " MB" << std::endl;
    }

    return 0;
}
