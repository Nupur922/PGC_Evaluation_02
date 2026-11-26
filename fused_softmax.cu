
#include <iostream>
#include <cmath>
#include <cfloat>
#include <cstdlib>
#include <cuda_runtime.h>

using namespace std;

#define THREADS 256

#define CHECK(call)                                      \
{                                                       \
    cudaError_t err = call;                             \
    if (err != cudaSuccess) {                           \
        cerr << "CUDA Error: "                          \
             << cudaGetErrorString(err) << endl;        \
        exit(1);                                        \
    }                                                   \
}

// FUSED SOFTMAX KERNEL
__global__ void fused_softmax_kernel(
    const float* input,
    float* output,
    int rows,
    int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) return;

    __shared__ float shared[THREADS];

    int offset = row * cols;

    // STEP 1: Find maximum value in the row
    float local_max = -FLT_MAX;

    for (int i = tid; i < cols; i += blockDim.x) {
        local_max = fmaxf(local_max, input[offset + i]);
    }

    shared[tid] = local_max;
    __syncthreads();

    // Parallel maximum reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2)
    {
        if (tid < stride) {
            shared[tid] =
                fmaxf(shared[tid], shared[tid + stride]);
        }
        __syncthreads();
    }

    float row_max = shared[0];
    __syncthreads();

    // STEP 2: Calculate exponential sum
    float local_sum = 0.0f;

    for (int i = tid; i < cols; i += blockDim.x) {
        local_sum += expf(input[offset + i] - row_max);
    }

    shared[tid] = local_sum;
    __syncthreads();

    // Parallel sum reduction
    for (int stride = blockDim.x / 2;
         stride > 0;
         stride /= 2)
    {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }

    float row_sum = shared[0];
    __syncthreads();

    // STEP 3: Normalize and write output
    for (int i = tid; i < cols; i += blockDim.x) {
        float value = expf(input[offset + i] - row_max);
        output[offset + i] = value / row_sum;
    }
}

// CPU reference implementation
void cpu_softmax(
    const float* input,
    float* output,
    int rows,
    int cols)
{
    for (int r = 0; r < rows; r++) {
        float max_val = -FLT_MAX;

        for (int c = 0; c < cols; c++) {
            max_val = fmaxf(
                max_val, input[r * cols + c]);
        }

        float sum = 0.0f;

        for (int c = 0; c < cols; c++) {
            output[r * cols + c] =
                expf(input[r * cols + c] - max_val);

            sum += output[r * cols + c];
        }

        for (int c = 0; c < cols; c++) {
            output[r * cols + c] /= sum;
        }
    }
}

int main()
{
    const int rows = 4;
    const int cols = 4;
    const int size = rows * cols;

    float h_input[size] = {
        1, 2, 3, 4,
        2, 3, 4, 5,
        1, 1, 1, 1,
        4, 3, 2, 1
    };

    float h_output[size];
    float h_cpu[size];

    float *d_input, *d_output;

    // Allocate GPU memory
    CHECK(cudaMalloc(&d_input, size * sizeof(float)));
    CHECK(cudaMalloc(&d_output, size * sizeof(float)));

    // Copy input from CPU to GPU
    CHECK(cudaMemcpy(
        d_input, h_input,
        size * sizeof(float),
        cudaMemcpyHostToDevice));

    // Launch ONE fused kernel
    fused_softmax_kernel<<<rows, THREADS>>>(
        d_input, d_output, rows, cols);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // Copy result back to CPU
    CHECK(cudaMemcpy(
        h_output, d_output,
        size * sizeof(float),
        cudaMemcpyDeviceToHost));

    // Calculate CPU reference
    cpu_softmax(h_input, h_cpu, rows, cols);

    cout << "\nFused CUDA Softmax Output:\n";

    float max_error = 0.0f;

    for (int r = 0; r < rows; r++) {
        float sum = 0.0f;

        for (int c = 0; c < cols; c++) {
            int index = r * cols + c;

            cout << h_output[index] << " ";

            sum += h_output[index];

            float error = fabsf(
                h_output[index] - h_cpu[index]);

            max_error = fmaxf(max_error, error);
        }

        cout << " | Sum = " << sum << endl;
    }

    cout << "\nMaximum CPU-GPU Error: "
         << max_error << endl;

    if (max_error < 1e-5f) {
        cout << "Validation: PASSED" << endl;
    }
    else {
        cout << "Validation: FAILED" << endl;
    }

    // Free GPU memory
    CHECK(cudaFree(d_input));
    CHECK(cudaFree(d_output));

    return 0;
}
