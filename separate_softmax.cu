
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>

using namespace std;

#define THREADS 256

// Check CUDA errors
#define CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error: " << cudaGetErrorString(err) \
             << " at line " << __LINE__ << endl; \
        exit(1); \
    } \
} while (0)

// Kernel 1: Find maximum value in each row
__global__ void row_max_kernel(
    const float* input, float* row_max,
    int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float sdata[THREADS];

    float local_max = -INFINITY;

    for (int c = tid; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, input[row * cols + c]);
    }

    sdata[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0; stride /= 2) {
        if (tid < stride) {
            sdata[tid] = fmaxf(
                sdata[tid], sdata[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        row_max[row] = sdata[0];
    }
}

// Kernel 2: Calculate exponentials and row sum
__global__ void exp_sum_kernel(
    const float* input, const float* row_max,
    float* temp, float* row_sum, int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float sdata[THREADS];

    float local_sum = 0.0f;

    for (int c = tid; c < cols; c += blockDim.x) {
        int idx = row * cols + c;

        float value = expf(input[idx] - row_max[row]);

        temp[idx] = value;
        local_sum += value;
    }

    sdata[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0; stride /= 2) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        row_sum[row] = sdata[0];
    }
}

// Kernel 3: Normalize each element
__global__ void normalize_kernel(
    const float* temp, const float* row_sum,
    float* output, int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    for (int c = tid; c < cols; c += blockDim.x) {
        int idx = row * cols + c;
        output[idx] = temp[idx] / row_sum[row];
    }
}

// CPU reference implementation
void cpu_softmax(
    const vector<float>& input,
    vector<float>& output,
    int rows, int cols)
{
    for (int r = 0; r < rows; r++) {

        int offset = r * cols;
        float max_val = input[offset];

        for (int c = 1; c < cols; c++) {
            max_val = max(max_val, input[offset + c]);
        }

        float sum = 0.0f;

        for (int c = 0; c < cols; c++) {
            output[offset + c] =
                expf(input[offset + c] - max_val);
            sum += output[offset + c];
        }

        for (int c = 0; c < cols; c++) {
            output[offset + c] /= sum;
        }
    }
}

int main()
{
    const int rows = 4;
    const int cols = 4;
    const int N = rows * cols;

    vector<float> input = {
        1, 2, 3, 4,
        2, 3, 4, 5,
        1, 1, 1, 1,
        4, 3, 2, 1
    };

    vector<float> cpu_output(N);
    vector<float> gpu_output(N);

    // Allocate GPU memory
    float *d_input, *d_max, *d_temp;
    float *d_sum, *d_output;

    CHECK(cudaMalloc(&d_input, N * sizeof(float)));
    CHECK(cudaMalloc(&d_max, rows * sizeof(float)));
    CHECK(cudaMalloc(&d_temp, N * sizeof(float)));
    CHECK(cudaMalloc(&d_sum, rows * sizeof(float)));
    CHECK(cudaMalloc(&d_output, N * sizeof(float)));

    // Copy input from CPU to GPU
    CHECK(cudaMemcpy(d_input, input.data(),
        N * sizeof(float), cudaMemcpyHostToDevice));

    // Launch three separate kernels
    row_max_kernel<<<rows, THREADS>>>(
        d_input, d_max, cols);

    exp_sum_kernel<<<rows, THREADS>>>(
        d_input, d_max, d_temp, d_sum, cols);

    normalize_kernel<<<rows, THREADS>>>(
        d_temp, d_sum, d_output, cols);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // Copy GPU result back to CPU
    CHECK(cudaMemcpy(gpu_output.data(), d_output,
        N * sizeof(float), cudaMemcpyDeviceToHost));

    // Calculate CPU reference
    cpu_softmax(input, cpu_output, rows, cols);

    // Display and validate results
    float max_error = 0.0f;

    cout << "\nSeparate CUDA Softmax Output:\n";

    for (int r = 0; r < rows; r++) {
        float row_sum = 0.0f;

        for (int c = 0; c < cols; c++) {
            int idx = r * cols + c;

            cout << gpu_output[idx] << " ";

            row_sum += gpu_output[idx];

            max_error = max(max_error,
                fabsf(gpu_output[idx] - cpu_output[idx]));
        }

        cout << " | Sum = " << row_sum << endl;
    }

    cout << "\nMaximum CPU-GPU Error: "
         << max_error << endl;

    cout << "Validation: "
         << (max_error < 1e-5f ? "PASSED" : "FAILED")
         << endl;

    // Free GPU memory
    cudaFree(d_input);
    cudaFree(d_max);
    cudaFree(d_temp);
    cudaFree(d_sum);
    cudaFree(d_output);

    return 0;
}
