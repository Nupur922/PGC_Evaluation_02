#include <iostream>
#include <vector>
#include <cmath>
#include <cfloat>
#include <cstdlib>
#include <iomanip>
#include <string>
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

// ------------------------------------
// SEPARATE CUDA KERNELS
// ------------------------------------

__global__ void row_max_kernel(
    const float* input, float* row_max, int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float shared[THREADS];

    float local_max = -FLT_MAX;

    for (int i = tid; i < cols; i += blockDim.x)
        local_max = fmaxf(local_max, input[row * cols + i]);

    shared[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s)
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        __syncthreads();
    }

    if (tid == 0)
        row_max[row] = shared[0];
}

__global__ void exp_sum_kernel(
    const float* input, const float* row_max,
    float* temp, float* row_sum, int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float shared[THREADS];

    float local_sum = 0.0f;

    for (int i = tid; i < cols; i += blockDim.x) {
        float value = expf(input[row * cols + i] - row_max[row]);
        temp[row * cols + i] = value;
        local_sum += value;
    }

    shared[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s)
            shared[tid] += shared[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        row_sum[row] = shared[0];
}

__global__ void normalize_kernel(
    const float* temp, const float* row_sum,
    float* output, int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    for (int i = tid; i < cols; i += blockDim.x)
        output[row * cols + i] =
            temp[row * cols + i] / row_sum[row];
}

// ------------------------------------
// FUSED CUDA KERNEL
// ------------------------------------

__global__ void fused_softmax_kernel(
    const float* input, float* output, int cols)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float shared[THREADS];

    // Step 1: Maximum
    float local_max = -FLT_MAX;

    for (int i = tid; i < cols; i += blockDim.x)
        local_max = fmaxf(local_max, input[row * cols + i]);

    shared[tid] = local_max;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s)
            shared[tid] = fmaxf(shared[tid], shared[tid + s]);
        __syncthreads();
    }

    float max_val = shared[0];
    __syncthreads();

    // Step 2: Exponential sum
    float local_sum = 0.0f;

    for (int i = tid; i < cols; i += blockDim.x)
        local_sum += expf(input[row * cols + i] - max_val);

    shared[tid] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s)
            shared[tid] += shared[tid + s];
        __syncthreads();
    }

    float sum_val = shared[0];
    __syncthreads();

    // Step 3: Normalize
    for (int i = tid; i < cols; i += blockDim.x) {
        float value = expf(input[row * cols + i] - max_val);
        output[row * cols + i] = value / sum_val;
    }
}

// ------------------------------------
// CUDA EVENT BENCHMARK FUNCTION
// ------------------------------------

template <typename Function>
float measure_time(Function function)
{
    const int warmup = 20;
    const int iterations = 100;

    for (int i = 0; i < warmup; i++)
        function();

    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));

    for (int i = 0; i < iterations; i++)
        function();

    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&total_ms, start, stop));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));

    return total_ms / iterations;
}

// ------------------------------------
// MAIN
// ------------------------------------

int main()
{
    int sizes[][2] = {
        {1024, 256},
        {4096, 1024},
        {8192, 2048}
    };

    cout << fixed << setprecision(4);

    cout << "\nCUDA SOFTMAX PERFORMANCE BENCHMARK\n";
    cout << "GPU: NVIDIA RTX 3050 Laptop GPU\n";
    cout << "Warmup: 20 iterations | Measurement: 100 iterations\n\n";

    cout << left
         << setw(16) << "Matrix"
         << setw(18) << "Separate (ms)"
         << setw(18) << "Fused (ms)"
         << setw(15) << "Speedup"
         << endl;

    cout << string(67, '-') << endl;

    for (auto& size : sizes)
    {
        int rows = size[0];
        int cols = size[1];
        size_t count = (size_t)rows * cols;

        vector<float> h_input(count);

        for (size_t i = 0; i < count; i++) {
            h_input[i] =
                float((i * 17 + 13) % 1000) / 100.0f - 5.0f;
        }

        float *d_input, *d_temp, *d_output1, *d_output2;
        float *d_max, *d_sum;

        CHECK(cudaMalloc(&d_input, count * sizeof(float)));
        CHECK(cudaMalloc(&d_temp, count * sizeof(float)));
        CHECK(cudaMalloc(&d_output1, count * sizeof(float)));
        CHECK(cudaMalloc(&d_output2, count * sizeof(float)));
        CHECK(cudaMalloc(&d_max, rows * sizeof(float)));
        CHECK(cudaMalloc(&d_sum, rows * sizeof(float)));

        CHECK(cudaMemcpy(
            d_input, h_input.data(),
            count * sizeof(float),
            cudaMemcpyHostToDevice));

        // Separate implementation: three launches
        auto run_separate = [&]() {
            row_max_kernel<<<rows, THREADS>>>(
                d_input, d_max, cols);

            exp_sum_kernel<<<rows, THREADS>>>(
                d_input, d_max, d_temp, d_sum, cols);

            normalize_kernel<<<rows, THREADS>>>(
                d_temp, d_sum, d_output1, cols);
        };

        // Fused implementation: one launch
        auto run_fused = [&]() {
            fused_softmax_kernel<<<rows, THREADS>>>(
                d_input, d_output2, cols);
        };

        float separate_ms = measure_time(run_separate);
        float fused_ms = measure_time(run_fused);

        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());

        // Compare both GPU outputs
        vector<float> output1(count);
        vector<float> output2(count);

        CHECK(cudaMemcpy(
            output1.data(), d_output1,
            count * sizeof(float),
            cudaMemcpyDeviceToHost));

        CHECK(cudaMemcpy(
            output2.data(), d_output2,
            count * sizeof(float),
            cudaMemcpyDeviceToHost));

        float max_error = 0.0f;

        for (size_t i = 0; i < count; i++) {
            max_error = fmaxf(
                max_error, fabsf(output1[i] - output2[i]));
        }

        float speedup = separate_ms / fused_ms;

        cout << left
             << setw(16) << (to_string(rows) + "x" + to_string(cols))
             << setw(18) << separate_ms
             << setw(18) << fused_ms
             << setw(15) << speedup
             << endl;

        cout << "   Maximum difference: " << max_error
             << (max_error < 1e-5f ? " | PASSED" : " | FAILED")
             << endl << endl;

        CHECK(cudaFree(d_input));
        CHECK(cudaFree(d_temp));
        CHECK(cudaFree(d_output1));
        CHECK(cudaFree(d_output2));
        CHECK(cudaFree(d_max));
        CHECK(cudaFree(d_sum));
    }

    return 0;
}
