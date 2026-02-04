#include <stdio.h>
#include <cuda_runtime.h>
#include <time.h>

// Function declaration
__global__ void convolution_2D(float *input, float *output, int width, int height, int mask_width);
__device__ float get_element(float *input, int row, int col, int width, int height);
__constant__ float d_mask[9]; // Assuming mask size is 3x3

void convolution_2D_cpu(float *input, float *output, float *mask, int width, int height, int mask_width);

int main() {
    int width = 1024;
    int height = 1024;
    int mask_width = 3;

    float *h_input = (float*)malloc(width * height * sizeof(float));
    float *h_output = (float*)malloc(width * height * sizeof(float));
    float h_mask[9] = {1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9, 1.0f / 9}; // Example initialization

    // Initialize input
    for (int i = 0; i < width * height; i++) {
        h_input[i] = 1.0f; // Example initialization
    }

    // CPU Convolution
    clock_t start_cpu = clock();
    convolution_2D_cpu(h_input, h_output, h_mask, width, height, mask_width);
    clock_t end_cpu = clock();
    double cpu_time = ((double)(end_cpu - start_cpu)) / CLOCKS_PER_SEC * 1000;
    printf("Time elapsed for 2D convolution on CPU: %f ms\n", cpu_time);

    float *d_input, *d_output;
    cudaMalloc((void**)&d_input, width * height * sizeof(float));
    cudaMalloc((void**)&d_output, width * height * sizeof(float));

    cudaMemcpy(d_input, h_input, width * height * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_mask, h_mask, sizeof(h_mask));

    dim3 dimBlock(16, 16);
    dim3 dimGrid((width + dimBlock.x - 1) / dimBlock.x, (height + dimBlock.y - 1) / dimBlock.y);

    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Record the start event
    cudaEventRecord(start, 0);

    // Launch the kernel
    convolution_2D<<<dimGrid, dimBlock>>>(d_input, d_output, width, height, mask_width);

    // Record the stop event
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);

    // Calculate the elapsed time
    float elapsedTime;
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("Time elapsed for 2D convolution on GPU without tiling: %f ms\n", elapsedTime);

    // Device Information
    int nDevices;
    cudaGetDeviceCount(&nDevices);
    for (int i = 0; i < nDevices; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        printf("Device Number: %d\n", i);
        printf("  Device name: %s\n", prop.name);
        printf("  max Blocks Per MultiProcessor: %d\n", prop.maxBlocksPerMultiProcessor);
        printf("  max Threads Per MultiProcessor: %d\n", prop.maxThreadsPerMultiProcessor);
        printf("  max Threads Per Block: %d\n", prop.maxThreadsPerBlock);
        printf("  num SM: %d\n", prop.multiProcessorCount);
        printf("  num bytes sharedMem Per Block: %zu\n", prop.sharedMemPerBlock);
        printf("  num bytes sharedMem Per Multiprocessor: %zu\n", prop.sharedMemPerMultiprocessor);
        printf("  Memory Clock Rate (KHz): %d\n", prop.memoryClockRate);
        printf("  Memory Bus Width (bits): %d\n", prop.memoryBusWidth);
        printf("  Peak Memory Bandwidth (GB/s): %f\n\n", 2.0 * prop.memoryClockRate * (prop.memoryBusWidth / 8) / 1.0e6);
    }

    // Clean up
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(h_output, d_output, width * height * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);

    free(h_input);
    free(h_output);

    return 0;
}