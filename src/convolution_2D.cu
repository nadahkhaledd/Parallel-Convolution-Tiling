#include <stdio.h>

__device__ float get_element(float *input, int row, int col, int width, int height) {
    if (row >= 0 && row < height && col >= 0 && col < width) {
        return input[row * width + col];
    } else {
        return 0.0f;
    }
}

extern __constant__ float d_mask[9];

__global__ void convolution_2D(float *input, float *output, int width, int height, int mask_width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < height && col < width) {
        float result = 0.0f;
        for (int i = 0; i < mask_width; i++) {
            for (int j = 0; j < mask_width; j++) {
                int r = row + i - mask_width / 2;
                int c = col + j - mask_width / 2;
                result += get_element(input, r, c, width, height) * d_mask[i * mask_width + j];
            }
        }
        output[row * width + col] = result;
    }
}