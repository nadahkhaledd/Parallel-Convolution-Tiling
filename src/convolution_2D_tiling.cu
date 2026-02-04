#include <stdio.h>

__device__ float get_element(float *input, int row, int col, int width, int height) {
    if (row >= 0 && row < height && col >= 0 && col < width) {
        return input[row * width + col];
    } else {
        return 0.0f;
    }
}

extern __constant__ float d_mask[9];

__global__ void convolution_2D_tiling(float *input, float *output, int width, int height, int mask_width, int tile_width) {
    extern __shared__ float tile[];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row_o = blockIdx.y * tile_width + ty;
    int col_o = blockIdx.x * tile_width + tx;
    int row_i = row_o - mask_width / 2;
    int col_i = col_o - mask_width / 2;

    if (row_i >= 0 && row_i < height && col_i >= 0 && col_i < width) {
        tile[ty * (tile_width + mask_width - 1) + tx] = input[row_i * width + col_i];
    } else {
        tile[ty * (tile_width + mask_width - 1) + tx] = 0.0f;
    }

    __syncthreads();

    float result = 0.0f;
    if (ty < tile_width && tx < tile_width) {
        for (int i = 0; i < mask_width; i++) {
            for (int j = 0; j < mask_width; j++) {
                result += tile[(ty + i) * (tile_width + mask_width - 1) + (tx + j)] * d_mask[i * mask_width + j];
            }
        }
        if (row_o < height && col_o < width) {
            output[row_o * width + col_o] = result;
        }
    }
}