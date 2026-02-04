#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void convolution_2D_cpu(float *input, float *output, float *mask, int width, int height, int mask_width) {
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            float result = 0.0f;
            for (int i = 0; i < mask_width; i++) {
                for (int j = 0; j < mask_width; j++) {
                    int r = row + i - mask_width / 2;
                    int c = col + j - mask_width / 2;
                    if (r >= 0 && r < height && c >= 0 && c < width) {
                        result += input[r * width + c] * mask[i * mask_width + j];
                    }
                }
            }
            output[row * width + col] = result;
        }
    }
}