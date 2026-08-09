#pragma once

#include <cuda_fp16.h>

constexpr int W4A16_THREADS = 256;
constexpr int W4A16_GROUP_SIZE = 128;
constexpr int W4A16_ROWS_PER_BLOCK_V1 = 256;
constexpr int W4A16_ROWS_PER_BLOCK_WARP = 8;

__global__ void w4a16_v1_naive(const unsigned int* __restrict__ qweight,
                               const __half* __restrict__ scales,
                               const __half* __restrict__ zeros,
                               const __half* __restrict__ x,
                               __half* __restrict__ y,
                               int N, int K, int G);

__global__ void w4a16_v2_warp_row(const unsigned int* __restrict__ qweight,
                                  const __half* __restrict__ scales,
                                  const __half* __restrict__ zeros,
                                  const __half* __restrict__ x,
                                  __half* __restrict__ y,
                                  int N, int K, int G);

__global__ void w4a16_v3_int4(const unsigned int* __restrict__ qweight,
                              const __half* __restrict__ scales,
                              const __half* __restrict__ zeros,
                              const __half* __restrict__ x,
                              __half* __restrict__ y,
                              int N, int K, int G);

__global__ void w4a16_v4_shared_x(const unsigned int* __restrict__ qweight,
                                  const __half* __restrict__ scales,
                                  const __half* __restrict__ zeros,
                                  const __half* __restrict__ x,
                                  __half* __restrict__ y,
                                  int N, int K, int G);
