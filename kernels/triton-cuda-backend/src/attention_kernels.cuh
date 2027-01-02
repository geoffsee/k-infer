#pragma once

#include <cuda_runtime.h>

// LFM2 attention uses a fixed 64-wide head. The attention kernels live in this
// header so the engine and the native kernel test compile the same source.
constexpr int kHeadDim = 64;

__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Decode attention with a sequence-length-sized score buffer in dynamic shared
// memory. It caps the context at the shared-memory budget (32 KiB by default)
// and is kept for A/B comparison against the streaming kernel below.
__global__ void KAttention(
    const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
    float* __restrict__ out, int pos0, int heads, int kv_heads, float scale) {
  extern __shared__ float scores[];
  __shared__ float qs[kHeadDim];
  __shared__ float red[2 * kHeadDim];
  __shared__ float stat[2];
  const int m = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int kvh = h / (heads / kv_heads);
  const int kv_dim = kv_heads * kHeadDim;
  const int L = pos0 + m + 1;
  if (tid < kHeadDim) qs[tid] = q[(size_t(m) * heads + h) * kHeadDim + tid];
  __syncthreads();
  float mx = -INFINITY;
  for (int t = tid; t < L; t += blockDim.x) {
    const float* kr = kc + size_t(t) * kv_dim + kvh * kHeadDim;
    float d = 0.0f;
#pragma unroll 16
    for (int i = 0; i < kHeadDim; ++i) d += qs[i] * kr[i];
    d *= scale;
    scores[t] = d;
    mx = fmaxf(mx, d);
  }
  mx = WarpMax(mx);
  if ((tid & 31) == 0) red[tid / 32] = mx;
  __syncthreads();
  if (tid == 0) {
    float v = red[0];
    for (int i = 1; i < blockDim.x / 32; ++i) v = fmaxf(v, red[i]);
    stat[0] = v;
  }
  __syncthreads();
  float sum = 0.0f;
  for (int t = tid; t < L; t += blockDim.x) {
    const float e = __expf(scores[t] - stat[0]);
    scores[t] = e;
    sum += e;
  }
  sum = WarpSum(sum);
  __syncthreads();
  if ((tid & 31) == 0) red[tid / 32] = sum;
  __syncthreads();
  if (tid == 0) {
    float v = 0.0f;
    for (int i = 0; i < blockDim.x / 32; ++i) v += red[i];
    stat[1] = v;
  }
  __syncthreads();
  const int d = tid & (kHeadDim - 1);
  const int half = tid / kHeadDim;
  const int halves = blockDim.x / kHeadDim;
  float acc = 0.0f;
  for (int t = half; t < L; t += halves) acc += scores[t] * vc[size_t(t) * kv_dim + kvh * kHeadDim + d];
  red[half * kHeadDim + d] = acc;
  __syncthreads();
  if (tid < kHeadDim) {
    float v = 0.0f;
    for (int i = 0; i < halves; ++i) v += red[i * kHeadDim + tid];
    out[(size_t(m) * heads + h) * kHeadDim + tid] = v / stat[1];
  }
}

// Streaming attention with an online softmax. One block per (query row, head);
// four warps split the key range and merge their (max, sum, output) partials, so
// nothing is sized by sequence length and the context limit is the KV
// allocation instead of the shared-memory budget.
__global__ void KAttentionStream(
    const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
    float* __restrict__ out, int pos0, int heads, int kv_heads, float scale) {
  __shared__ float qs[kHeadDim];
  __shared__ float part_o[4][kHeadDim];
  __shared__ float part_m[4];
  __shared__ float part_s[4];
  __shared__ float merge[2];

  const int m = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int kvh = h / (heads / kv_heads);
  const int kv_dim = kv_heads * kHeadDim;
  const int L = pos0 + m + 1;
  if (tid < kHeadDim) qs[tid] = q[(size_t(m) * heads + h) * kHeadDim + tid] * scale;
  __syncthreads();

  constexpr int r = kHeadDim / 32;
  float qr[r];
  float orr[r];
#pragma unroll
  for (int i = 0; i < r; ++i) {
    qr[i] = qs[lane + 32 * i];
    orr[i] = 0.0f;
  }

  float mx = -INFINITY;
  float sum = 0.0f;
  for (int t = warp; t < L; t += 4) {
    const float* kr = kc + size_t(t) * kv_dim + kvh * kHeadDim;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < r; ++i) dot += qr[i] * kr[lane + 32 * i];
    const float s = WarpSum(dot);
    const float nm = fmaxf(mx, s);
    const float alpha = __expf(mx - nm);
    const float p = __expf(s - nm);
    sum = sum * alpha + p;
    const float* vr = vc + size_t(t) * kv_dim + kvh * kHeadDim;
#pragma unroll
    for (int i = 0; i < r; ++i) orr[i] = orr[i] * alpha + p * vr[lane + 32 * i];
    mx = nm;
  }

  if (lane == 0) {
    part_m[warp] = mx;
    part_s[warp] = sum;
  }
#pragma unroll
  for (int i = 0; i < r; ++i) part_o[warp][lane + 32 * i] = orr[i];
  __syncthreads();

  if (tid == 0) {
    float gm = part_m[0];
    for (int w = 1; w < 4; ++w) gm = fmaxf(gm, part_m[w]);
    float gs = 0.0f;
    for (int w = 0; w < 4; ++w) gs += __expf(part_m[w] - gm) * part_s[w];
    merge[0] = gm;
    merge[1] = 1.0f / fmaxf(gs, 1e-30f);
  }
  __syncthreads();

  for (int d = tid; d < kHeadDim; d += blockDim.x) {
    float acc = 0.0f;
    for (int w = 0; w < 4; ++w) acc += __expf(part_m[w] - merge[0]) * part_o[w][d];
    out[(size_t(m) * heads + h) * kHeadDim + d] = acc * merge[1];
  }
}
