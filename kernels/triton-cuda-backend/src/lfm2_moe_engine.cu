#include "lfm2_moe_engine.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace triton::backend::cuda {
namespace {

using Clock = std::chrono::steady_clock;
double ElapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr int kPrefillChunkMax = 64;
constexpr int kHeadDim = 64;
constexpr int kMaxExperts = 128;
constexpr int kGemvMt = 4;

#define CUDA_TRY(expr)                                                         \
  do {                                                                         \
    cudaError_t e__ = (expr);                                                  \
    if (e__ != cudaSuccess) {                                                  \
      if (err) *err = std::string(#expr) + ": " + cudaGetErrorString(e__);     \
      return false;                                                            \
    }                                                                          \
  } while (0)

// ---------------------------------------------------------------- kernels

__device__ __forceinline__ float Bf16(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }

__device__ __forceinline__ float Fp8E4M3(uint8_t v) {
  __nv_fp8_e4m3 t;
  t.__x = v;
  return static_cast<float>(t);
}

__device__ __forceinline__ float E2M1(int n) {
  const int e = (n >> 1) & 3;
  const float m = (n & 1) ? 0.5f : 0.0f;
  const float mag = e == 0 ? m : (1.0f + m) * float(1 << (e - 1));
  return (n & 8) ? -mag : mag;
}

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

__device__ __forceinline__ void LoadFp4Lut(float2* lut) {
  for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = make_float2(E2M1(i & 15), E2M1(i >> 4));
  __syncthreads();
}

// One warp per output row. Weight row: K/2 bytes of packed E2M1 (low nibble = even element),
// K/16 FP8 E4M3 block scales, one FP32 tensor scale.
__device__ __forceinline__ void Fp4Row(
    const float2* lut, const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, float s2,
    const float* __restrict__ x, int M, int K, float* __restrict__ y, int ldy, int n, int lane) {
  const int groups = K >> 4;
  const uint2* wr = reinterpret_cast<const uint2*>(w + size_t(n) * (K >> 1));
  const uint8_t* sr = sc + size_t(n) * groups;
  for (int m0 = 0; m0 < M; m0 += kGemvMt) {
    float acc[kGemvMt] = {};
    for (int g = lane; g < groups; g += 32) {
      const uint2 pk = wr[g];
      const float s = Fp8E4M3(sr[g]);
      float wv[16];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float2 lo = lut[(pk.x >> (8 * b)) & 0xFF];
        const float2 hi = lut[(pk.y >> (8 * b)) & 0xFF];
        wv[2 * b] = lo.x;
        wv[2 * b + 1] = lo.y;
        wv[8 + 2 * b] = hi.x;
        wv[8 + 2 * b + 1] = hi.y;
      }
#pragma unroll
      for (int mi = 0; mi < kGemvMt; ++mi) {
        if (m0 + mi < M) {
          const float4* xr = reinterpret_cast<const float4*>(x + size_t(m0 + mi) * K + g * 16);
          float d = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float4 v = xr[j];
            d += wv[4 * j] * v.x + wv[4 * j + 1] * v.y + wv[4 * j + 2] * v.z + wv[4 * j + 3] * v.w;
          }
          acc[mi] += d * s;
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < kGemvMt; ++mi) {
      const float r = WarpSum(acc[mi]);
      if (lane == 0 && m0 + mi < M) y[size_t(m0 + mi) * ldy + n] = r * s2;
    }
  }
}

__global__ void KFp4Gemv(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, float s2,
    const float* __restrict__ x, int M, int K, float* __restrict__ y, int N) {
  __shared__ float2 lut[256];
  LoadFp4Lut(lut);
  const int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (n >= N) return;
  Fp4Row(lut, w, sc, s2, x, M, K, y, N, n, threadIdx.x & 31);
}

struct ExpertTable {
  const uint8_t* const* w;
  const uint8_t* const* s;
  const float* s2;
};

// blockIdx.y = slot. Input row = x[slot / x_div]; output row = y[slot].
__global__ void KFp4GemvMoe(
    ExpertTable tab, const int* __restrict__ slot_expert, const float* __restrict__ x, int x_div,
    int K, float* __restrict__ y, int N) {
  __shared__ float2 lut[256];
  LoadFp4Lut(lut);
  const int slot = blockIdx.y;
  const int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (n >= N) return;
  const int e = slot_expert[slot];
  Fp4Row(lut, tab.w[e], tab.s[e], tab.s2[e], x + size_t(slot / x_div) * K, 1, K, y + size_t(slot) * N,
         N, n, threadIdx.x & 31);
}

__device__ __forceinline__ void Bf16Rows(
    const uint16_t* __restrict__ w, const float* __restrict__ x, int M, int K, float* __restrict__ y,
    int N) {
  const int n = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (n >= N) return;
  const uint4* wr = reinterpret_cast<const uint4*>(w + size_t(n) * K);
  const int chunks = K >> 3;
  for (int m0 = 0; m0 < M; m0 += kGemvMt) {
    float acc[kGemvMt] = {};
    for (int c = lane; c < chunks; c += 32) {
      const uint4 pk = wr[c];
      const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
      float wv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wv[2 * i] = __uint_as_float(words[i] << 16);
        wv[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
      }
#pragma unroll
      for (int mi = 0; mi < kGemvMt; ++mi) {
        if (m0 + mi < M) {
          const float4* xr = reinterpret_cast<const float4*>(x + size_t(m0 + mi) * K + c * 8);
          const float4 a = xr[0], b = xr[1];
          acc[mi] += wv[0] * a.x + wv[1] * a.y + wv[2] * a.z + wv[3] * a.w + wv[4] * b.x +
                     wv[5] * b.y + wv[6] * b.z + wv[7] * b.w;
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < kGemvMt; ++mi) {
      const float r = WarpSum(acc[mi]);
      if (lane == 0 && m0 + mi < M) y[size_t(m0 + mi) * N + n] = r;
    }
  }
}

__global__ void KBf16Gemv(const uint16_t* w, const float* x, int M, int K, float* y, int N) {
  Bf16Rows(w, x, M, K, y, N);
}

__global__ void KBf16GemvMoe(ExpertTable tab, const int* experts, const float* x, int x_div,
                             int K, float* y, int N) {
  const int slot = blockIdx.y;
  const auto* w = reinterpret_cast<const uint16_t*>(tab.w[experts[slot]]);
  Bf16Rows(w, x + size_t(slot / x_div) * K, 1, K, y + size_t(slot) * N, N);
}

__global__ void KEmbed(const int* __restrict__ tok, const uint16_t* __restrict__ table, float* x, int H) {
  const int m = blockIdx.x;
  const uint16_t* row = table + size_t(tok[m]) * H;
  for (int d = threadIdx.x; d < H; d += blockDim.x) x[size_t(m) * H + d] = Bf16(row[d]);
}

__global__ void KRmsNorm(
    const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y, int H, float eps) {
  const int m = blockIdx.x;
  const float* xr = x + size_t(m) * H;
  float ss = 0.0f;
  for (int d = threadIdx.x; d < H; d += blockDim.x) ss += xr[d] * xr[d];
  __shared__ float part[32];
  ss = WarpSum(ss);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.0f;
    v = WarpSum(v);
    if (threadIdx.x == 0) part[0] = rsqrtf(v / H + eps);
  }
  __syncthreads();
  const float r = part[0];
  for (int d = threadIdx.x; d < H; d += blockDim.x) y[size_t(m) * H + d] = Bf16(w[d]) * (xr[d] * r);
}

// One warp per (token, head); head_dim 64. Per-head RMSNorm, then non-interleaved RoPE.
__global__ void KHeadNormRope(
    float* t, const uint16_t* __restrict__ w, int heads, int pos0, const float* __restrict__ inv_freq,
    float eps) {
  const int lane = threadIdx.x;
  const int m = blockIdx.x / heads;
  float* v = t + size_t(blockIdx.x) * kHeadDim;
  float a = v[lane], b = v[lane + 32];
  const float r = rsqrtf(WarpSum(a * a + b * b) / kHeadDim + eps);
  a = Bf16(w[lane]) * (a * r);
  b = Bf16(w[lane + 32]) * (b * r);
  const float ang = float(pos0 + m) * inv_freq[lane];
  const float c = cosf(ang), s = sinf(ang);
  v[lane] = a * c - b * s;
  v[lane + 32] = b * c + a * s;
}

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

// bcx row = [B | C | x] (3H). Depthwise causal conv (kernel 3) over B*x with a rolling 2-step state.
__global__ void KShortConv(
    const float* __restrict__ bcx, const uint16_t* __restrict__ w, float* state, float* __restrict__ y,
    int M, int H) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H) return;
  const float w0 = Bf16(w[c * 3]), w1 = Bf16(w[c * 3 + 1]), w2 = Bf16(w[c * 3 + 2]);
  float s0 = state[c], s1 = state[H + c];
  for (int m = 0; m < M; ++m) {
    const float* row = bcx + size_t(m) * 3 * H;
    const float bx = row[c] * row[2 * H + c];
    const float conv = w0 * s0 + w1 * s1 + w2 * bx;
    y[size_t(m) * H + c] = row[H + c] * conv;
    s0 = s1;
    s1 = bx;
  }
  state[c] = s0;
  state[H + c] = s1;
}

__global__ void KSwiGlu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ h, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float a = g[i];
    h[i] = a / (1.0f + __expf(-a)) * u[i];
  }
}

__global__ void KAdd(float* __restrict__ x, const float* __restrict__ p, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += p[i];
}

__global__ void KRoute(
    const float* __restrict__ logits, const float* __restrict__ bias, int M, int E, int K, bool norm,
    float scale, int* slot_expert, float* slot_weight) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  float sig[kMaxExperts];
  bool used[kMaxExperts];
  for (int e = 0; e < E; ++e) {
    sig[e] = 1.0f / (1.0f + __expf(-logits[size_t(m) * E + e]));
    used[e] = false;
  }
  float total = 0.0f;
  for (int k = 0; k < K; ++k) {
    int best = -1;
    float best_score = -INFINITY;
    for (int e = 0; e < E; ++e) {
      const float s = sig[e] + (bias ? bias[e] : 0.0f);
      if (!used[e] && s > best_score) {
        best_score = s;
        best = e;
      }
    }
    used[best] = true;
    slot_expert[m * K + k] = best;
    slot_weight[m * K + k] = sig[best];
    total += sig[best];
  }
  for (int k = 0; k < K; ++k) {
    float w = slot_weight[m * K + k];
    if (norm) w /= (total + 1e-6f);
    slot_weight[m * K + k] = w * scale;
  }
}

__global__ void KMoeCombine(
    float* __restrict__ x, const float* __restrict__ down, const float* __restrict__ slot_weight, int K,
    int H) {
  const int m = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) return;
  float acc = 0.0f;
  for (int k = 0; k < K; ++k) acc += slot_weight[m * K + k] * down[(size_t(m) * K + k) * H + d];
  x[size_t(m) * H + d] += acc;
}

__global__ void KAccumRows(const float* __restrict__ rows, float* __restrict__ acc, int M, int H) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= H) return;
  float s = 0.0f;
  for (int m = 0; m < M; ++m) s += rows[size_t(m) * H + d];
  acc[d] += s;
}

// ---------------------------------------------------------------- safetensors

struct TensorRef {
  std::string dtype;
  std::vector<int64_t> shape;
  const uint8_t* host = nullptr;
  size_t bytes = 0;
};

struct MappedFile {
  void* base = nullptr;
  size_t size = 0;
  ~MappedFile() {
    if (base) munmap(base, size);
  }
};

}  // namespace

struct LinearWeights {
  const uint8_t* w = nullptr;
  const uint8_t* s = nullptr;
  float s2 = 1.0f;
  int n = 0, k = 0;
};

struct LayerWeights {
  const uint16_t* operator_norm = nullptr;
  const uint16_t* ffn_norm = nullptr;
  bool attention = false;
  LinearWeights in_proj, conv_out;
  const uint16_t* conv_w = nullptr;
  LinearWeights q, k, v, o;
  const uint16_t* q_ln = nullptr;
  const uint16_t* k_ln = nullptr;
  bool dense = false;
  LinearWeights w1, w2, w3;
  const uint16_t* gate = nullptr;
  const float* expert_bias = nullptr;
  ExpertTable e_w1{}, e_w2{}, e_w3{};
  float* kc = nullptr;
  float* vc = nullptr;
  float* conv_state = nullptr;
};

struct Lfm2MoeEngine::Impl {
  std::vector<std::unique_ptr<MappedFile>> files;
  std::unordered_map<std::string, TensorRef> tensors;
  uint8_t* arena = nullptr;
  bool bf16 = false;
  size_t arena_used = 0, arena_size = 0;
  std::vector<void*> allocations;
  std::vector<LayerWeights> layers;
  const uint16_t* embed = nullptr;
  const uint16_t* final_norm = nullptr;
  float* inv_freq = nullptr;
  cudaStream_t stream = nullptr;
  std::string device;

  float *x = nullptr, *xn = nullptr, *proj = nullptr, *big1 = nullptr, *big2 = nullptr, *big3 = nullptr;
  float *q = nullptr, *k = nullptr, *v = nullptr, *att = nullptr, *router = nullptr, *slot_w = nullptr;
  float *down = nullptr, *logits = nullptr, *pool = nullptr;
  int *tokens = nullptr, *slot_e = nullptr;
  std::vector<float> host_logits;

  ~Impl() {
    for (void* p : allocations) cudaFree(p);
    if (stream) cudaStreamDestroy(stream);
  }

  template <typename T>
  bool Alloc(T** out, size_t count, std::string* err, uint64_t* counter = nullptr) {
    void* p = nullptr;
    CUDA_TRY(cudaMalloc(&p, count * sizeof(T)));
    CUDA_TRY(cudaMemset(p, 0, count * sizeof(T)));
    allocations.push_back(p);
    *out = static_cast<T*>(p);
    if (counter) *counter += count * sizeof(T);
    return true;
  }

  const TensorRef* Find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
  }

  const uint8_t* Upload(const TensorRef& t) {
    arena_used = (arena_used + 255) & ~size_t(255);
    if (arena_used > arena_size || t.bytes > arena_size - arena_used)
      throw std::runtime_error("Weight arena exhausted");
    uint8_t* dst = arena + arena_used;
    const auto result = cudaMemcpy(dst, t.host, t.bytes, cudaMemcpyHostToDevice);
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    arena_used += t.bytes;
    return dst;
  }

  bool Need(const std::string& name, const TensorRef** out, std::string* err) {
    *out = Find(name);
    if (!*out && err) *err = "Missing tensor " + name;
    return *out != nullptr;
  }

  bool Bf16(const std::string& name, size_t elements, const uint16_t** out, std::string* err) {
    const TensorRef* t = nullptr;
    if (!Need(name, &t, err)) return false;
    if (t->dtype != "BF16" || t->bytes != elements * sizeof(uint16_t)) {
      if (err) *err = "Unexpected BF16 tensor type or size: " + name;
      return false;
    }
    *out = reinterpret_cast<const uint16_t*>(Upload(*t));
    return true;
  }

  static float HostScalarF32(const TensorRef& t) {
    float v = 0.0f;
    std::memcpy(&v, t.host, sizeof(float));
    return v;
  }

  bool LoadLinear(const std::string& base, int n, int k, LinearWeights* out, std::string* err) {
    const TensorRef *w = nullptr, *s = nullptr, *s2 = nullptr;
    if (!Need(base + ".weight", &w, err)) return false;
    if (n <= 0 || k <= 0 || w->shape.size() != 2 || w->shape[0] != n ||
        w->shape[1] != (bf16 ? k : k / 2)) {
      if (err) *err = "Unexpected projection dimensions: " + base;
      return false;
    }
    if (bf16) {
      if (w->dtype != "BF16" || k % 8 ||
          w->bytes != size_t(w->shape[0]) * w->shape[1] * sizeof(uint16_t)) {
        if (err) *err = "Invalid BF16 projection: " + base;
        return false;
      }
      out->n = int(w->shape[0]);
      out->k = int(w->shape[1]);
      out->w = Upload(*w);
      return true;
    }
    if (!Need(base + ".weight_scale", &s, err) ||
        !Need(base + ".weight_scale_2", &s2, err))
      return false;
    if (w->dtype != "U8" || s->dtype != "F8_E4M3" || s2->dtype != "F32" || w->shape.size() != 2) {
      if (err) *err = base + " is not a ModelOpt NVFP4 linear";
      return false;
    }
    out->n = int(w->shape[0]);
    out->k = int(w->shape[1] * 2);
    if (out->k % 16 != 0 || s->shape.size() != 2 || s->shape[0] != n || s->shape[1] != k / 16 ||
        w->bytes != size_t(n) * k / 2 || s->bytes != size_t(n) * k / 16 || s2->bytes != sizeof(float)) {
      if (err) *err = base + " has unexpected NVFP4 scale shape";
      return false;
    }
    out->w = Upload(*w);
    out->s = Upload(*s);
    out->s2 = HostScalarF32(*s2);
    return true;
  }
};

Lfm2MoeEngine::Lfm2MoeEngine() : impl_(std::make_unique<Impl>()) {}
Lfm2MoeEngine::~Lfm2MoeEngine() = default;

std::string Lfm2MoeEngine::device_name() const { return impl_->device; }

bool Lfm2MoeEngine::Initialize(const std::string& dir, std::string* err, int32_t max_seq_override) try {
  auto t_start = Clock::now();
  auto& I = *impl_;

  auto t0 = Clock::now();
  CUDA_TRY(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CUDA_TRY(cudaGetDeviceProperties(&prop, 0));
  I.device = std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";
  CUDA_TRY(cudaStreamCreateWithFlags(&I.stream, cudaStreamNonBlocking));
  load_metrics_.cuda_init_ms = ElapsedMs(t0, Clock::now());

  // config.json
  t0 = Clock::now();
  nlohmann::json cfg;
  try {
    std::ifstream f(dir + "/config.json");
    if (!f) {
      if (err) *err = "Missing model config.json at " + dir;
      return false;
    }
    cfg = nlohmann::json::parse(f);
  } catch (const std::exception& ex) {
    if (err) *err = std::string("Invalid config.json: ") + ex.what();
    return false;
  }
  config_.model_type = cfg.value("model_type", "");
  if (config_.model_type != "lfm2_moe") {
    if (err) *err = "CUDA backend supports model_type lfm2_moe, got '" + config_.model_type + "'";
    return false;
  }
  const auto qcfg = cfg.value("quantization_config", nlohmann::json::object());
  I.bf16 = qcfg.empty() && cfg.value("dtype", cfg.value("torch_dtype", "")) == "bfloat16";
  config_.quant_bits = load_metrics_.quant_bits = I.bf16 ? 16 : 4;
  if (!I.bf16 && qcfg.value("quant_algo", "") != "NVFP4") {
    if (err) *err = "CUDA backend supports BF16 and ModelOpt NVFP4 checkpoints";
    return false;
  }
  config_.hidden_size = cfg.at("hidden_size");
  config_.intermediate_size = cfg.at("intermediate_size");
  config_.moe_intermediate_size = cfg.at("moe_intermediate_size");
  config_.num_hidden_layers = cfg.at("num_hidden_layers");
  config_.num_dense_layers = cfg.value("num_dense_layers", 0);
  config_.num_attention_heads = cfg.at("num_attention_heads");
  config_.num_key_value_heads = cfg.at("num_key_value_heads");
  config_.num_experts = cfg.at("num_experts");
  config_.num_experts_per_tok = cfg.at("num_experts_per_tok");
  config_.conv_kernel = cfg.value("conv_L_cache", 3);
  config_.vocab_size = cfg.at("vocab_size");
  config_.norm_eps = cfg.value("norm_eps", 1e-5f);
  config_.routed_scaling_factor = cfg.value("routed_scaling_factor", 1.0f);
  config_.norm_topk_prob = cfg.value("norm_topk_prob", true);
  config_.use_expert_bias = cfg.value("use_expert_bias", false);
  if (cfg.contains("rope_parameters")) {
    config_.rope_theta = cfg["rope_parameters"].value("rope_theta", 10000.0f);
    if (cfg["rope_parameters"].value("rope_type", "default") != "default") {
      if (err) *err = "Only default RoPE is supported";
      return false;
    }
  } else {
    config_.rope_theta = cfg.value("rope_theta", 10000.0f);
  }
  const int32_t max_pos = cfg.value("max_position_embeddings", 4096);
  const int32_t cap = max_seq_override > 0 ? max_seq_override : 4096;
  config_.max_seq_len = std::min({max_pos, cap, 8192});
  for (const auto& t : cfg.at("layer_types")) config_.is_attention.push_back(t.get<std::string>() != "conv");
  if (config_.num_attention_heads <= 0 || config_.num_key_value_heads <= 0 ||
      config_.hidden_size % config_.num_attention_heads != 0 ||
      config_.num_attention_heads % config_.num_key_value_heads || config_.num_experts_per_tok <= 0 ||
      config_.num_experts_per_tok > config_.num_experts || int(config_.is_attention.size()) != config_.num_hidden_layers || config_.head_dim() != kHeadDim ||
      config_.conv_kernel != 3 || config_.num_experts > kMaxExperts || cfg.value("conv_bias", false)) {
    if (err) *err = "Unsupported lfm2_moe geometry (needs head_dim 64, conv kernel 3, no conv bias)";
    return false;
  }
  load_metrics_.config_parse_ms = ElapsedMs(t0, Clock::now());

  // tokenizer
  t0 = Clock::now();
  metal::TokenizerLoadTiming tok_timing;
  if (!tokenizer_.Load(dir + "/tokenizer.json", err, &tok_timing)) return false;
  load_metrics_.tokenizer_total_ms = ElapsedMs(t0, Clock::now());
  auto add_stop = [&](int32_t id) {
    if (id >= 0 && std::find(config_.stop_token_ids.begin(), config_.stop_token_ids.end(), id) ==
                       config_.stop_token_ids.end())
      config_.stop_token_ids.push_back(id);
  };
  if (cfg.contains("eos_token_id")) {
    if (cfg["eos_token_id"].is_array())
      for (const auto& v : cfg["eos_token_id"]) add_stop(v.get<int32_t>());
    else
      add_stop(cfg["eos_token_id"].get<int32_t>());
  }
  add_stop(tokenizer_.TokenId("<|im_end|>"));
  add_stop(tokenizer_.TokenId("<|endoftext|>"));

  // safetensors headers (mmap)
  t0 = Clock::now();
  std::vector<std::string> shards;
  try {
    std::ifstream f(dir + "/model.safetensors.index.json");
    if (f) {
      auto idx = nlohmann::json::parse(f);
      std::map<std::string, int> uniq;
      for (auto& [k, v] : idx.at("weight_map").items()) uniq[v.get<std::string>()] = 1;
      for (auto& [k, v] : uniq) shards.push_back(k);
    } else {
      shards.push_back("model.safetensors");
    }
  } catch (const std::exception& ex) {
    if (err) *err = std::string("Failed parsing model.safetensors.index.json: ") + ex.what();
    return false;
  }
  for (const auto& name : shards) {
    const std::string path = dir + "/" + name;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      if (err) *err = "Cannot open " + path;
      return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
      close(fd);
      if (err) *err = "Invalid safetensors shard: " + name;
      return false;
    }
    auto mf = std::make_unique<MappedFile>();
    mf->size = size_t(st.st_size);
    mf->base = mmap(nullptr, mf->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mf->base == MAP_FAILED) {
      mf->base = nullptr;
      if (err) *err = "mmap failed for " + path;
      return false;
    }
    const auto* bytes = static_cast<const uint8_t*>(mf->base);
    uint64_t hlen = 0;
    std::memcpy(&hlen, bytes, 8);
    if (hlen > mf->size - 8) throw std::runtime_error("Truncated safetensors header: " + name);
    auto header = nlohmann::json::parse(bytes + 8, bytes + 8 + hlen);
    const uint8_t* data = bytes + 8 + hlen;
    for (auto& [key, val] : header.items()) {
      if (key == "__metadata__") continue;
      TensorRef t;
      t.dtype = val.at("dtype");
      t.shape = val.at("shape").get<std::vector<int64_t>>();
      const auto offs = val.at("data_offsets").get<std::vector<uint64_t>>();
      if (offs.size() != 2 || offs[0] > offs[1] || offs[1] > mf->size - 8 - hlen)
        throw std::runtime_error("Invalid safetensors offsets: " + key);
      t.host = data + offs[0];
      t.bytes = size_t(offs[1] - offs[0]);
      I.tensors.emplace(key, std::move(t));
    }
    I.files.push_back(std::move(mf));
  }
  load_metrics_.num_shards = uint32_t(shards.size());
  load_metrics_.safetensors_header_ms = ElapsedMs(t0, Clock::now());

  // upload weights into one device arena
  t0 = Clock::now();
  size_t total = 0;
  for (const auto& [name, t] : I.tensors) {
    if (t.shape.empty()) continue;  // scalar scales stay on the host
    total += (t.bytes + 255) & ~size_t(255);
  }
  I.arena_size = total + 256;
  if (!I.Alloc(&I.arena, I.arena_size, err)) return false;
  load_metrics_.weight_bytes = I.arena_size;

  const int H = config_.hidden_size, E = config_.num_experts;
  if (!I.Bf16("model.embed_tokens.weight", size_t(config_.vocab_size) * H, &I.embed, err)) return false;
  if (!I.Bf16("model.embedding_norm.weight", H, &I.final_norm, err)) return false;
  if (I.Find("lm_head.weight")) {
    if (err) *err = "Untied lm_head is not supported";
    return false;
  }
  I.layers.resize(size_t(config_.num_hidden_layers));
  for (int l = 0; l < config_.num_hidden_layers; ++l) {
    auto& L = I.layers[size_t(l)];
    const std::string p = "model.layers." + std::to_string(l) + ".";
    L.attention = config_.is_attention[size_t(l)];
    L.dense = l < config_.num_dense_layers;
    if (!I.Bf16(p + "operator_norm.weight", H, &L.operator_norm, err) ||
        !I.Bf16(p + "ffn_norm.weight", H, &L.ffn_norm, err))
      return false;
    if (L.attention) {
      if (!I.LoadLinear(p + "self_attn.q_proj", H, H, &L.q, err) || !I.LoadLinear(p + "self_attn.k_proj", config_.kv_dim(), H, &L.k, err) ||
          !I.LoadLinear(p + "self_attn.v_proj", config_.kv_dim(), H, &L.v, err) || !I.LoadLinear(p + "self_attn.out_proj", H, H, &L.o, err) ||
          !I.Bf16(p + "self_attn.q_layernorm.weight", kHeadDim, &L.q_ln, err) ||
          !I.Bf16(p + "self_attn.k_layernorm.weight", kHeadDim, &L.k_ln, err))
        return false;
    } else {
      if (!I.LoadLinear(p + "conv.in_proj", 3 * H, H, &L.in_proj, err) || !I.LoadLinear(p + "conv.out_proj", H, H, &L.conv_out, err) ||
          !I.Bf16(p + "conv.conv.weight", size_t(3) * H, &L.conv_w, err))
        return false;
    }
    if (L.dense) {
      if (!I.LoadLinear(p + "feed_forward.w1", config_.intermediate_size, H, &L.w1, err) || !I.LoadLinear(p + "feed_forward.w2", H, config_.intermediate_size, &L.w2, err) ||
          !I.LoadLinear(p + "feed_forward.w3", config_.intermediate_size, H, &L.w3, err))
        return false;
    } else {
      if (!I.Bf16(p + "feed_forward.gate.weight", size_t(E) * H, &L.gate, err)) return false;
      if (config_.use_expert_bias) {
        const TensorRef* b = nullptr;
        if (!I.Need(p + "feed_forward.expert_bias", &b, err)) return false;
        if (b->dtype != "F32" || b->bytes != size_t(E) * sizeof(float))
          throw std::runtime_error("Unexpected expert bias: " + p);
        L.expert_bias = reinterpret_cast<const float*>(I.Upload(*b));
      }
      std::vector<const uint8_t*> hw[3], hs[3];
      std::vector<float> hs2[3];
      const char* names[3] = {"w1", "w2", "w3"};
      for (int e = 0; e < E; ++e) {
        for (int j = 0; j < 3; ++j) {
          LinearWeights lin;
          const int im = config_.moe_intermediate_size;
          if (!I.LoadLinear(p + "feed_forward.experts." + std::to_string(e) + "." + names[j],
                            j == 1 ? H : im, j == 1 ? im : H, &lin, err)) return false;
          hw[j].push_back(lin.w);
          hs[j].push_back(lin.s);
          hs2[j].push_back(lin.s2);
        }
      }
      ExpertTable* tabs[3] = {&L.e_w1, &L.e_w2, &L.e_w3};
      for (int j = 0; j < 3; ++j) {
        const uint8_t** dw = nullptr;
        const uint8_t** ds = nullptr;
        float* ds2 = nullptr;
        if (!I.Alloc(&dw, size_t(E), err) || !I.Alloc(&ds, size_t(E), err) || !I.Alloc(&ds2, size_t(E), err))
          return false;
        CUDA_TRY(cudaMemcpy(dw, hw[j].data(), sizeof(void*) * E, cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMemcpy(ds, hs[j].data(), sizeof(void*) * E, cudaMemcpyHostToDevice));
        CUDA_TRY(cudaMemcpy(ds2, hs2[j].data(), sizeof(float) * E, cudaMemcpyHostToDevice));
        *tabs[j] = ExpertTable{dw, ds, ds2};
      }
    }
  }
  CUDA_TRY(cudaDeviceSynchronize());
  load_metrics_.weights_upload_ms = ElapsedMs(t0, Clock::now());
  I.files.clear();  // weights now live on the device
  I.tensors.clear();

  // caches + activations
  t0 = Clock::now();
  const int S = kPrefillChunkMax * config_.num_experts_per_tok;
  const size_t big = std::max({size_t(kPrefillChunkMax) * 3 * H, size_t(kPrefillChunkMax) * config_.intermediate_size,
                               size_t(S) * config_.moe_intermediate_size});
  uint64_t& act = load_metrics_.activation_bytes;
  uint64_t& kvb = load_metrics_.kv_cache_bytes;
  if (!I.Alloc(&I.x, size_t(kPrefillChunkMax) * H, err, &act) || !I.Alloc(&I.xn, size_t(kPrefillChunkMax) * H, err, &act) ||
      !I.Alloc(&I.proj, size_t(kPrefillChunkMax) * H, err, &act) || !I.Alloc(&I.big1, big, err, &act) ||
      !I.Alloc(&I.big2, big, err, &act) || !I.Alloc(&I.big3, big, err, &act) ||
      !I.Alloc(&I.q, size_t(kPrefillChunkMax) * config_.q_dim(), err, &act) ||
      !I.Alloc(&I.k, size_t(kPrefillChunkMax) * config_.kv_dim(), err, &act) ||
      !I.Alloc(&I.v, size_t(kPrefillChunkMax) * config_.kv_dim(), err, &act) ||
      !I.Alloc(&I.att, size_t(kPrefillChunkMax) * config_.q_dim(), err, &act) ||
      !I.Alloc(&I.router, size_t(kPrefillChunkMax) * E, err, &act) || !I.Alloc(&I.slot_w, size_t(S), err, &act) ||
      !I.Alloc(&I.slot_e, size_t(S), err, &act) || !I.Alloc(&I.down, size_t(S) * H, err, &act) ||
      !I.Alloc(&I.logits, size_t(config_.vocab_size), err, &act) || !I.Alloc(&I.pool, size_t(H), err, &act) ||
      !I.Alloc(&I.tokens, size_t(kPrefillChunkMax), err, &act))
    return false;
  for (auto& L : I.layers) {
    if (L.attention) {
      if (!I.Alloc(&L.kc, size_t(config_.max_seq_len) * config_.kv_dim(), err, &kvb) ||
          !I.Alloc(&L.vc, size_t(config_.max_seq_len) * config_.kv_dim(), err, &kvb))
        return false;
    } else if (!I.Alloc(&L.conv_state, size_t(2) * H, err, &kvb)) {
      return false;
    }
  }
  std::vector<float> inv(kHeadDim / 2);
  for (int i = 0; i < kHeadDim / 2; ++i)
    inv[size_t(i)] = 1.0f / std::pow(config_.rope_theta, float(2 * i) / float(kHeadDim));
  if (!I.Alloc(&I.inv_freq, inv.size(), err)) return false;
  CUDA_TRY(cudaMemcpy(I.inv_freq, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice));
  I.host_logits.resize(size_t(config_.vocab_size));
  load_metrics_.kv_activation_alloc_ms = ElapsedMs(t0, Clock::now());
  load_metrics_.engine_total_ms = ElapsedMs(t_start, Clock::now());
  return true;
} catch (const std::exception& ex) {
  if (err) *err = ex.what();
  return false;
}

void Lfm2MoeEngine::ResetState() {
  for (auto& L : impl_->layers)
    if (L.conv_state) cudaMemsetAsync(L.conv_state, 0, sizeof(float) * 2 * config_.hidden_size, impl_->stream);
}

// mode: 0 = hidden only, 1 = last-position logits into host_logits, 2 = accumulate final-norm rows into pool.
bool Lfm2MoeEngine::Forward(const int32_t* tokens, int32_t M, int32_t pos0, int mode, std::string* err) {
  auto& I = *impl_;
  const int H = config_.hidden_size, E = config_.num_experts, K = config_.num_experts_per_tok;
  const int heads = config_.num_attention_heads, kvh = config_.num_key_value_heads;
  const int qd = config_.q_dim(), kvd = config_.kv_dim();
  cudaStream_t st = I.stream;
  auto rows_grid = [](int n) { return dim3((n + 7) / 8); };
  auto linear = [&](const LinearWeights& lin, const float* x, int m, float* y) {
    if (I.bf16) {
      KBf16Gemv<<<rows_grid(lin.n), 256, 0, st>>>(reinterpret_cast<const uint16_t*>(lin.w), x, m, lin.k, y, lin.n);
      return;
    }
    KFp4Gemv<<<rows_grid(lin.n), 256, 0, st>>>(lin.w, lin.s, lin.s2, x, m, lin.k, y, lin.n);
  };
  auto expert = [&](ExpertTable table, const float* x, int divisor, int k, float* y, int n, int slots) {
    dim3 grid((n + 7) / 8, slots);
    if (I.bf16) KBf16GemvMoe<<<grid, 256, 0, st>>>(table, I.slot_e, x, divisor, k, y, n);
    else KFp4GemvMoe<<<grid, 256, 0, st>>>(table, I.slot_e, x, divisor, k, y, n);
  };
  auto blocks = [](int n) { return (n + 255) / 256; };

  CUDA_TRY(cudaMemcpyAsync(I.tokens, tokens, sizeof(int32_t) * M, cudaMemcpyHostToDevice, st));
  KEmbed<<<M, 256, 0, st>>>(I.tokens, I.embed, I.x, H);
  for (auto& L : I.layers) {
    KRmsNorm<<<M, 256, 0, st>>>(I.x, L.operator_norm, I.xn, H, config_.norm_eps);
    if (L.attention) {
      linear(L.q, I.xn, M, I.q);
      linear(L.k, I.xn, M, I.k);
      linear(L.v, I.xn, M, I.v);
      KHeadNormRope<<<M * heads, 32, 0, st>>>(I.q, L.q_ln, heads, pos0, I.inv_freq, config_.norm_eps);
      KHeadNormRope<<<M * kvh, 32, 0, st>>>(I.k, L.k_ln, kvh, pos0, I.inv_freq, config_.norm_eps);
      CUDA_TRY(cudaMemcpyAsync(L.kc + size_t(pos0) * kvd, I.k, sizeof(float) * M * kvd, cudaMemcpyDeviceToDevice, st));
      CUDA_TRY(cudaMemcpyAsync(L.vc + size_t(pos0) * kvd, I.v, sizeof(float) * M * kvd, cudaMemcpyDeviceToDevice, st));
      const size_t smem = sizeof(float) * size_t(pos0 + M);
      KAttention<<<dim3(M, heads), 128, smem, st>>>(I.q, L.kc, L.vc, I.att, pos0, heads, kvh,
                                                   1.0f / std::sqrt(float(kHeadDim)));
      linear(L.o, I.att, M, I.proj);
    } else {
      linear(L.in_proj, I.xn, M, I.big1);
      KShortConv<<<blocks(H), 256, 0, st>>>(I.big1, L.conv_w, L.conv_state, I.big2, M, H);
      linear(L.conv_out, I.big2, M, I.proj);
    }
    KAdd<<<blocks(M * H), 256, 0, st>>>(I.x, I.proj, M * H);
    KRmsNorm<<<M, 256, 0, st>>>(I.x, L.ffn_norm, I.xn, H, config_.norm_eps);
    if (L.dense) {
      linear(L.w1, I.xn, M, I.big1);
      linear(L.w3, I.xn, M, I.big2);
      const int n = M * L.w1.n;
      KSwiGlu<<<blocks(n), 256, 0, st>>>(I.big1, I.big2, I.big3, n);
      linear(L.w2, I.big3, M, I.proj);
      KAdd<<<blocks(M * H), 256, 0, st>>>(I.x, I.proj, M * H);
    } else {
      const int S = M * K, Im = config_.moe_intermediate_size;
      KBf16Gemv<<<rows_grid(E), 256, 0, st>>>(L.gate, I.xn, M, H, I.router, E);
      KRoute<<<(M + 63) / 64, 64, 0, st>>>(I.router, L.expert_bias, M, E, K, config_.norm_topk_prob,
                                          config_.routed_scaling_factor, I.slot_e, I.slot_w);
      expert(L.e_w1, I.xn, K, H, I.big1, Im, S);
      expert(L.e_w3, I.xn, K, H, I.big2, Im, S);
      KSwiGlu<<<blocks(S * Im), 256, 0, st>>>(I.big1, I.big2, I.big3, S * Im);
      expert(L.e_w2, I.big3, 1, Im, I.down, H, S);
      KMoeCombine<<<dim3(blocks(H), M), 256, 0, st>>>(I.x, I.down, I.slot_w, K, H);
    }
  }
  if (mode == 1) {
    KRmsNorm<<<1, 256, 0, st>>>(I.x + size_t(M - 1) * H, I.final_norm, I.xn, H, config_.norm_eps);
    KBf16Gemv<<<rows_grid(config_.vocab_size), 256, 0, st>>>(I.embed, I.xn, 1, H, I.logits, config_.vocab_size);
    CUDA_TRY(cudaMemcpyAsync(I.host_logits.data(), I.logits, sizeof(float) * config_.vocab_size,
                             cudaMemcpyDeviceToHost, st));
  } else if (mode == 2) {
    KRmsNorm<<<M, 256, 0, st>>>(I.x, I.final_norm, I.xn, H, config_.norm_eps);
    KAccumRows<<<blocks(H), 256, 0, st>>>(I.xn, I.pool, M, H);
  }
  CUDA_TRY(cudaGetLastError());
  CUDA_TRY(cudaStreamSynchronize(st));
  return true;
}

bool Lfm2MoeEngine::RunPrefill(const std::vector<int32_t>& ids, std::string* err) {
  ResetState();
  int32_t pos = 0;
  const int32_t n = int32_t(ids.size());
  while (pos < n) {
    const int32_t chunk = std::min(kPrefillChunkMax, n - pos);
    if (!Forward(ids.data() + pos, chunk, pos, pos + chunk == n ? 1 : 0, err)) return false;
    pos += chunk;
  }
  return true;
}

std::string Lfm2MoeEngine::FormatChat(const std::string& p) const {
  if (p.rfind("RAW:", 0) == 0) return p.substr(4);
  if (p.find("<|im_start|>") != std::string::npos) return p;
  // Matches chat_template.jinja with add_generation_prompt: the assistant turn always opens <think>.
  return "<|startoftext|><|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>";
}

bool Lfm2MoeEngine::PrefillLogits(const std::vector<int32_t>& ids, std::vector<float>* logits, std::string* err) {
  std::lock_guard<std::mutex> lock(infer_mu_);
  if (ids.empty() || int32_t(ids.size()) >= config_.max_seq_len) {
    if (err) *err = "Prompt length out of range";
    return false;
  }
  if (!RunPrefill(ids, err)) return false;
  *logits = impl_->host_logits;
  return true;
}

bool Lfm2MoeEngine::GreedyIds(
    const std::vector<int32_t>& prompt, int32_t max_new, std::vector<int32_t>* out, std::string* err) {
  std::lock_guard<std::mutex> lock(infer_mu_);
  out->clear();
  if (prompt.empty() || int32_t(prompt.size()) + max_new > config_.max_seq_len) {
    if (err) *err = "Prompt length out of range";
    return false;
  }
  if (!RunPrefill(prompt, err)) return false;
  int32_t pos = int32_t(prompt.size());
  const auto& L = impl_->host_logits;
  for (int32_t step = 0; step < max_new; ++step) {
    const int32_t tok = int32_t(std::max_element(L.begin(), L.end()) - L.begin());
    if (std::find(config_.stop_token_ids.begin(), config_.stop_token_ids.end(), tok) != config_.stop_token_ids.end())
      break;
    out->push_back(tok);
    if (step + 1 == max_new) break;
    if (!Forward(&tok, 1, pos++, 1, err)) return false;
  }
  return true;
}

bool Lfm2MoeEngine::GenerateChatReply(
    const std::string& prompt_or_chatml, int32_t max_new_tokens, float temperature, std::string* reply,
    std::string* err, InferenceMetrics* metrics_out) {
  std::lock_guard<std::mutex> lock(infer_mu_);
  auto t_total = Clock::now();
  InferenceMetrics m{};

  auto t0 = Clock::now();
  std::vector<int32_t> prompt = tokenizer_.Encode(FormatChat(prompt_or_chatml));
  if (prompt.empty()) {
    if (err) *err = "Tokenizer produced 0 tokens for prompt";
    return false;
  }
  if (max_new_tokens <= 0) max_new_tokens = 128;
  const int32_t max_prompt = std::max(1, config_.max_seq_len - max_new_tokens - 4);
  if (int32_t(prompt.size()) > max_prompt) prompt.erase(prompt.begin(), prompt.end() - max_prompt);
  m.prompt_tokens = int32_t(prompt.size());
  m.tokenize_ms = ElapsedMs(t0, Clock::now());

  auto t_prefill = Clock::now();
  if (!RunPrefill(prompt, err)) return false;
  auto t_prefill_end = Clock::now();
  m.prefill_gpu_ms = ElapsedMs(t_prefill, t_prefill_end);

  const bool greedy = temperature <= 1e-4f;
  std::mt19937 rng(42);
  std::vector<int32_t> generated;
  auto& logits = impl_->host_logits;
  const int32_t vocab = config_.vocab_size;
  auto sample = [&]() -> int32_t {
    if (greedy) return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
    for (int32_t prev : generated) {
      float& v = logits[size_t(prev)];
      v = v > 0.0f ? v / 1.1f : v * 1.1f;
    }
    const int k = std::min(40, vocab);
    std::vector<int32_t> idx(static_cast<size_t>(vocab));
    for (int32_t i = 0; i < vocab; ++i) idx[size_t(i)] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[size_t(a)] > logits[size_t(b)]; });
    const float mx = logits[size_t(idx[0])];
    std::vector<float> probs(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) probs[size_t(i)] = std::exp((logits[size_t(idx[size_t(i)])] - mx) / temperature);
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return idx[size_t(dist(rng))];
  };
  auto is_stop = [&](int32_t t) {
    return std::find(config_.stop_token_ids.begin(), config_.stop_token_ids.end(), t) != config_.stop_token_ids.end();
  };

  int32_t tok = sample();
  auto t_first = Clock::now();
  m.first_token_sample_ms = ElapsedMs(t_prefill_end, t_first);
  m.ttft_ms = ElapsedMs(t_total, t_first);

  int32_t pos = int32_t(prompt.size());
  int32_t steps = 0;
  auto t_dec = Clock::now();
  if (!is_stop(tok)) {
    generated.push_back(tok);
    for (int32_t s = 1; s < max_new_tokens && pos < config_.max_seq_len; ++s) {
      if (!Forward(&tok, 1, pos, 1, err)) return false;
      ++pos;
      ++steps;
      tok = sample();
      if (is_stop(tok)) break;
      generated.push_back(tok);
    }
  }
  auto t_dec_end = Clock::now();
  m.decode_steps = steps;
  m.decode_ms = ElapsedMs(t_dec, t_dec_end);
  m.generated_tokens = int32_t(generated.size());

  auto t_detok = Clock::now();
  // Same rule the chat template applies to earlier turns: keep only the text after </think>.
  // Decode drops special tokens, so cut on the token id rather than the decoded text.
  const int32_t think_end = tokenizer_.TokenId("</think>");
  auto answer_begin = generated.begin();
  if (think_end >= 0) {
    auto it = std::find(generated.rbegin(), generated.rend(), think_end);
    if (it != generated.rend()) answer_begin = it.base();
  }
  *reply = tokenizer_.Decode(std::vector<int32_t>(answer_begin, generated.end()));
  const size_t first = reply->find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    reply->clear();
  } else {
    const size_t last = reply->find_last_not_of(" \t\r\n");
    *reply = reply->substr(first, last - first + 1);
  }
  auto t_end = Clock::now();
  m.detokenize_ms = ElapsedMs(t_detok, t_end);
  m.total_ms = ElapsedMs(t_total, t_end);
  if (m.prefill_gpu_ms > 0) m.input_tokens_per_sec = m.prompt_tokens / (m.prefill_gpu_ms / 1000.0);
  if (m.ttft_ms > 0) m.ttft_tokens_per_sec = m.prompt_tokens / (m.ttft_ms / 1000.0);
  if (m.decode_steps > 0 && m.decode_ms > 0) m.output_tokens_per_sec = m.decode_steps / (m.decode_ms / 1000.0);
  if (metrics_out) *metrics_out = m;
  return true;
}

bool Lfm2MoeEngine::Embed(
    const std::string& text, std::vector<float>* embedding, std::string* err, InferenceMetrics* metrics_out) {
  std::lock_guard<std::mutex> lock(infer_mu_);
  auto t_total = Clock::now();
  InferenceMetrics m{};
  std::vector<int32_t> ids = tokenizer_.Encode(text);
  if (ids.empty()) {
    if (err) *err = "Tokenizer produced 0 tokens for embedding input";
    return false;
  }
  if (int32_t(ids.size()) > config_.max_seq_len) ids.resize(size_t(config_.max_seq_len));
  m.prompt_tokens = int32_t(ids.size());
  const int H = config_.hidden_size;
  CUDA_TRY(cudaMemsetAsync(impl_->pool, 0, sizeof(float) * H, impl_->stream));
  ResetState();
  auto t0 = Clock::now();
  for (int32_t pos = 0; pos < int32_t(ids.size());) {
    const int32_t chunk = std::min(kPrefillChunkMax, int32_t(ids.size()) - pos);
    if (!Forward(ids.data() + pos, chunk, pos, 2, err)) return false;
    pos += chunk;
  }
  m.prefill_gpu_ms = ElapsedMs(t0, Clock::now());
  embedding->assign(size_t(H), 0.0f);
  CUDA_TRY(cudaMemcpy(embedding->data(), impl_->pool, sizeof(float) * H, cudaMemcpyDeviceToHost));
  double norm = 0.0;
  for (float& v : *embedding) {
    v /= float(ids.size());
    norm += double(v) * v;
  }
  const float inv = norm > 0 ? float(1.0 / std::sqrt(norm)) : 0.0f;
  for (float& v : *embedding) v *= inv;
  m.total_ms = ElapsedMs(t_total, Clock::now());
  if (m.prefill_gpu_ms > 0) m.input_tokens_per_sec = m.prompt_tokens / (m.prefill_gpu_ms / 1000.0);
  if (metrics_out) *metrics_out = m;
  return true;
}

}  // namespace triton::backend::cuda
