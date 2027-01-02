// Native parity and timing test for the CUDA attention kernels.
//
// Builds nothing but the kernels in src/attention_kernels.cuh, runs KAttention
// (shared-memory score buffer) and KAttentionStream (online softmax) over the
// same inputs, and compares sampled (head, row) outputs against a
// double-precision host reference. Exits non-zero on any mismatch.
//
//   nvcc -O3 -arch=native -o attention_test test/attention_test.cu && ./attention_test

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/attention_kernels.cuh"

namespace {

using Clock = std::chrono::steady_clock;

struct Shape {
  const char* name;
  int heads;
  int kv_heads;
};

struct Buffers {
  float* q = nullptr;
  float* k = nullptr;
  float* v = nullptr;
  float* out = nullptr;
};

bool CudaOk(const char* step) {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::printf("CUDA error at %s: %s\n", step, cudaGetErrorString(e));
    return false;
  }
  return true;
}

bool Alloc(Buffers* b, const Shape& s, int seq) {
  const size_t q_elems = size_t(seq) * s.heads * kHeadDim;
  const size_t kv_elems = size_t(seq) * s.kv_heads * kHeadDim;
  if (cudaMalloc(&b->q, q_elems * sizeof(float)) != cudaSuccess) return false;
  if (cudaMalloc(&b->k, kv_elems * sizeof(float)) != cudaSuccess) return false;
  if (cudaMalloc(&b->v, kv_elems * sizeof(float)) != cudaSuccess) return false;
  if (cudaMalloc(&b->out, q_elems * sizeof(float)) != cudaSuccess) return false;
  return true;
}

void Free(Buffers* b) {
  if (b->q) cudaFree(b->q);
  if (b->k) cudaFree(b->k);
  if (b->v) cudaFree(b->v);
  if (b->out) cudaFree(b->out);
  *b = Buffers{};
}

// Host copies of the inputs, so the reference and the comparison read the same
// values the kernels consume.
struct HostData {
  std::vector<float> q;
  std::vector<float> k;
  std::vector<float> v;
};

void Fill(const Shape& s, int seq, std::mt19937* rng, HostData* h) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  h->q.resize(size_t(seq) * s.heads * kHeadDim);
  h->k.resize(size_t(seq) * s.kv_heads * kHeadDim);
  h->v.resize(size_t(seq) * s.kv_heads * kHeadDim);
  for (auto& x : h->q) x = dist(*rng);
  for (auto& x : h->k) x = dist(*rng);
  for (auto& x : h->v) x = dist(*rng);
}

void Upload(const Buffers& b, const HostData& h) {
  cudaMemcpy(b.q, h.q.data(), h.q.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(b.k, h.k.data(), h.k.size() * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(b.v, h.v.data(), h.v.size() * sizeof(float), cudaMemcpyHostToDevice);
}

// Legacy kernel needs one float of dynamic shared memory per key.
bool RunLegacy(const Buffers& b, const Shape& s, int seq) {
  const size_t smem = sizeof(float) * size_t(seq);
  int device = 0;
  cudaGetDevice(&device);
  int max_smem = 0;
  cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, device);
  if (smem > size_t(max_smem)) return false;
  KAttention<<<dim3(seq, s.heads), 128, smem>>>(b.q, b.k, b.v, b.out, 0, s.heads, s.kv_heads,
                                                1.0f / std::sqrt(float(kHeadDim)));
  return CudaOk("KAttention");
}

void RunStream(const Buffers& b, const Shape& s, int seq) {
  KAttentionStream<<<dim3(seq, s.heads), 128, 0>>>(b.q, b.k, b.v, b.out, 0, s.heads, s.kv_heads,
                                                   1.0f / std::sqrt(float(kHeadDim)));
  CudaOk("KAttentionStream");
}

// Reference attention for one (query head, query row) in double precision.
// Layout matches the engine: q[row][head][dim], k/v[pos][kv_head][dim].
std::vector<double> Reference(const HostData& h, const Shape& s, int head, int row) {
  const int kv_dim = s.kv_heads * kHeadDim;
  const int kv_head = head / (s.heads / s.kv_heads);
  std::vector<double> scores(size_t(row) + 1);
  double max_score = -INFINITY;
  for (int t = 0; t <= row; ++t) {
    double dot = 0.0;
    for (int d = 0; d < kHeadDim; ++d) {
      dot += double(h.q[(size_t(row) * s.heads + head) * kHeadDim + d]) *
             double(h.k[size_t(t) * kv_dim + kv_head * kHeadDim + d]);
    }
    scores[size_t(t)] = dot / std::sqrt(double(kHeadDim));
    max_score = std::max(max_score, scores[size_t(t)]);
  }
  double sum = 0.0;
  for (int t = 0; t <= row; ++t) {
    scores[size_t(t)] = std::exp(scores[size_t(t)] - max_score);
    sum += scores[size_t(t)];
  }
  std::vector<double> out(kHeadDim, 0.0);
  for (int t = 0; t <= row; ++t) {
    const double w = scores[size_t(t)] / sum;
    for (int d = 0; d < kHeadDim; ++d) {
      out[size_t(d)] += w * double(h.v[size_t(t) * kv_dim + kv_head * kHeadDim + d]);
    }
  }
  return out;
}

double MaxRelDiff(const std::vector<double>& ref, const float* got) {
  double worst = 0.0;
  double scale = 1e-6;
  for (int d = 0; d < kHeadDim; ++d) scale = std::max(scale, std::fabs(ref[size_t(d)]));
  for (int d = 0; d < kHeadDim; ++d) {
    worst = std::max(worst, std::fabs(ref[size_t(d)] - double(got[d])));
  }
  return worst / scale;
}

}  // namespace

int main() {
  cudaDeviceProp props{};
  cudaGetDeviceProperties(&props, 0);
  std::printf("device: %s\n", props.name);

  const Shape shapes[] = {{"lfm2 32h/8kv", 32, 8}, {"lfm2 wide 32h/2kv", 32, 2}};
  const int seqs[] = {1, 2, 17, 64, 512, 2048, 8192, 16384, 32768};
  const double tolerance = 5e-4;
  int failures = 0;
  int checks = 0;

  for (const Shape& s : shapes) {
    for (int seq : seqs) {
      std::mt19937 rng(0xC0FFEEu + unsigned(seq) + unsigned(s.heads));
      HostData h;
      Fill(s, seq, &rng, &h);
      Buffers b;
      if (!Alloc(&b, s, seq)) {
        std::printf("FAIL %-20s seq=%-6d allocation\n", s.name, seq);
        ++failures;
        continue;
      }
      Upload(b, h);

      const int rows[] = {0, 1, seq / 3, seq / 2, seq - 1};
      const int heads[] = {0, s.heads / 2, s.heads - 1};

      double worst_stream = 0.0;
      RunStream(b, s, seq);
      cudaDeviceSynchronize();
      std::vector<float> got(size_t(seq) * s.heads * kHeadDim);
      cudaMemcpy(got.data(), b.out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      for (int head : heads) {
        for (int row : rows) {
          if (row < 0 || row >= seq) continue;
          const auto ref = Reference(h, s, head, row);
          const float* g = got.data() + (size_t(row) * s.heads + head) * kHeadDim;
          worst_stream = std::max(worst_stream, MaxRelDiff(ref, g));
          ++checks;
        }
      }

      double worst_legacy = -1.0;
      if (RunLegacy(b, s, seq)) {
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), b.out, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        worst_legacy = 0.0;
        for (int head : heads) {
          for (int row : rows) {
            if (row < 0 || row >= seq) continue;
            const auto ref = Reference(h, s, head, row);
            const float* g = got.data() + (size_t(row) * s.heads + head) * kHeadDim;
            worst_legacy = std::max(worst_legacy, MaxRelDiff(ref, g));
            ++checks;
          }
        }
      }

      const bool ok = worst_stream <= tolerance && (worst_legacy < 0.0 || worst_legacy <= tolerance);
      if (!ok) ++failures;
      std::printf("%s %-20s seq=%-6d stream=%.2e", ok ? "ok  " : "FAIL", s.name, seq, worst_stream);
      if (worst_legacy >= 0.0) std::printf(" legacy=%.2e", worst_legacy);
      std::printf("\n");
      Free(&b);
    }
  }

  // Timing: one attention pass over all rows at decode-shaped block sizes.
  const Shape bench{"lfm2 32h/8kv", 32, 8};
  const int bench_seqs[] = {512, 2048, 8192, 32768};
  std::printf("\ntiming (one attention pass, all rows, 32 heads):\n");
  for (int seq : bench_seqs) {
    std::mt19937 rng(7);
    HostData h;
    Fill(bench, seq, &rng, &h);
    Buffers b;
    if (!Alloc(&b, bench, seq)) continue;
    Upload(b, h);
    const int iters = seq <= 2048 ? 20 : 5;
    auto time_it = [&](bool legacy) {
      RunStream(b, bench, seq);
      cudaDeviceSynchronize();
      const auto t0 = Clock::now();
      for (int i = 0; i < iters; ++i) {
        if (legacy) {
          RunLegacy(b, bench, seq);
        } else {
          RunStream(b, bench, seq);
        }
      }
      cudaDeviceSynchronize();
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;
    };
    const double stream_ms = time_it(false);
    const bool legacy_ok = RunLegacy(b, bench, seq);
    std::printf("  seq=%-6d stream=%8.3f ms", seq, stream_ms);
    if (legacy_ok) {
      const double legacy_ms = time_it(true);
      std::printf("  legacy=%8.3f ms  speedup=%.2fx", legacy_ms, legacy_ms / stream_ms);
    } else {
      std::printf("  legacy=  n/a (shared-memory cap)");
    }
    std::printf("\n");
    Free(&b);
  }

  std::printf("\n%d/%d checks within %.0e\n", checks - failures, checks, tolerance);
  return failures == 0 ? 0 : 1;
}
