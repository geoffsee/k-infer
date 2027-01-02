// Native parity and timing test for the Metal attention kernel.
//
// Compiles the engine's MSL source at runtime (no offline Metal toolchain and no
// Triton runtime needed), runs gqa_attention_tiled over several shapes, and
// compares sampled (head, row) outputs against a double-precision CPU reference.
// Exits non-zero on any mismatch.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../src/metal_llm_shaders.h"

namespace {

using Clock = std::chrono::steady_clock;

struct Shape {
  const char* name;
  int heads;
  int kv_heads;
  int head_dim;
};

struct Device {
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> lib = nil;
  id<MTLComputePipelineState> attn = nil;
  id<MTLComputePipelineState> flash = nil;


  bool Init(std::string* err) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      *err = "no Metal device";
      return false;
    }
    queue = [dev newCommandQueue];
    NSError* nserr = nil;
    lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:triton::backend::metal::kMetalShaderSource]
                            options:nil
                              error:&nserr];
    if (!lib) {
      *err = std::string("shader compile failed: ") + [[nserr localizedDescription] UTF8String];
      return false;
    }
    attn = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"gqa_attention_tiled"]
                                              error:&nserr];
    if (!attn) {
      *err = std::string("pipeline creation failed: ") + [[nserr localizedDescription] UTF8String];
      return false;
    }
    flash = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"attn_flash_q8k32"]
                                               error:&nserr];
    if (!flash) {
      *err = std::string("flash pipeline creation failed: ") +
             [[nserr localizedDescription] UTF8String];
      return false;
    }
    return true;
  }
};

struct Buffers {
  id<MTLBuffer> q = nil;
  id<MTLBuffer> k = nil;
  id<MTLBuffer> v = nil;
  id<MTLBuffer> out = nil;
};

Buffers MakeBuffers(id<MTLDevice> dev, const Shape& s, int seq) {
  const size_t q_elems = static_cast<size_t>(seq) * s.heads * s.head_dim;
  const size_t kv_elems = static_cast<size_t>(seq) * s.kv_heads * s.head_dim;
  Buffers b;
  b.q = [dev newBufferWithLength:q_elems * sizeof(float) options:MTLResourceStorageModeShared];
  b.k = [dev newBufferWithLength:kv_elems * sizeof(float) options:MTLResourceStorageModeShared];
  b.v = [dev newBufferWithLength:kv_elems * sizeof(float) options:MTLResourceStorageModeShared];
  b.out = [dev newBufferWithLength:q_elems * sizeof(float) options:MTLResourceStorageModeShared];
  return b;
}

void Fill(Buffers& b, const Shape& s, int seq, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const size_t q_elems = static_cast<size_t>(seq) * s.heads * s.head_dim;
  const size_t kv_elems = static_cast<size_t>(seq) * s.kv_heads * s.head_dim;
  auto* q = static_cast<float*>([b.q contents]);
  auto* k = static_cast<float*>([b.k contents]);
  auto* v = static_cast<float*>([b.v contents]);
  for (size_t i = 0; i < q_elems; ++i) q[i] = dist(rng);
  for (size_t i = 0; i < kv_elems; ++i) k[i] = dist(rng);
  for (size_t i = 0; i < kv_elems; ++i) v[i] = dist(rng);
  std::memset([b.out contents], 0, q_elems * sizeof(float));
}

void Run(const Device& d, id<MTLComputePipelineState> pso, const Shape& s, int seq,
         Buffers& b) {
  const uint64_t layer_offset = 0;
  int start = 0;
  int rows = seq;
  id<MTLCommandBuffer> cmd = [d.queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:pso];
  [enc setBuffer:b.q offset:0 atIndex:0];
  [enc setBuffer:b.k offset:0 atIndex:1];
  [enc setBuffer:b.v offset:0 atIndex:2];
  [enc setBuffer:b.out offset:0 atIndex:3];
  [enc setBytes:&s.heads length:sizeof(int) atIndex:4];
  [enc setBytes:&s.kv_heads length:sizeof(int) atIndex:5];
  [enc setBytes:&s.head_dim length:sizeof(int) atIndex:6];
  [enc setBytes:&start length:sizeof(int) atIndex:7];
  [enc setBytes:&layer_offset length:sizeof(uint64_t) atIndex:8];
  [enc setBytes:&rows length:sizeof(int) atIndex:9];
  NSUInteger tiles_y = static_cast<NSUInteger>(seq);
  if (pso == d.flash) tiles_y = static_cast<NSUInteger>((seq + 7) / 8);
  [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(s.heads), tiles_y, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  [cmd waitUntilCompleted];
}

// Reference attention for one (query head, query row) in double precision.
// Mirrors the engine layout: q[row][head][dim], k/v[pos][kv_head][dim].
std::vector<double> Reference(const Buffers& b, const Shape& s, int head, int row) {
  const int kv_dim = s.kv_heads * s.head_dim;
  const int group = s.heads / s.kv_heads;
  const int kv_head = head / group;
  const float* q = static_cast<const float*>([b.q contents]);
  const float* k = static_cast<const float*>([b.k contents]);
  const float* v = static_cast<const float*>([b.v contents]);

  std::vector<double> scores(static_cast<size_t>(row) + 1);
  double max_score = -INFINITY;
  for (int t = 0; t <= row; ++t) {
    double dot = 0.0;
    for (int d = 0; d < s.head_dim; ++d) {
      dot += static_cast<double>(q[(static_cast<size_t>(row) * s.heads + head) * s.head_dim + d]) *
             static_cast<double>(k[static_cast<size_t>(t) * kv_dim + kv_head * s.head_dim + d]);
    }
    scores[static_cast<size_t>(t)] = dot / std::sqrt(static_cast<double>(s.head_dim));
    max_score = std::max(max_score, scores[static_cast<size_t>(t)]);
  }
  double sum = 0.0;
  for (int t = 0; t <= row; ++t) {
    scores[static_cast<size_t>(t)] = std::exp(scores[static_cast<size_t>(t)] - max_score);
    sum += scores[static_cast<size_t>(t)];
  }
  std::vector<double> out(static_cast<size_t>(s.head_dim), 0.0);
  for (int t = 0; t <= row; ++t) {
    const double w = scores[static_cast<size_t>(t)] / sum;
    for (int d = 0; d < s.head_dim; ++d) {
      out[static_cast<size_t>(d)] +=
          w * static_cast<double>(v[static_cast<size_t>(t) * kv_dim + kv_head * s.head_dim + d]);
    }
  }
  return out;
}

double MaxRelDiff(const std::vector<double>& ref, const float* got, int head_dim) {
  double worst = 0.0;
  double scale = 1e-6;
  for (int d = 0; d < head_dim; ++d) scale = std::max(scale, std::fabs(ref[static_cast<size_t>(d)]));
  for (int d = 0; d < head_dim; ++d) {
    worst = std::max(worst, std::fabs(ref[static_cast<size_t>(d)] - static_cast<double>(got[d])));
  }
  return worst / scale;
}

double TimeRun(const Device& d, id<MTLComputePipelineState> pso, const Shape& s, int seq,
               Buffers& b, int iters) {
  Run(d, pso, s, seq, b);  // warm up
  const auto t0 = Clock::now();
  for (int i = 0; i < iters; ++i) Run(d, pso, s, seq, b);
  const auto t1 = Clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

}  // namespace

int main() {
  @autoreleasepool {
    Device dev;
    std::string err;
    if (!dev.Init(&err)) {
      std::printf("FAIL init: %s\n", err.c_str());
      return 1;
    }
    std::printf("device: %s\n", [[dev.dev name] UTF8String]);

    const Shape shapes[] = {
        {"qwen3-4b 32h/8kv hd128", 32, 8, 128},
        {"budget 9h/3kv hd64", 9, 3, 64},
        {"gemma-style 16h/4kv hd256", 16, 4, 256},
    };
    const int seqs[] = {1, 2, 8, 17, 64, 512, 2048, 4096, 8192};
    const double tolerance = 5e-4;
    int failures = 0;
    int checks = 0;

    for (const Shape& s : shapes) {
      for (int seq : seqs) {
        if (s.head_dim > 128 && seq > 2048) continue;
        std::mt19937 rng(0xC0FFEEu + static_cast<unsigned>(seq) + static_cast<unsigned>(s.heads));
        const int rows[] = {0, 1, seq / 3, seq / 2, seq - 1};
        const int heads[] = {0, s.heads / 2, s.heads - 1};

        double worst_stream = 0.0;
        {
          Buffers b = MakeBuffers(dev.dev, s, seq);
          Fill(b, s, seq, rng);
          Run(dev, dev.attn, s, seq, b);
          const float* out = static_cast<const float*>([b.out contents]);
          for (int head : heads) {
            for (int row : rows) {
              if (row < 0 || row >= seq) continue;
              std::vector<double> ref = Reference(b, s, head, row);
              const float* got = out + (static_cast<size_t>(row) * s.heads + head) * s.head_dim;
              worst_stream = std::max(worst_stream, MaxRelDiff(ref, got, s.head_dim));
              ++checks;
            }
          }
        }

        double worst_flash = -1.0;
        if (s.head_dim <= 128) {
          Buffers b = MakeBuffers(dev.dev, s, seq);
          Fill(b, s, seq, rng);
          Run(dev, dev.flash, s, seq, b);
          worst_flash = 0.0;
          const float* out = static_cast<const float*>([b.out contents]);
          for (int head : heads) {
            for (int row : rows) {
              if (row < 0 || row >= seq) continue;
              std::vector<double> ref = Reference(b, s, head, row);
              const float* got = out + (static_cast<size_t>(row) * s.heads + head) * s.head_dim;
              worst_flash = std::max(worst_flash, MaxRelDiff(ref, got, s.head_dim));
              ++checks;
            }
          }
        }

        const bool ok = worst_stream <= tolerance && (worst_flash < 0.0 || worst_flash <= tolerance);
        if (!ok) ++failures;
        std::printf("%s %-28s seq=%-5d stream=%.2e", ok ? "ok  " : "FAIL", s.name, seq,
                    worst_stream);
        if (worst_flash >= 0.0) std::printf(" tensor=%.2e", worst_flash);
        std::printf("\n");
      }
    }

    const Shape bench{"qwen3-4b 32h/8kv hd128", 32, 8, 128};
    const int bench_seqs[] = {512, 2048, 4096, 8192};
    std::printf("\ntiming (one attention pass, all rows, 32 heads):\n");
    for (int seq : bench_seqs) {
      std::mt19937 rng(7);
      Buffers b = MakeBuffers(dev.dev, bench, seq);
      Fill(b, bench, seq, rng);
      const int iters = seq <= 2048 ? 20 : 8;
      const double stream_ms = TimeRun(dev, dev.attn, bench, seq, b, iters);
      const double flash_ms = TimeRun(dev, dev.flash, bench, seq, b, iters);
      const double flops = static_cast<double>(seq) * seq / 2.0 * bench.heads * bench.head_dim * 4.0;
      std::printf("  seq=%-5d stream=%7.3f ms  tensor=%7.3f ms (%6.1f GFLOP/s)  speedup=%.2fx\n", seq,
                  stream_ms, flash_ms, flops / (flash_ms * 1e6), stream_ms / flash_ms);
    }

    std::printf("\n%d/%d checks within %.0e\n", checks - failures, checks, tolerance);
    return failures == 0 ? 0 : 1;
  }
}
