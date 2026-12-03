#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace triton::backend::metal {

struct DiffusionConfig {
  std::string model_type = "flux2-klein";
  int32_t default_width = 512;
  int32_t default_height = 512;
  int32_t default_steps = 4;
  int32_t latent_channels = 16;
  int32_t hidden_size = 1024;
  bool has_transformer_weights = false;
};

struct DiffusionMetrics {
  int32_t width = 0;
  int32_t height = 0;
  int32_t steps = 0;
  double total_ms = 0.0;
  double encode_ms = 0.0;
  double denoise_ms = 0.0;
  double decode_ms = 0.0;
  double png_ms = 0.0;
};

/**
 * On-device image generation engine (FLUX.2-klein-shaped).
 *
 * When DiT safetensors are present under the model version dir, runs a Metal
 * Euler / flow-matching loop. Otherwise falls back to a prompt-conditioned
 * Metal procedural shader so the IMAGE I/O contract stays live for smoke tests.
 */
class MetalDiffusionEngine {
 public:
  MetalDiffusionEngine();
  ~MetalDiffusionEngine();

  bool Initialize(const std::string& model_version_dir, std::string* err);

  bool GenerateImage(
      const std::string& prompt, int32_t width, int32_t height, int32_t steps,
      int64_t seed, std::string* png_bytes, std::string* err,
      DiffusionMetrics* metrics = nullptr);

  std::string device_name() const;
  const DiffusionConfig& config() const { return config_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  DiffusionConfig config_;
  std::mutex infer_mu_;
};

}  // namespace triton::backend::metal
