#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace kinfer::sdcpp {

// Model-side configuration, populated from the Triton model's parameters and
// from files found in the version directory.
struct SdConfig {
  std::string diffusion_model;
  std::string vae;
  std::string llm;
  int32_t threads = 0;  // 0 leaves the library default (physical cores)
  int32_t default_width = 1024;
  int32_t default_height = 1024;
  int32_t default_steps = 4;
  double default_cfg_scale = 1.0;
};

struct LoadMetrics {
  double ctx_create_ms = 0.0;
};

struct ImageMetrics {
  int32_t width = 0;
  int32_t height = 0;
  int32_t steps = 0;
  int64_t seed = 0;
  double total_ms = 0.0;
  size_t png_bytes = 0;
};

struct ImageRequest {
  std::string prompt;
  std::string negative_prompt;
  int32_t width = 0;
  int32_t height = 0;
  int32_t steps = 0;
  int64_t seed = 0;
  double cfg_scale = 0.0;
};

// Wraps a stable-diffusion.cpp context. One context holds the diffusion model,
// the text encoder and the VAE; generating from several threads at once is not
// supported by the library, so calls are serialised here and the Triton
// instance group should stay at one instance per loaded model.
class SdcppEngine {
 public:
  SdcppEngine();
  ~SdcppEngine();
  SdcppEngine(const SdcppEngine&) = delete;
  SdcppEngine& operator=(const SdcppEngine&) = delete;

  // Resolves the component paths from config plus version_dir, then creates the
  // context. Empty config paths fall back to the first matching file in
  // version_dir so a model repository can ship the weights directly.
  bool Initialize(const SdConfig& config, const std::string& version_dir, std::string* err);

  // Generates one image and returns it as PNG bytes. Zero width/height/steps or
  // cfg_scale keep the configured defaults; seed -1 is passed through as a
  // request for a random seed.
  bool GenerateImage(
      const ImageRequest& request, std::string* png, ImageMetrics* metrics, std::string* err);

  const SdConfig& config() const { return config_; }
  const LoadMetrics& load_metrics() const { return load_metrics_; }
  const std::string& device_name() const { return device_; }
  const std::string& model_version() const { return model_version_; }

 private:
  struct Impl;

  SdConfig config_;
  LoadMetrics load_metrics_;
  std::string device_;
  std::string model_version_;
  std::mutex mutex_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace kinfer::sdcpp
