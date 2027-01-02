#include "sdcpp_engine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <vector>

#include "png_writer.h"
#include "stable-diffusion.h"

namespace kinfer::sdcpp {
namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

const char* LastError() {
  const char* message = sd_get_last_error();
  return (message != nullptr && message[0] != '\0') ? message : "no diagnostic reported";
}

std::string Describe(const char* step, sd_status_t status) {
  return std::string(step) + " failed: " + LastError() + " (status " +
         std::to_string(static_cast<int>(status)) + ")";
}

// Rejects a failed setter instead of silently keeping the previous value, so a
// typo in a parameter name surfaces at load time rather than as a wrong image.
bool SetString(sd_opt_t* opt, const char* key, const std::string& value, std::string* err) {
  if (value.empty()) return true;
  const sd_status_t status = sd_opt_set_string(opt, key, value.c_str());
  if (status == SD_STATUS_OK) return true;
  *err = Describe(key, status);
  return false;
}

bool SetInt(sd_opt_t* opt, const char* key, int64_t value, std::string* err) {
  const sd_status_t status = sd_opt_set_int(opt, key, value);
  if (status == SD_STATUS_OK) return true;
  *err = Describe(key, status);
  return false;
}

bool SetFloat(sd_opt_t* opt, const char* key, double value, std::string* err) {
  const sd_status_t status = sd_opt_set_float(opt, key, value);
  if (status == SD_STATUS_OK) return true;
  *err = Describe(key, status);
  return false;
}

// Picks the first file in dir whose extension and name hint match, so a model
// repository can hold diffusion_model.gguf / vae.safetensors / llm.gguf without
// repeating the paths in config.pbtxt.
std::string FindComponent(const std::string& dir, const std::vector<std::string>& hints) {
  std::error_code ec;
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) return std::string();
  std::vector<std::filesystem::path> candidates;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    if (!entry.is_regular_file()) continue;
    const std::string name = entry.path().filename().string();
    if (entry.path().extension() != ".gguf" && entry.path().extension() != ".safetensors" &&
        entry.path().extension() != ".ckpt") {
      continue;
    }
    for (const std::string& hint : hints) {
      if (name.find(hint) != std::string::npos) {
        candidates.push_back(entry.path());
        break;
      }
    }
  }
  if (candidates.empty()) return std::string();
  std::sort(candidates.begin(), candidates.end());
  return candidates.front().string();
}

// Resolves a configured component path. Relative names are relative to the
// model version directory, not to the server's working directory, so a
// repository can ship its weights beside the config.
std::string ResolveComponent(const std::string& path, const std::string& version_dir) {
  if (path.empty()) return path;
  std::error_code ec;
  if (path.front() == '/') return path;
  if (std::filesystem::exists(path, ec)) return path;
  return (std::filesystem::path(version_dir) / path).string();
}

}  // namespace

struct SdcppEngine::Impl {
  sd_ctx_t* ctx = nullptr;

  ~Impl() {
    if (ctx != nullptr) sd_ctx_free(ctx);
  }
};

SdcppEngine::SdcppEngine() : impl_(std::make_unique<Impl>()) {}

SdcppEngine::~SdcppEngine() = default;

bool SdcppEngine::Initialize(
    const SdConfig& config, const std::string& version_dir, std::string* err) {
  config_ = config;

  // The three components are mandatory for every supported image model; a main
  // checkpoint (model_path) is the single-file alternative we do not need here.
  if (config_.diffusion_model.empty()) {
    config_.diffusion_model = FindComponent(version_dir, {"diffusion", "transformer", "flux"});
  }
  if (config_.vae.empty()) config_.vae = FindComponent(version_dir, {"vae"});
  if (config_.llm.empty()) config_.llm = FindComponent(version_dir, {"llm", "text_encoder", "qwen"});

  config_.diffusion_model = ResolveComponent(config_.diffusion_model, version_dir);
  config_.vae = ResolveComponent(config_.vae, version_dir);
  config_.llm = ResolveComponent(config_.llm, version_dir);

  if (config_.diffusion_model.empty()) {
    *err = "no diffusion model configured and none found in " + version_dir;
    return false;
  }
  if (config_.vae.empty()) {
    *err = "no VAE configured and none found in " + version_dir;
    return false;
  }

  const auto t0 = Clock::now();
  sd_ctx_opt_t* opt = sd_ctx_opt_create();
  if (opt == nullptr) {
    *err = "sd_ctx_opt_create failed";
    return false;
  }

  bool ok = SetString(opt, "diffusion_model_path", config_.diffusion_model, err) &&
            SetString(opt, "vae_path", config_.vae, err) &&
            SetString(opt, "llm_path", config_.llm, err);
  if (ok && config_.threads > 0) ok = SetInt(opt, "n_threads", config_.threads, err);
  if (ok) {
    const sd_status_t status = sd_ctx_create(opt, &impl_->ctx);
    if (status != SD_STATUS_OK) {
      *err = Describe("sd_ctx_create", status);
      ok = false;
    }
  }
  sd_opt_free(opt);
  if (!ok) return false;

  load_metrics_.ctx_create_ms = ElapsedMs(t0, Clock::now());

  // Device and model-version labels come from the library so metrics and logs
  // report what actually ran instead of what was configured.
  size_t device_bytes = sd_list_devices(nullptr, 0);
  if (device_bytes > 0) {
    std::vector<char> buffer(device_bytes + 1, '\0');
    sd_list_devices(buffer.data(), buffer.size());
    std::string devices(buffer.data());
    const size_t tab = devices.find('\t');
    const size_t newline = devices.find('\n');
    device_ = devices.substr(0, std::min(tab == std::string::npos ? devices.size() : tab,
                                         newline == std::string::npos ? devices.size() : newline));
  }
  const char* version_name = sd_get_model_version_name(impl_->ctx);
  model_version_ = (version_name != nullptr) ? version_name : "unknown";
  return true;
}

bool SdcppEngine::GenerateImage(
    const ImageRequest& request, std::string* png, ImageMetrics* metrics, std::string* err) {
  if (impl_->ctx == nullptr) {
    *err = "engine is not initialized";
    return false;
  }
  if (png == nullptr || request.prompt.empty()) {
    *err = "a prompt is required";
    return false;
  }

  const int32_t width = request.width > 0 ? request.width : config_.default_width;
  const int32_t height = request.height > 0 ? request.height : config_.default_height;
  const int32_t steps = request.steps > 0 ? request.steps : config_.default_steps;
  const double cfg_scale = request.cfg_scale > 0.0 ? request.cfg_scale : config_.default_cfg_scale;

  std::lock_guard<std::mutex> lock(mutex_);
  const auto t0 = Clock::now();

  sd_img_gen_opt_t* opt = sd_img_gen_opt_create();
  if (opt == nullptr) {
    *err = "sd_img_gen_opt_create failed";
    return false;
  }
  bool ok = SetString(opt, "prompt", request.prompt, err) &&
            SetString(opt, "negative_prompt", request.negative_prompt, err) &&
            SetInt(opt, "width", width, err) && SetInt(opt, "height", height, err) &&
            SetInt(opt, "seed", request.seed, err) && SetInt(opt, "sample.steps", steps, err) &&
            SetFloat(opt, "sample.guidance.txt_cfg", cfg_scale, err);

  sd_result_t* result = nullptr;
  if (ok) {
    const sd_status_t status = sd_generate_image(impl_->ctx, opt, &result);
    if (status != SD_STATUS_OK) {
      *err = Describe("sd_generate_image", status);
      ok = false;
    }
  }
  sd_opt_free(opt);
  if (!ok) {
    if (result != nullptr) sd_result_free(result);
    return false;
  }

  // Results are U8 [C,W,H] with the *first* axis contiguous (the header's
  // convention), so a pixel's channels are adjacent and the memory order is
  // H*(W*C): plain interleaved rows. Reading it as planar transposes the
  // channels into a rainbow stripe pattern.
  const sd_tensor_t* tensor = sd_result_get_image(result, 0);
  if (tensor == nullptr || sd_tensor_rank(tensor) != 3) {
    *err = "the library returned no image tensor";
    sd_result_free(result);
    return false;
  }
  if (sd_tensor_type(tensor) != SD_TENSOR_U8) {
    *err = "the library returned a non-U8 image tensor";
    sd_result_free(result);
    return false;
  }
  const int64_t channels = sd_tensor_dim(tensor, 0);
  const int64_t out_width = sd_tensor_dim(tensor, 1);
  const int64_t out_height = sd_tensor_dim(tensor, 2);
  if (channels != 3 && channels != 4) {
    *err = "unexpected channel count " + std::to_string(channels);
    sd_result_free(result);
    return false;
  }
  const auto* data = static_cast<const uint8_t*>(sd_tensor_data(tensor));
  const size_t plane = static_cast<size_t>(out_width * out_height);
  std::vector<uint8_t> rgb(plane * 3);
  for (int64_t y = 0; y < out_height; ++y) {
    for (int64_t x = 0; x < out_width; ++x) {
      const size_t src = (static_cast<size_t>(y) * out_width + x) * static_cast<size_t>(channels);
      uint8_t* pixel = rgb.data() + (static_cast<size_t>(y) * out_width + x) * 3;
      pixel[0] = data[src + 0];
      pixel[1] = data[src + 1];
      pixel[2] = data[src + 2];
    }
  }
  sd_result_free(result);

  if (!EncodePngRgb(rgb.data(), static_cast<int32_t>(out_width), static_cast<int32_t>(out_height),
                    png)) {
    *err = "PNG encoding failed";
    return false;
  }

  if (metrics != nullptr) {
    metrics->width = static_cast<int32_t>(out_width);
    metrics->height = static_cast<int32_t>(out_height);
    metrics->steps = steps;
    metrics->seed = request.seed;
    metrics->total_ms = ElapsedMs(t0, Clock::now());
    metrics->png_bytes = png->size();
  }
  return true;
}

}  // namespace kinfer::sdcpp
