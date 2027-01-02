#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "sdcpp_engine.h"
#include "triton/core/tritonbackend.h"
#include "triton/core/tritonserver.h"
#include "triton_io.h"

namespace {

using Clock = std::chrono::steady_clock;

using namespace kinfer::triton_io;

using kinfer::sdcpp::ImageMetrics;
using kinfer::sdcpp::ImageRequest;
using kinfer::sdcpp::SdConfig;
using kinfer::sdcpp::SdcppEngine;

struct ModelState {
  std::string name;
  uint64_t version = 1;
  std::string version_dir;
  SdConfig config;
  std::shared_ptr<SdcppEngine> engine;
};

struct InstanceState {
  std::string name;
  SdConfig config;
  std::shared_ptr<SdcppEngine> engine;
};

std::string BuildMetricsJson(const SdcppEngine& engine, const ImageMetrics& metrics) {
  const auto& cfg = engine.config();
  const auto& load = engine.load_metrics();
  nlohmann::json j = {
      {"device", engine.device_name()},
      {"model_version", engine.model_version()},
      {"model_config",
       {{"diffusion_model", cfg.diffusion_model},
        {"vae", cfg.vae},
        {"llm", cfg.llm},
        {"default_width", cfg.default_width},
        {"default_height", cfg.default_height},
        {"default_steps", cfg.default_steps},
        {"default_cfg_scale", cfg.default_cfg_scale}}},
      {"load", {{"ctx_create_ms", load.ctx_create_ms}}},
      {"inference",
       {{"width", metrics.width},
        {"height", metrics.height},
        {"steps", metrics.steps},
        {"seed", metrics.seed},
        {"png_bytes", metrics.png_bytes},
        {"total_ms", metrics.total_ms},
        {"ms_per_step", metrics.steps > 0 ? metrics.total_ms / metrics.steps : 0.0}}}};
  return j.dump();
}

// Triton may deliver one input as several host buffers; this mirrors the shared
// scalar reader but keeps the full 64-bit range for SEED.
bool ReadOptionalInt64(
    TRITONBACKEND_Request* request, const char* name, int64_t* value, TRITONSERVER_Error** err) {
  uint32_t input_count = 0;
  TRITONSERVER_Error* count_err = TRITONBACKEND_RequestInputCount(request, &input_count);
  if (count_err != nullptr) {
    TRITONSERVER_ErrorDelete(count_err);
    return false;
  }
  TRITONBACKEND_Input* input = nullptr;
  if (TRITONBACKEND_RequestInput(request, name, &input) != nullptr) return false;

  TRITONSERVER_DataType dtype;
  const int64_t* shape = nullptr;
  uint32_t dims = 0;
  uint64_t size = 0;
  uint32_t buffer_count = 0;
  TRITONSERVER_Error* props_err =
      TRITONBACKEND_InputProperties(input, nullptr, &dtype, &shape, &dims, &size, &buffer_count);
  if (props_err != nullptr) {
    *err = props_err;
    return false;
  }
  if (dtype != TRITONSERVER_TYPE_INT64 || dims != 1 || shape == nullptr || shape[0] != 1 ||
      size != sizeof(int64_t)) {
    *err = TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INVALID_ARG, (std::string(name) + ": expected one INT64 element").c_str());
    return false;
  }
  int64_t raw = 0;
  bool seen = false;
  for (uint32_t i = 0; i < buffer_count; ++i) {
    const void* data = nullptr;
    uint64_t length = 0;
    TRITONSERVER_MemoryType type = TRITONSERVER_MEMORY_CPU;
    int64_t id = 0;
    TRITONSERVER_Error* buffer_err =
        TRITONBACKEND_InputBuffer(input, i, &data, &length, &type, &id);
    if (buffer_err != nullptr) {
      *err = buffer_err;
      return false;
    }
    if (length == 0) continue;
    if (!HostAccessible(type) || data == nullptr || length != sizeof(int64_t) || seen) {
      *err = TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INVALID_ARG, (std::string(name) + ": invalid INT64 buffer").c_str());
      return false;
    }
    std::memcpy(&raw, data, sizeof(raw));
    seen = true;
  }
  if (!seen) return false;  // absent, caller keeps the default
  *value = raw;
  return true;
}

bool HasInput(TRITONBACKEND_Request* request, const char* name) {
  TRITONBACKEND_Input* input = nullptr;
  TRITONSERVER_Error* err = TRITONBACKEND_RequestInput(request, name, &input);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return false;
  }
  return true;
}

int32_t ReadConfigInt(const nlohmann::json& params, const char* key, int32_t fallback) {
  if (!params.contains(key) || !params[key].contains("string_value")) return fallback;
  try {
    return std::stoi(params[key]["string_value"].get<std::string>());
  } catch (...) {
    return fallback;
  }
}

double ReadConfigFloat(const nlohmann::json& params, const char* key, double fallback) {
  if (!params.contains(key) || !params[key].contains("string_value")) return fallback;
  try {
    return std::stod(params[key]["string_value"].get<std::string>());
  } catch (...) {
    return fallback;
  }
}

std::string ReadConfigString(const nlohmann::json& params, const char* key) {
  if (!params.contains(key) || !params[key].contains("string_value")) return std::string();
  return params[key]["string_value"].get<std::string>();
}

}  // namespace

extern "C" {

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_Initialize(
    TRITONBACKEND_Backend* backend) {
  const char* cname = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_BackendName(backend, &cname));

  uint32_t api_version_major = 0;
  uint32_t api_version_minor = 0;
  RETURN_IF_ERR(TRITONBACKEND_ApiVersion(&api_version_major, &api_version_minor));
  if ((api_version_major != TRITONBACKEND_API_VERSION_MAJOR) ||
      (api_version_minor < TRITONBACKEND_API_VERSION_MINOR)) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_UNSUPPORTED,
        "Triton backend API version does not support the sdcpp backend");
  }

  TRITONSERVER_LogMessage(
      TRITONSERVER_LOG_INFO, __FILE__, __LINE__,
      (std::string("Initialized custom Triton backend: ") + (cname ? cname : "sdcpp")).c_str());
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_Finalize(TRITONBACKEND_Backend* backend) {
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInitialize(TRITONBACKEND_Model* model) {
  const char* cname = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelName(model, &cname));

  uint64_t version = 1;
  RETURN_IF_ERR(TRITONBACKEND_ModelVersion(model, &version));

  TRITONBACKEND_ArtifactType artifact_type;
  const char* clocation = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelRepository(model, &artifact_type, &clocation));

  TRITONSERVER_Message* config_msg = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelConfig(model, 1, &config_msg));
  const char* cfg_base = nullptr;
  size_t cfg_size = 0;
  RETURN_IF_ERR(TRITONSERVER_MessageSerializeToJson(config_msg, &cfg_base, &cfg_size));
  std::string cfg_str(cfg_base, cfg_size);
  TRITONSERVER_MessageDelete(config_msg);

  auto state = std::make_unique<ModelState>();
  state->name = cname ? cname : "sdcpp_model";
  state->version = version;
  state->version_dir = std::string(clocation) + "/" + std::to_string(version);

  try {
    auto cfg_json = nlohmann::json::parse(cfg_str);
    if (cfg_json.contains("parameters") && cfg_json["parameters"].is_object()) {
      const auto& params = cfg_json["parameters"];
      state->config.diffusion_model = ReadConfigString(params, "diffusion_model");
      state->config.vae = ReadConfigString(params, "vae");
      state->config.llm = ReadConfigString(params, "llm");
      state->config.threads = ReadConfigInt(params, "threads", 0);
      state->config.default_width = ReadConfigInt(params, "width", 1024);
      state->config.default_height = ReadConfigInt(params, "height", 1024);
      state->config.default_steps = ReadConfigInt(params, "steps", 4);
      state->config.default_cfg_scale = ReadConfigFloat(params, "cfg_scale", 1.0);
      const std::string override_dir = ReadConfigString(params, "model_dir");
      if (!override_dir.empty()) state->version_dir = override_dir;
    }
  } catch (...) {
  }

  state->engine = std::make_shared<SdcppEngine>();
  std::string init_err;
  const auto t0 = Clock::now();
  if (!state->engine->Initialize(state->config, state->version_dir, &init_err)) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INTERNAL,
        ("sdcpp backend failed initializing model '" + state->name + "': " + init_err).c_str());
  }
  const double init_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

  std::string msg = "sdcpp backend loaded model '" + state->name + "' v" +
                    std::to_string(state->version) + " (" + state->engine->model_version() +
                    ") on GPU: " + state->engine->device_name() +
                    " in " + std::to_string(static_cast<int>(init_ms)) + " ms";
  TRITONSERVER_LogMessage(TRITONSERVER_LOG_INFO, __FILE__, __LINE__, msg.c_str());

  RETURN_IF_ERR(TRITONBACKEND_ModelSetState(model, reinterpret_cast<void*>(state.release())));
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelFinalize(TRITONBACKEND_Model* model) {
  void* vstate = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelState(model, &vstate));
  delete reinterpret_cast<ModelState*>(vstate);
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceInitialize(
    TRITONBACKEND_ModelInstance* instance) {
  const char* cname = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceName(instance, &cname));

  TRITONBACKEND_Model* model = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceModel(instance, &model));

  void* vmodelstate = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelState(model, &vmodelstate));
  auto* model_state = reinterpret_cast<ModelState*>(vmodelstate);

  auto inst_state = std::make_unique<InstanceState>();
  inst_state->name = cname ? cname : "instance_0";
  inst_state->config = model_state->config;
  inst_state->engine = model_state->engine;

  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceSetState(
      instance, reinterpret_cast<void*>(inst_state.release())));
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceFinalize(
    TRITONBACKEND_ModelInstance* instance) {
  void* vstate = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceState(instance, &vstate));
  delete reinterpret_cast<InstanceState*>(vstate);
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceExecute(
    TRITONBACKEND_ModelInstance* instance, TRITONBACKEND_Request** requests,
    const uint32_t request_count) {
  void* vstate = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceState(instance, &vstate));
  auto* inst_state = reinterpret_cast<InstanceState*>(vstate);

  for (uint32_t r = 0; r < request_count; ++r) {
    TRITONBACKEND_Request* request = requests[r];
    TRITONBACKEND_Response* response = nullptr;
    TRITONSERVER_Error* resp_err = TRITONBACKEND_ResponseNew(&response, request);
    if (resp_err != nullptr) {
      TRITONSERVER_LogMessage(
          TRITONSERVER_LOG_ERROR, __FILE__, __LINE__, TRITONSERVER_ErrorMessage(resp_err));
      TRITONSERVER_ErrorDelete(resp_err);
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
      continue;
    }

    auto fail = [&](TRITONSERVER_Error_Code code, const std::string& msg) {
      TRITONSERVER_Error* send_err = TRITONSERVER_ErrorNew(code, msg.c_str());
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, send_err));
      TRITONSERVER_ErrorDelete(send_err);
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
    };

    if (!inst_state->engine) {
      fail(TRITONSERVER_ERROR_INTERNAL, "sdcpp backend has no engine");
      continue;
    }

    std::string prompt;
    std::string read_err;
    if (!ReadTritonStringInput(request, "PROMPT", &prompt, &read_err)) {
      fail(TRITONSERVER_ERROR_INVALID_ARG, "Missing PROMPT: " + read_err);
      continue;
    }
    if (prompt.empty()) {
      fail(TRITONSERVER_ERROR_INVALID_ARG, "PROMPT must not be empty");
      continue;
    }

    ImageRequest image_request;
    image_request.prompt = prompt;
    image_request.width = inst_state->config.default_width;
    image_request.height = inst_state->config.default_height;
    image_request.steps = inst_state->config.default_steps;
    image_request.cfg_scale = inst_state->config.default_cfg_scale;

    if (HasInput(request, "NEGATIVE_PROMPT") &&
        !ReadTritonStringInput(request, "NEGATIVE_PROMPT", &image_request.negative_prompt,
                               &read_err)) {
      fail(TRITONSERVER_ERROR_INVALID_ARG, "Invalid NEGATIVE_PROMPT: " + read_err);
      continue;
    }

    std::string scalar_err;
    bool bad_scalar = false;
    // nullptr means "absent"; an error is only reported for a present but
    // malformed tensor, so these stay optional.
    if (auto* err = ReadOptionalScalarInput(request, "WIDTH", &image_request.width)) {
      scalar_err = TRITONSERVER_ErrorMessage(err);
      TRITONSERVER_ErrorDelete(err);
      bad_scalar = true;
    }
    if (!bad_scalar) {
      if (auto* err = ReadOptionalScalarInput(request, "HEIGHT", &image_request.height)) {
        scalar_err = TRITONSERVER_ErrorMessage(err);
        TRITONSERVER_ErrorDelete(err);
        bad_scalar = true;
      }
    }
    if (!bad_scalar) {
      if (auto* err = ReadOptionalScalarInput(request, "STEPS", &image_request.steps)) {
        scalar_err = TRITONSERVER_ErrorMessage(err);
        TRITONSERVER_ErrorDelete(err);
        bad_scalar = true;
      }
    }
    if (!bad_scalar) {
      float cfg = static_cast<float>(image_request.cfg_scale);
      if (auto* err = ReadOptionalScalarInput(request, "CFG_SCALE", &cfg)) {
        scalar_err = TRITONSERVER_ErrorMessage(err);
        TRITONSERVER_ErrorDelete(err);
        bad_scalar = true;
      } else {
        image_request.cfg_scale = cfg;
      }
    }
    if (bad_scalar) {
      fail(TRITONSERVER_ERROR_INVALID_ARG, scalar_err);
      continue;
    }

    if (HasInput(request, "SEED")) {
      TRITONSERVER_Error* seed_err = nullptr;
      if (!ReadOptionalInt64(request, "SEED", &image_request.seed, &seed_err) && seed_err != nullptr) {
        fail(TRITONSERVER_ERROR_INVALID_ARG, TRITONSERVER_ErrorMessage(seed_err));
        TRITONSERVER_ErrorDelete(seed_err);
        continue;
      }
    }

    if (image_request.width <= 0 || image_request.height <= 0 ||
        (image_request.width % 16) != 0 || (image_request.height % 16) != 0) {
      fail(
          TRITONSERVER_ERROR_INVALID_ARG,
          "WIDTH and HEIGHT must be positive multiples of 16");
      continue;
    }

    std::string png;
    std::string gen_err;
    ImageMetrics metrics;
    if (!inst_state->engine->GenerateImage(image_request, &png, &metrics, &gen_err)) {
      fail(TRITONSERVER_ERROR_INTERNAL, gen_err);
      continue;
    }

    TRITONSERVER_Error* out_err = nullptr;
    if (IsOutputRequested(request, "IMAGE")) {
      out_err = WriteTritonBytesOutput(response, "IMAGE", png);
    }
    if (out_err == nullptr && IsOutputRequested(request, "METRICS")) {
      out_err = WriteTritonBytesOutput(
          response, "METRICS", BuildMetricsJson(*inst_state->engine, metrics));
    }
    TRITONSERVER_ErrorDelete(
        TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, out_err));
    if (out_err != nullptr) TRITONSERVER_ErrorDelete(out_err);
    TRITONSERVER_ErrorDelete(
        TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
  }

  return nullptr;
}

}  // extern "C"
