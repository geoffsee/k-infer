#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "../../rerank/rerank.h"
#include "metal_diffusion_engine.h"
#include "metal_llm_engine.h"
#include "triton/core/tritonbackend.h"
#include "triton/core/tritonserver.h"

namespace {

using Clock = std::chrono::steady_clock;

#define RETURN_IF_ERR(X)             \
  do {                               \
    TRITONSERVER_Error* err__ = (X); \
    if (err__ != nullptr) {          \
      return err__;                  \
    }                                \
  } while (false)

enum class TaskKind { Chat, Embed, Rerank, Image };

struct ModelState {
  std::string name;
  uint64_t version = 1;
  std::string version_dir;
  TaskKind task = TaskKind::Chat;
  int32_t default_max_tokens = 128;
  float default_temperature = 0.2f;
  int32_t max_seq_len_override = 0;
  int32_t default_width = 512;
  int32_t default_height = 512;
  int32_t default_steps = 4;
  std::shared_ptr<triton::backend::metal::MetalLlmEngine> llm;
  std::shared_ptr<triton::backend::metal::MetalDiffusionEngine> diffusion;
};

struct InstanceState {
  std::string name;
  TaskKind task = TaskKind::Chat;
  int32_t default_max_tokens = 128;
  float default_temperature = 0.2f;
  int32_t default_width = 512;
  int32_t default_height = 512;
  int32_t default_steps = 4;
  std::shared_ptr<triton::backend::metal::MetalLlmEngine> llm;
  std::shared_ptr<triton::backend::metal::MetalDiffusionEngine> diffusion;
};

bool IsOutputRequested(TRITONBACKEND_Request* request, const char* target_name) {
  uint32_t count = 0;
  TRITONSERVER_Error* err = TRITONBACKEND_RequestOutputCount(request, &count);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return false;
  }
  for (uint32_t i = 0; i < count; ++i) {
    const char* name = nullptr;
    err = TRITONBACKEND_RequestOutputName(request, i, &name);
    if (err != nullptr) {
      TRITONSERVER_ErrorDelete(err);
      continue;
    }
    if (name != nullptr && std::strcmp(name, target_name) == 0) {
      return true;
    }
  }
  return false;
}

TRITONSERVER_Error* WriteTritonBytesOutput(
    TRITONBACKEND_Response* response, const char* output_name, const std::string& payload) {
  const int64_t out_shape[1] = {1};
  TRITONBACKEND_Output* output = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ResponseOutput(
      response, &output, output_name, TRITONSERVER_TYPE_BYTES, out_shape, 1));

  uint32_t str_len = static_cast<uint32_t>(payload.size());
  uint64_t total_bytes = sizeof(uint32_t) + str_len;
  void* out_buffer = nullptr;
  TRITONSERVER_MemoryType out_mem_type = TRITONSERVER_MEMORY_CPU;
  int64_t out_mem_id = 0;
  RETURN_IF_ERR(
      TRITONBACKEND_OutputBuffer(output, &out_buffer, total_bytes, &out_mem_type, &out_mem_id));

  if (out_buffer != nullptr) {
    std::memcpy(out_buffer, &str_len, sizeof(uint32_t));
    if (str_len > 0) {
      std::memcpy(
          static_cast<uint8_t*>(out_buffer) + sizeof(uint32_t), payload.data(), str_len);
    }
  }
  return nullptr;
}

TRITONSERVER_Error* WriteTritonFp32Vector(
    TRITONBACKEND_Response* response, const char* output_name, const std::vector<float>& values) {
  const int64_t out_shape[1] = {static_cast<int64_t>(values.size())};
  TRITONBACKEND_Output* output = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ResponseOutput(
      response, &output, output_name, TRITONSERVER_TYPE_FP32, out_shape, 1));

  uint64_t total_bytes = values.size() * sizeof(float);
  void* out_buffer = nullptr;
  TRITONSERVER_MemoryType out_mem_type = TRITONSERVER_MEMORY_CPU;
  int64_t out_mem_id = 0;
  RETURN_IF_ERR(
      TRITONBACKEND_OutputBuffer(output, &out_buffer, total_bytes, &out_mem_type, &out_mem_id));
  if (out_buffer != nullptr && total_bytes > 0) {
    std::memcpy(out_buffer, values.data(), total_bytes);
  }
  return nullptr;
}

bool ReadTritonStringInput(
    TRITONBACKEND_Request* request, const char* input_name, std::string* out,
    std::string* err_msg) {
  TRITONBACKEND_Input* input = nullptr;
  TRITONSERVER_Error* err = TRITONBACKEND_RequestInput(request, input_name, &input);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return false;
  }

  TRITONSERVER_DataType dtype;
  const int64_t* shape = nullptr;
  uint32_t dims_count = 0;
  uint64_t byte_size = 0;
  uint32_t buffer_count = 0;
  err = TRITONBACKEND_InputProperties(
      input, nullptr, &dtype, &shape, &dims_count, &byte_size, &buffer_count);
  if (err != nullptr) {
    if (err_msg) *err_msg = TRITONSERVER_ErrorMessage(err);
    TRITONSERVER_ErrorDelete(err);
    return false;
  }

  std::vector<uint8_t> contiguous(byte_size);
  size_t offset = 0;
  for (uint32_t b = 0; b < buffer_count; ++b) {
    const void* buf = nullptr;
    uint64_t buf_bytes = 0;
    TRITONSERVER_MemoryType mem_type = TRITONSERVER_MEMORY_CPU;
    int64_t mem_id = 0;
    err = TRITONBACKEND_InputBuffer(input, b, &buf, &buf_bytes, &mem_type, &mem_id);
    if (err != nullptr) {
      if (err_msg) *err_msg = TRITONSERVER_ErrorMessage(err);
      TRITONSERVER_ErrorDelete(err);
      return false;
    }
    if (buf != nullptr && buf_bytes > 0) {
      std::memcpy(contiguous.data() + offset, buf, buf_bytes);
      offset += buf_bytes;
    }
  }

  if (dtype == TRITONSERVER_TYPE_BYTES) {
    if (contiguous.size() < sizeof(uint32_t)) {
      out->clear();
      return true;
    }
    uint32_t str_len = 0;
    std::memcpy(&str_len, contiguous.data(), sizeof(uint32_t));
    if (sizeof(uint32_t) + str_len > contiguous.size()) {
      str_len = static_cast<uint32_t>(contiguous.size() - sizeof(uint32_t));
    }
    out->assign(reinterpret_cast<const char*>(contiguous.data() + sizeof(uint32_t)), str_len);
    return true;
  }

  out->assign(reinterpret_cast<const char*>(contiguous.data()), contiguous.size());
  return true;
}

template <typename T>
bool ReadOptionalScalarInput(
    TRITONBACKEND_Request* request, const char* input_name, T* value_out) {
  uint32_t input_count = 0;
  TRITONSERVER_Error* err = TRITONBACKEND_RequestInputCount(request, &input_count);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return false;
  }
  bool exists = false;
  for (uint32_t i = 0; i < input_count; ++i) {
    const char* name = nullptr;
    err = TRITONBACKEND_RequestInputName(request, i, &name);
    if (err != nullptr) {
      TRITONSERVER_ErrorDelete(err);
      continue;
    }
    if (name != nullptr && std::strcmp(name, input_name) == 0) {
      exists = true;
      break;
    }
  }
  if (!exists) return false;

  TRITONBACKEND_Input* input = nullptr;
  err = TRITONBACKEND_RequestInput(request, input_name, &input);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return false;
  }
  const void* buf = nullptr;
  uint64_t buf_bytes = 0;
  TRITONSERVER_MemoryType mem_type = TRITONSERVER_MEMORY_CPU;
  int64_t mem_id = 0;
  err = TRITONBACKEND_InputBuffer(input, 0, &buf, &buf_bytes, &mem_type, &mem_id);
  if (err != nullptr) {
    TRITONSERVER_ErrorDelete(err);
    return false;
  }
  if (buf != nullptr && buf_bytes >= sizeof(T)) {
    std::memcpy(value_out, buf, sizeof(T));
    return true;
  }
  return false;
}

std::string BuildMetricsJson(
    const triton::backend::metal::MetalLlmEngine& engine,
    const triton::backend::metal::InferenceMetrics& inf) {
  const auto& lm = engine.load_metrics();
  const auto& cfg = engine.config();
  nlohmann::json j = {
      {"device", engine.device_name()},
      {"model_config",
       {{"model_type", cfg.model_type},
        {"hidden_size", cfg.hidden_size},
        {"intermediate_size", cfg.intermediate_size},
        {"num_hidden_layers", cfg.num_hidden_layers},
        {"num_attention_heads", cfg.num_attention_heads},
        {"num_key_value_heads", cfg.num_key_value_heads},
        {"head_dim", cfg.head_dim()},
        {"vocab_size", cfg.vocab_size},
        {"quant_bits", cfg.quant_bits}}},
      {"load",
       {{"metal_init_shader_ms", lm.metal_init_shader_ms},
        {"config_parse_ms", lm.config_parse_ms},
        {"tokenizer_file_read_ms", lm.tokenizer_file_read_ms},
        {"tokenizer_json_parse_ms", lm.tokenizer_json_parse_ms},
        {"tokenizer_table_build_ms", lm.tokenizer_table_build_ms},
        {"tokenizer_total_ms", lm.tokenizer_total_ms},
        {"safetensors_header_ms", lm.safetensors_header_ms},
        {"weights_upload_ms", lm.weights_upload_ms},
        {"kv_activation_alloc_ms", lm.kv_activation_alloc_ms},
        {"engine_total_ms", lm.engine_total_ms},
        {"triton_model_init_ms", lm.triton_model_init_ms},
        {"weight_bytes", lm.weight_bytes},
        {"kv_cache_bytes", lm.kv_cache_bytes},
        {"activation_bytes", lm.activation_bytes},
        {"num_shards", lm.num_shards},
        {"quant_bits", lm.quant_bits}}},
      {"inference",
       {{"prompt_tokens", inf.prompt_tokens},
        {"generated_tokens", inf.generated_tokens},
        {"decode_steps", inf.decode_steps},
        {"tokenize_ms", inf.tokenize_ms},
        {"prefill_gpu_ms", inf.prefill_gpu_ms},
        {"first_token_sample_ms", inf.first_token_sample_ms},
        {"ttft_ms", inf.ttft_ms},
        {"decode_ms", inf.decode_ms},
        {"detokenize_ms", inf.detokenize_ms},
        {"total_ms", inf.total_ms},
        {"input_tokens_per_sec", inf.input_tokens_per_sec},
        {"ttft_tokens_per_sec", inf.ttft_tokens_per_sec},
        {"output_tokens_per_sec", inf.output_tokens_per_sec}}}};
  return j.dump();
}

std::string BuildDiffusionMetricsJson(
    const triton::backend::metal::MetalDiffusionEngine& engine,
    const triton::backend::metal::DiffusionMetrics& m) {
  nlohmann::json j = {
      {"device", engine.device_name()},
      {"model_config",
       {{"model_type", engine.config().model_type},
        {"has_transformer_weights", engine.config().has_transformer_weights}}},
      {"inference",
       {{"width", m.width},
        {"height", m.height},
        {"steps", m.steps},
        {"total_ms", m.total_ms},
        {"encode_ms", m.encode_ms},
        {"denoise_ms", m.denoise_ms},
        {"decode_ms", m.decode_ms},
        {"png_ms", m.png_ms}}}};
  return j.dump();
}

TaskKind ParseTask(const nlohmann::json& params) {
  if (!params.contains("task") || !params["task"].contains("string_value")) {
    return TaskKind::Chat;
  }
  std::string task = params["task"]["string_value"].get<std::string>();
  for (char& c : task) c = static_cast<char>(::tolower(c));
  if (task == "embed" || task == "embedding" || task == "embeddings") return TaskKind::Embed;
  if (kinfer::rerank::IsRerankTask(task)) return TaskKind::Rerank;
  if (task == "image" || task == "images" || task == "diffusion") return TaskKind::Image;
  return TaskKind::Chat;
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
        "Triton backend API version does not support Metal backend");
  }

  TRITONSERVER_LogMessage(
      TRITONSERVER_LOG_INFO, __FILE__, __LINE__,
      (std::string("Initialized custom Triton backend: ") + (cname ? cname : "metal")).c_str());
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_Finalize(
    TRITONBACKEND_Backend* backend) {
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInitialize(
    TRITONBACKEND_Model* model) {
  auto t0 = Clock::now();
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
  state->name = cname ? cname : "metal_model";
  state->version = version;
  state->version_dir = std::string(clocation) + "/" + std::to_string(version);

  nlohmann::json cfg_json;
  try {
    cfg_json = nlohmann::json::parse(cfg_str);
    if (cfg_json.contains("parameters") && cfg_json["parameters"].is_object()) {
      const auto& params = cfg_json["parameters"];
      state->task = ParseTask(params);
      if (params.contains("max_new_tokens") &&
          params["max_new_tokens"].contains("string_value")) {
        state->default_max_tokens =
            std::stoi(params["max_new_tokens"]["string_value"].get<std::string>());
      }
      if (params.contains("temperature") &&
          params["temperature"].contains("string_value")) {
        state->default_temperature =
            std::stof(params["temperature"]["string_value"].get<std::string>());
      }
      if (params.contains("model_dir") && params["model_dir"].contains("string_value")) {
        std::string override_dir = params["model_dir"]["string_value"].get<std::string>();
        if (!override_dir.empty()) {
          state->version_dir = override_dir;
        }
      }
      if (params.contains("max_seq_len") && params["max_seq_len"].contains("string_value")) {
        state->max_seq_len_override =
            std::stoi(params["max_seq_len"]["string_value"].get<std::string>());
      }
      if (params.contains("width") && params["width"].contains("string_value")) {
        state->default_width = std::stoi(params["width"]["string_value"].get<std::string>());
      }
      if (params.contains("height") && params["height"].contains("string_value")) {
        state->default_height = std::stoi(params["height"]["string_value"].get<std::string>());
      }
      if (params.contains("steps") && params["steps"].contains("string_value")) {
        state->default_steps = std::stoi(params["steps"]["string_value"].get<std::string>());
      }
    }
  } catch (...) {
  }

  if (cfg_json.is_object()) {
    try {
      kinfer::rerank::ValidateScoreContract(cfg_json, state->task == TaskKind::Rerank);
    } catch (const std::exception& ex) {
      return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, ex.what());
    }
  }

  std::string init_err;
  if (state->task == TaskKind::Image) {
    state->diffusion = std::make_shared<triton::backend::metal::MetalDiffusionEngine>();
    if (!state->diffusion->Initialize(state->version_dir, &init_err)) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INTERNAL,
          ("Metal diffusion engine failed for '" + state->name + "': " + init_err).c_str());
    }
  } else {
    state->llm = std::make_shared<triton::backend::metal::MetalLlmEngine>();
    if (!state->llm->Initialize(state->version_dir, &init_err, state->max_seq_len_override)) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INTERNAL,
          ("Metal backend failed initializing model '" + state->name + "': " + init_err).c_str());
    }
    double total_model_init_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    state->llm->set_triton_model_init_ms(total_model_init_ms);
    if (state->task == TaskKind::Rerank && !state->llm->SupportsScore()) {
      return TRITONSERVER_ErrorNew(
          TRITONSERVER_ERROR_INVALID_ARG,
          ("Rerank model '" + state->name + "' has no yes/no tokenizer tokens").c_str());
    }
  }

  std::string task_label = "chat";
  switch (state->task) {
    case TaskKind::Chat: break;
    case TaskKind::Embed: task_label = "embed"; break;
    case TaskKind::Rerank: task_label = "rerank"; break;
    case TaskKind::Image: task_label = "image"; break;
  }
  std::string device = state->task == TaskKind::Image ? state->diffusion->device_name()
                                                      : state->llm->device_name();
  std::string msg = "Metal backend loaded model '" + state->name + "' v" +
                    std::to_string(state->version) + " task=" + task_label +
                    " on GPU: " + device;
  TRITONSERVER_LogMessage(TRITONSERVER_LOG_INFO, __FILE__, __LINE__, msg.c_str());

  RETURN_IF_ERR(TRITONBACKEND_ModelSetState(model, reinterpret_cast<void*>(state.release())));
  return nullptr;
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelFinalize(
    TRITONBACKEND_Model* model) {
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
  inst_state->task = model_state->task;
  inst_state->llm = model_state->llm;
  inst_state->diffusion = model_state->diffusion;
  inst_state->default_max_tokens = model_state->default_max_tokens;
  inst_state->default_temperature = model_state->default_temperature;
  inst_state->default_width = model_state->default_width;
  inst_state->default_height = model_state->default_height;
  inst_state->default_steps = model_state->default_steps;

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

    const bool rerank_task = inst_state->task == TaskKind::Rerank;
    const bool want_score = IsOutputRequested(request, "SCORE");
    if (rerank_task || want_score) {
      const std::string contract_err = kinfer::rerank::ScoreRequestError(
          rerank_task, want_score,
          IsOutputRequested(request, "EMBEDDING") || IsOutputRequested(request, "REPLY") ||
              IsOutputRequested(request, "IMAGE"));
      if (!contract_err.empty()) {
        fail(TRITONSERVER_ERROR_INVALID_ARG, contract_err);
        continue;
      }
      std::string prompt;
      std::string read_err;
      if (!ReadTritonStringInput(request, "PROMPT", &prompt, &read_err)) {
        fail(TRITONSERVER_ERROR_INVALID_ARG, "Missing or invalid PROMPT input: " + read_err);
        continue;
      }
      float score = 0.0f;
      std::string score_err;
      triton::backend::metal::InferenceMetrics inf_metrics{};
      if (!inst_state->llm->Score(prompt, &score, &score_err, &inf_metrics)) {
        fail(TRITONSERVER_ERROR_INVALID_ARG, score_err);
        continue;
      }
      TRITONSERVER_Error* out_err = WriteTritonFp32Vector(response, "SCORE", {score});
      if (out_err == nullptr && IsOutputRequested(request, "METRICS")) {
        out_err = WriteTritonBytesOutput(
            response, "METRICS", BuildMetricsJson(*inst_state->llm, inf_metrics));
      }
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, out_err));
      if (out_err != nullptr) TRITONSERVER_ErrorDelete(out_err);
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
      continue;
    }

    const bool want_embed = inst_state->task == TaskKind::Embed ||
                            IsOutputRequested(request, "EMBEDDING");
    const bool want_image = inst_state->task == TaskKind::Image ||
                            IsOutputRequested(request, "IMAGE");

    if (want_embed && !want_image) {
      if (!inst_state->llm) {
        fail(TRITONSERVER_ERROR_INTERNAL, "Embed task has no LLM engine");
        continue;
      }
      std::string input_text;
      std::string read_err;
      // Prefer INPUT; fall back to PROMPT for convenience.
      if (!ReadTritonStringInput(request, "INPUT", &input_text, &read_err)) {
        if (!ReadTritonStringInput(request, "PROMPT", &input_text, &read_err)) {
          fail(TRITONSERVER_ERROR_INVALID_ARG, "Missing INPUT/PROMPT: " + read_err);
          continue;
        }
      }
      std::vector<float> embedding;
      std::string gen_err;
      triton::backend::metal::InferenceMetrics inf_metrics{};
      if (!inst_state->llm->Embed(input_text, &embedding, &gen_err, &inf_metrics)) {
        fail(TRITONSERVER_ERROR_INTERNAL, gen_err);
        continue;
      }
      TRITONSERVER_Error* out_err = nullptr;
      if (IsOutputRequested(request, "EMBEDDING")) {
        out_err = WriteTritonFp32Vector(response, "EMBEDDING", embedding);
      }
      if (out_err == nullptr && IsOutputRequested(request, "METRICS")) {
        out_err = WriteTritonBytesOutput(
            response, "METRICS", BuildMetricsJson(*inst_state->llm, inf_metrics));
      }
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, out_err));
      if (out_err != nullptr) TRITONSERVER_ErrorDelete(out_err);
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
      continue;
    }

    if (want_image) {
      if (!inst_state->diffusion) {
        // Chat-only models cannot serve IMAGE; require task=image model.
        fail(
            TRITONSERVER_ERROR_UNSUPPORTED,
            "IMAGE output requires a Metal model with parameters.task=image");
        continue;
      }
      std::string prompt;
      std::string read_err;
      if (!ReadTritonStringInput(request, "PROMPT", &prompt, &read_err)) {
        fail(TRITONSERVER_ERROR_INVALID_ARG, "Missing PROMPT: " + read_err);
        continue;
      }
      int32_t width = inst_state->default_width;
      int32_t height = inst_state->default_height;
      int32_t steps = inst_state->default_steps;
      int64_t seed = 0;
      ReadOptionalScalarInput<int32_t>(request, "WIDTH", &width);
      ReadOptionalScalarInput<int32_t>(request, "HEIGHT", &height);
      ReadOptionalScalarInput<int32_t>(request, "STEPS", &steps);
      ReadOptionalScalarInput<int64_t>(request, "SEED", &seed);

      std::string png;
      std::string gen_err;
      triton::backend::metal::DiffusionMetrics diff_metrics{};
      if (!inst_state->diffusion->GenerateImage(
              prompt, width, height, steps, seed, &png, &gen_err, &diff_metrics)) {
        fail(TRITONSERVER_ERROR_INTERNAL, gen_err);
        continue;
      }
      TRITONSERVER_Error* out_err = nullptr;
      if (IsOutputRequested(request, "IMAGE")) {
        out_err = WriteTritonBytesOutput(response, "IMAGE", png);
      }
      if (out_err == nullptr && IsOutputRequested(request, "METRICS")) {
        out_err = WriteTritonBytesOutput(
            response, "METRICS", BuildDiffusionMetricsJson(*inst_state->diffusion, diff_metrics));
      }
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, out_err));
      if (out_err != nullptr) TRITONSERVER_ErrorDelete(out_err);
      TRITONSERVER_ErrorDelete(
          TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
      continue;
    }

    // Default: chat
    if (!inst_state->llm) {
      fail(TRITONSERVER_ERROR_INTERNAL, "Chat task has no LLM engine");
      continue;
    }
    std::string prompt;
    std::string read_err;
    if (!ReadTritonStringInput(request, "PROMPT", &prompt, &read_err)) {
      fail(TRITONSERVER_ERROR_INVALID_ARG, "Missing or invalid PROMPT input: " + read_err);
      continue;
    }

    int32_t max_tokens = inst_state->default_max_tokens;
    ReadOptionalScalarInput<int32_t>(request, "MAX_TOKENS", &max_tokens);

    float temperature = inst_state->default_temperature;
    ReadOptionalScalarInput<float>(request, "TEMPERATURE", &temperature);

    std::string reply_text;
    std::string gen_err;
    triton::backend::metal::InferenceMetrics inf_metrics{};
    if (!inst_state->llm->GenerateChatReply(
            prompt, max_tokens, temperature, &reply_text, &gen_err, &inf_metrics)) {
      fail(TRITONSERVER_ERROR_INTERNAL, gen_err);
      continue;
    }

    TRITONSERVER_Error* out_err = nullptr;
    if (IsOutputRequested(request, "REPLY")) {
      out_err = WriteTritonBytesOutput(response, "REPLY", reply_text);
    }
    if (out_err == nullptr && IsOutputRequested(request, "METRICS")) {
      std::string metrics_json = BuildMetricsJson(*inst_state->llm, inf_metrics);
      out_err = WriteTritonBytesOutput(response, "METRICS", metrics_json);
    }

    TRITONSERVER_ErrorDelete(
        TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, out_err));
    if (out_err != nullptr) {
      TRITONSERVER_ErrorDelete(out_err);
    }
    TRITONSERVER_ErrorDelete(
        TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
  }

  return nullptr;
}

}  // extern "C"
