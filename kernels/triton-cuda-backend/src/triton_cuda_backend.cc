#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "lfm2_moe_engine.h"
#include "triton_io.h"
#include "triton/core/tritonbackend.h"
#include "triton/core/tritonserver.h"

namespace {

using Clock = std::chrono::steady_clock;

using namespace kinfer::triton_io;

enum class TaskKind { Chat, Embed, Image };

struct ModelState {
  std::string name;
  uint64_t version = 1;
  std::string version_dir;
  TaskKind task = TaskKind::Chat;
  int32_t default_max_tokens = 128;
  float default_temperature = 0.2f;
  int32_t max_seq_len_override = 0;
  std::shared_ptr<triton::backend::cuda::Lfm2MoeEngine> llm;
};

struct InstanceState {
  std::string name;
  TaskKind task = TaskKind::Chat;
  int32_t default_max_tokens = 128;
  float default_temperature = 0.2f;
  std::shared_ptr<triton::backend::cuda::Lfm2MoeEngine> llm;
};

std::string BuildMetricsJson(
    const triton::backend::cuda::Lfm2MoeEngine& engine,
    const triton::backend::cuda::InferenceMetrics& inf) {
  const auto& lm = engine.load_metrics();
  const auto& cfg = engine.config();
  nlohmann::json j = {
      {"device", engine.device_name()},
      {"model_config",
       {{"model_type", cfg.model_type},
        {"hidden_size", cfg.hidden_size},
        {"intermediate_size", cfg.intermediate_size},
        {"num_hidden_layers", cfg.num_hidden_layers},
        {"num_dense_layers", cfg.num_dense_layers},
        {"num_experts", cfg.num_experts},
        {"num_experts_per_tok", cfg.num_experts_per_tok},
        {"num_attention_heads", cfg.num_attention_heads},
        {"num_key_value_heads", cfg.num_key_value_heads},
        {"head_dim", cfg.head_dim()},
        {"vocab_size", cfg.vocab_size},
        {"quant_bits", cfg.quant_bits}}},
      {"load",
       {{"cuda_init_ms", lm.cuda_init_ms},
        {"config_parse_ms", lm.config_parse_ms},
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

TaskKind ParseTask(const nlohmann::json& params) {
  if (!params.contains("task") || !params["task"].contains("string_value")) {
    return TaskKind::Chat;
  }
  std::string task = params["task"]["string_value"].get<std::string>();
  for (char& c : task) c = static_cast<char>(::tolower(c));
  if (task == "embed" || task == "embedding" || task == "embeddings") return TaskKind::Embed;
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
        "Triton backend API version does not support CUDA backend");
  }

  TRITONSERVER_LogMessage(
      TRITONSERVER_LOG_INFO, __FILE__, __LINE__,
      (std::string("Initialized custom Triton backend: ") + (cname ? cname : "cuda")).c_str());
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
  state->name = cname ? cname : "cuda_model";
  state->version = version;
  state->version_dir = std::string(clocation) + "/" + std::to_string(version);

  try {
    auto cfg_json = nlohmann::json::parse(cfg_str);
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
    }
  } catch (...) {
  }

  std::string init_err;
  if (state->task == TaskKind::Image) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_UNSUPPORTED,
        ("CUDA backend does not support task=image for '" + state->name + "'").c_str());
  }
  state->llm = std::make_shared<triton::backend::cuda::Lfm2MoeEngine>();
  if (!state->llm->Initialize(state->version_dir, &init_err, state->max_seq_len_override)) {
    return TRITONSERVER_ErrorNew(
        TRITONSERVER_ERROR_INTERNAL,
        ("CUDA backend failed initializing model '" + state->name + "': " + init_err).c_str());
  }
  state->llm->set_triton_model_init_ms(
      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());

  std::string task_label = state->task == TaskKind::Embed ? "embed" : "chat";
  std::string device = state->llm->device_name();
  std::string msg = "CUDA backend loaded model '" + state->name + "' v" +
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
  inst_state->default_max_tokens = model_state->default_max_tokens;
  inst_state->default_temperature = model_state->default_temperature;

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
      triton::backend::cuda::InferenceMetrics inf_metrics{};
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
      fail(TRITONSERVER_ERROR_UNSUPPORTED, "The CUDA backend does not serve IMAGE outputs");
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
    float temperature = inst_state->default_temperature;
    auto* input_error = ReadOptionalScalarInput(request, "MAX_TOKENS", &max_tokens);
    if (!input_error) input_error = ReadOptionalScalarInput(request, "TEMPERATURE", &temperature);
    if (input_error) {
      fail(TRITONSERVER_ERROR_INVALID_ARG, TRITONSERVER_ErrorMessage(input_error));
      TRITONSERVER_ErrorDelete(input_error);
      continue;
    }

    std::string reply_text;
    std::string gen_err;
    triton::backend::cuda::InferenceMetrics inf_metrics{};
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
