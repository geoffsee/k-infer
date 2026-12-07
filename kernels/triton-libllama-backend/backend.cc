#include <llama.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>

#include "scheduler.h"
#include "triton_io.h"

namespace {
using namespace kinfer::triton_io;
using kinfer::libllama::GenerationCallbacks;
using kinfer::libllama::GenerationOutcome;
using kinfer::libllama::Scheduler;
using kinfer::libllama::SchedulerConfig;
using kinfer::libllama::Status;
using Clock = std::chrono::steady_clock;

struct Instance {
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
  std::unique_ptr<Scheduler> scheduler;
  double load_ms = 0;

  ~Instance() {
    // Fail outstanding requests while the model is still valid.
    if (scheduler) scheduler->Stop();
    scheduler.reset();
  }
};

TRITONSERVER_Error* ReadModelConfig(TRITONBACKEND_Model* model, nlohmann::json* out) {
  TRITONSERVER_Message* message = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ModelConfig(model, 1, &message));
  const char* base = nullptr;
  size_t size = 0;
  auto* error = TRITONSERVER_MessageSerializeToJson(message, &base, &size);
  if (!error) {
    try {
      *out = nlohmann::json::parse(base, base + size);
    } catch (const std::exception& e) {
      error = TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, e.what());
    }
  }
  TRITONSERVER_ErrorDelete(TRITONSERVER_MessageDelete(message));
  return error;
}

// Missing parameters keep their defaults; malformed ones fail the load.
void ReadIntParameter(const nlohmann::json& config, const char* key, int* value) {
  auto params = config.find("parameters");
  if (params == config.end() || !params->contains(key)) return;
  const auto& entry = (*params)[key];
  if (!entry.contains("string_value"))
    throw std::invalid_argument(std::string("parameter ") + key + " needs a string_value");
  const auto text = entry["string_value"].get<std::string>();
  size_t used = 0;
  long long parsed = 0;
  try {
    parsed = std::stoll(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used != text.size() || text.empty() || parsed < INT32_MIN || parsed > INT32_MAX)
    throw std::invalid_argument(std::string("parameter ") + key +
                                " must be an integer, got '" + text + "'");
  *value = static_cast<int>(parsed);
}

SchedulerConfig ParseSchedulerConfig(const nlohmann::json& config) {
  SchedulerConfig result;
  int queued_mib = static_cast<int>(result.max_queued_bytes >> 20);
  ReadIntParameter(config, "max_active_sequences", &result.max_active_sequences);
  ReadIntParameter(config, "max_queued_requests", &result.max_queued_requests);
  ReadIntParameter(config, "max_queued_mib", &queued_mib);
  ReadIntParameter(config, "max_sequence_tokens", &result.max_sequence_tokens);
  ReadIntParameter(config, "context_tokens", &result.context_tokens);
  ReadIntParameter(config, "batch_tokens", &result.batch_tokens);
  if (queued_mib < 1) throw std::invalid_argument("parameter max_queued_mib must be >= 1");
  result.max_queued_bytes = static_cast<size_t>(queued_mib) << 20;
  if (auto error = result.Validate(); !error.empty()) throw std::invalid_argument(error);
  return result;
}

TRITONSERVER_Error_Code ErrorCode(Status status) {
  switch (status) {
    case Status::InvalidArgument: return TRITONSERVER_ERROR_INVALID_ARG;
    case Status::Unavailable: return TRITONSERVER_ERROR_UNAVAILABLE;
    case Status::Cancelled: return TRITONSERVER_ERROR_CANCELLED;
    default: return TRITONSERVER_ERROR_INTERNAL;
  }
}

std::string MetricsJson(const GenerationOutcome& outcome, const Instance& instance) {
  const auto& m = outcome.metrics;
  const auto& c = instance.scheduler->config();
  nlohmann::json metrics = {
      {"load", {{"engine_total_ms", instance.load_ms}}},
      {"inference",
       {{"prompt_tokens", m.prompt_tokens},
        {"generated_tokens", m.generated_tokens},
        {"decode_steps", m.decode_steps},
        {"queue_ms", m.queue_ms},
        {"ttft_ms", m.ttft_ms},
        {"decode_ttft_ms", m.decode_ttft_ms},
        {"prefill_gpu_ms", m.prefill_ms},
        {"decode_ms", m.decode_ms},
        {"total_ms", m.total_ms},
        {"input_tokens_per_sec", m.prefill_ms > 0 ? 1000 * m.prompt_tokens / m.prefill_ms : 0},
        {"output_tokens_per_sec", m.decode_steps && m.decode_ms > 0 ? 1000 * m.decode_steps / m.decode_ms : 0}}},
      {"scheduler",
       {{"reserved_tokens", m.reserved_tokens},
        {"peak_active_sequences", m.peak_active_sequences},
        {"admission_order", m.admission_order},
        {"enqueue_at_ms", m.enqueue_at_ms},
        {"admission_at_ms", m.admission_at_ms},
        {"first_token_at_ms", m.first_token_at_ms},
        {"completion_at_ms", m.completion_at_ms},
        {"max_active_sequences", c.max_active_sequences},
        {"max_sequence_tokens", c.max_sequence_tokens},
        {"context_tokens", instance.scheduler->context_tokens()}}}};
  return metrics.dump();
}

void SendFinal(TRITONBACKEND_Request* request, TRITONBACKEND_Response* response,
               TRITONSERVER_Error* error) {
  TRITONSERVER_ErrorDelete(
      TRITONBACKEND_ResponseSend(response, TRITONSERVER_RESPONSE_COMPLETE_FINAL, error));
  TRITONSERVER_ErrorDelete(error);
  TRITONSERVER_ErrorDelete(TRITONBACKEND_RequestRelease(request, TRITONSERVER_REQUEST_RELEASE_ALL));
}

void Enqueue(Instance& instance, TRITONBACKEND_Request* request, TRITONBACKEND_Response* response) {
  std::string prompt, error;
  if (!ReadTritonStringInput(request, "PROMPT", &prompt, &error))
    return SendFinal(request, response,
                     TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, error.c_str()));
  int limit = 128;
  float temperature = 0;
  TRITONSERVER_Error* input_error = ReadOptionalScalarInput(request, "MAX_TOKENS", &limit);
  if (!input_error) input_error = ReadOptionalScalarInput(request, "TEMPERATURE", &temperature);
  if (input_error) return SendFinal(request, response, input_error);

  const bool want_reply = IsOutputRequested(request, "REPLY");
  const bool want_metrics = IsOutputRequested(request, "METRICS");
  GenerationCallbacks callbacks;
  callbacks.cancelled = [request] {
    bool cancelled = false;
    if (auto* e = TRITONBACKEND_RequestIsCancelled(request, &cancelled)) {
      TRITONSERVER_ErrorDelete(e);
      return false;
    }
    return cancelled;
  };
  Instance* owner = &instance;
  callbacks.on_complete = [owner, request, response, want_reply, want_metrics](GenerationOutcome&& outcome) {
    TRITONSERVER_Error* result = nullptr;
    if (outcome.status != Status::Ok) {
      result = TRITONSERVER_ErrorNew(ErrorCode(outcome.status), outcome.message.c_str());
    } else {
      try {
        if (want_reply) result = WriteTritonBytesOutput(response, "REPLY", outcome.reply);
        if (!result && want_metrics)
          result = WriteTritonBytesOutput(response, "METRICS", MetricsJson(outcome, *owner));
      } catch (const std::exception& error) {
        result = TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, error.what());
      }
    }
    SendFinal(request, response, result);
  };
  instance.scheduler->Submit(prompt, limit, temperature, std::move(callbacks));
}
}  // namespace

extern "C" {
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceInitialize(
    TRITONBACKEND_ModelInstance* inst) {
  TRITONBACKEND_Model* model;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceModel(inst, &model));
  TRITONBACKEND_ArtifactType type;
  const char* path;
  uint64_t version;
  RETURN_IF_ERR(TRITONBACKEND_ModelRepository(model, &type, &path));
  RETURN_IF_ERR(TRITONBACKEND_ModelVersion(model, &version));
  nlohmann::json config;
  RETURN_IF_ERR(ReadModelConfig(model, &config));
  try {
    const auto start = Clock::now();
    const auto scheduler_config = ParseSchedulerConfig(config);
    static std::once_flag init;
    std::call_once(init, llama_backend_init);
    if (!llama_supports_gpu_offload()) throw std::runtime_error("No GPU offload backend");
    const auto file = std::filesystem::path(path) / std::to_string(version) / "model.gguf";
    auto instance = std::make_unique<Instance>();
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    instance->model.reset(llama_model_load_from_file(file.c_str(), params));
    if (!instance->model) throw std::runtime_error("Could not load " + file.string());
    instance->scheduler = std::make_unique<Scheduler>(instance->model.get(), scheduler_config);
    instance->load_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    const auto& c = instance->scheduler->config();
    const auto message = "libllama scheduler: max_active_sequences=" + std::to_string(c.max_active_sequences) +
                         " max_sequence_tokens=" + std::to_string(c.max_sequence_tokens) +
                         " context_tokens=" + std::to_string(instance->scheduler->context_tokens()) +
                         " max_queued_requests=" + std::to_string(c.max_queued_requests) +
                         " batch_tokens=" + std::to_string(c.batch_tokens);
    TRITONSERVER_LogMessage(TRITONSERVER_LOG_INFO, __FILE__, __LINE__, message.c_str());
    RETURN_IF_ERR(TRITONBACKEND_ModelInstanceSetState(inst, instance.get()));
    instance.release();
    return nullptr;
  } catch (const std::invalid_argument& e) {
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, e.what());
  } catch (const std::exception& e) {
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, e.what());
  }
}

TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceFinalize(
    TRITONBACKEND_ModelInstance* inst) {
  void* state;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceState(inst, &state));
  delete static_cast<Instance*>(state);
  return nullptr;
}

// Requests are handed to the scheduler and released when it completes them,
// so this returns without waiting for generation.
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceExecute(
    TRITONBACKEND_ModelInstance* inst, TRITONBACKEND_Request** reqs, uint32_t count) {
  void* state;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceState(inst, &state));
  auto& instance = *static_cast<Instance*>(state);
  for (uint32_t i = 0; i < count; ++i) {
    TRITONBACKEND_Response* response = nullptr;
    if (auto* err = TRITONBACKEND_ResponseNew(&response, reqs[i])) {
      TRITONSERVER_LogMessage(TRITONSERVER_LOG_ERROR, __FILE__, __LINE__, TRITONSERVER_ErrorMessage(err));
      TRITONSERVER_ErrorDelete(err);
      TRITONSERVER_ErrorDelete(TRITONBACKEND_RequestRelease(reqs[i], TRITONSERVER_REQUEST_RELEASE_ALL));
      continue;
    }
    try {
      Enqueue(instance, reqs[i], response);
    } catch (const std::exception& e) {
      SendFinal(reqs[i], response, TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, e.what()));
    }
  }
  return nullptr;
}
}
