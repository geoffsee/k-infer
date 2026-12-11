#include <llama.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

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
  std::unique_ptr<llama_context, decltype(&llama_free)> embedding_context{nullptr, llama_free};
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> embedding_batch{
      nullptr, llama_batch_ext_free};
  const llama_vocab* embedding_vocab = nullptr;
  int embedding_context_tokens = 0;
  int embedding_batch_tokens = 0;
  int embedding_dimension = 0;
  bool embedding_task = false;
  std::mutex embedding_mutex;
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

std::string ReadStringParameter(const nlohmann::json& config, const char* key,
                                const std::string& fallback) {
  auto params = config.find("parameters");
  if (params == config.end() || !params->contains(key)) return fallback;
  const auto& entry = (*params)[key];
  if (!entry.contains("string_value") || !entry["string_value"].is_string())
    throw std::invalid_argument(std::string("parameter ") + key + " needs a string_value");
  return entry["string_value"].get<std::string>();
}

bool IsEmbeddingTask(const nlohmann::json& config) {
  auto task = ReadStringParameter(config, "task", "chat");
  for (char& c : task) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return task == "embed" || task == "embedding" || task == "embeddings";
}

bool DeclaresEmbeddingOutput(const nlohmann::json& config) {
  auto outputs = config.find("output");
  if (outputs == config.end() || !outputs->is_array()) return false;
  for (const auto& output : *outputs) {
    if (output.value("name", std::string{}) != "EMBEDDING") continue;
    if (output.value("data_type", std::string{}) != "TYPE_FP32")
      throw std::invalid_argument("EMBEDDING output must use TYPE_FP32");
    return true;
  }
  return false;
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

void InitializeEmbeddingContext(Instance& instance, const SchedulerConfig& config) {
  instance.embedding_context_tokens = config.ResolvedContextTokens();
  instance.embedding_batch_tokens = std::min(config.batch_tokens, instance.embedding_context_tokens);
  instance.embedding_vocab = llama_model_get_vocab(instance.model.get());
  instance.embedding_dimension = llama_model_n_embd_out(instance.model.get());
  if (instance.embedding_dimension <= 0)
    throw std::runtime_error("Model has no output embedding dimension");

  auto params = llama_context_default_params();
  params.n_ctx = static_cast<uint32_t>(instance.embedding_context_tokens);
  params.n_batch = static_cast<uint32_t>(instance.embedding_batch_tokens);
  params.n_ubatch = static_cast<uint32_t>(instance.embedding_batch_tokens);
  params.n_seq_max = 1;
  params.embeddings = true;
  params.pooling_type = LLAMA_POOLING_TYPE_LAST;
  instance.embedding_context.reset(llama_init_from_model(instance.model.get(), params));
  if (!instance.embedding_context) throw std::runtime_error("Could not create embedding context");
  if (llama_pooling_type(instance.embedding_context.get()) != LLAMA_POOLING_TYPE_LAST)
    throw std::runtime_error("Embedding context did not enable last-token pooling");
  if (llama_n_ctx(instance.embedding_context.get()) < params.n_ctx ||
      llama_n_batch(instance.embedding_context.get()) < params.n_batch)
    throw std::runtime_error("Embedding context does not provide the configured capacity");
  instance.embedding_batch.reset(llama_batch_ext_init(instance.embedding_context.get()));
  if (!instance.embedding_batch) throw std::runtime_error("Could not create embedding batch");
}

std::vector<llama_token> TokenizeForEmbedding(const Instance& instance,
                                             const std::string& text) {
  if (text.size() > static_cast<size_t>(INT32_MAX))
    throw std::invalid_argument("PROMPT is too large to tokenize");
  const auto text_size = static_cast<int32_t>(text.size());
  const int32_t required = llama_tokenize(instance.embedding_vocab, text.c_str(), text_size,
                                          nullptr, 0, true, true);
  const int64_t capacity = required < 0 ? -static_cast<int64_t>(required) : required;
  if (capacity > INT32_MAX) throw std::invalid_argument("PROMPT token count is too large");
  std::vector<llama_token> tokens(static_cast<size_t>(capacity));
  const int32_t token_count = llama_tokenize(instance.embedding_vocab, text.c_str(), text_size,
                                             tokens.data(), static_cast<int32_t>(tokens.size()),
                                             true, true);
  if (token_count < 0) throw std::invalid_argument("Could not tokenize PROMPT");
  tokens.resize(static_cast<size_t>(token_count));

  // Honor the GGUF tokenizer's special-token policy. The Qwen3 embedding
  // converter sets add_eos_token=true, so add_special above includes its EOS.
  return tokens;
}

std::vector<float> ComputeEmbedding(Instance& instance, const std::string& text) {
  auto tokens = TokenizeForEmbedding(instance, text);
  if (tokens.empty()) throw std::invalid_argument("PROMPT produced no tokens");
  if (tokens.size() > static_cast<size_t>(instance.embedding_context_tokens))
    throw std::invalid_argument("PROMPT exceeds the configured embedding context");

  llama_memory_clear(llama_get_memory(instance.embedding_context.get()), true);
  for (size_t offset = 0; offset < tokens.size();) {
    llama_batch_ext_clear(instance.embedding_batch.get());
    const size_t count = std::min(static_cast<size_t>(instance.embedding_batch_tokens),
                                  tokens.size() - offset);
    for (size_t i = 0; i < count; ++i) {
      const size_t token_index = offset + i;
      const int32_t index = llama_batch_ext_add_token(instance.embedding_batch.get(), 0,
                                                      tokens[token_index]);
      const llama_pos position = static_cast<llama_pos>(token_index);
      const bool last_token = token_index + 1 == tokens.size();
      if (index < 0 || !llama_batch_ext_set_pos(instance.embedding_batch.get(), index, &position) ||
          (last_token && !llama_batch_ext_set_output_embd(instance.embedding_batch.get(), index, true)))
        throw std::runtime_error("Could not populate embedding batch");
    }
    const int32_t result = llama_process(instance.embedding_context.get(),
                                         LLAMA_PROCESS_TYPE_DECODE,
                                         instance.embedding_batch.get());
    if (result != 0)
      throw std::runtime_error("llama_process failed for embedding with code " +
                               std::to_string(result));
    offset += count;
  }

  llama_synchronize(instance.embedding_context.get());
  const float* pooled = llama_get_embeddings_seq(instance.embedding_context.get(), 0);
  if (!pooled) throw std::runtime_error("llama.cpp returned no sequence embedding");
  std::vector<float> output(pooled, pooled + instance.embedding_dimension);
  double norm_squared = 0.0;
  for (const float value : output) {
    if (!std::isfinite(value)) throw std::runtime_error("Embedding contains a non-finite value");
    norm_squared += static_cast<double>(value) * value;
  }
  const double norm = std::sqrt(norm_squared);
  if (!std::isfinite(norm) || norm <= 1.0e-12)
    throw std::runtime_error("Embedding has an invalid norm");
  for (float& value : output) value = static_cast<float>(value / norm);
  return output;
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

void EnqueueEmbedding(Instance& instance, TRITONBACKEND_Request* request,
                      TRITONBACKEND_Response* response) {
  std::string prompt, error;
  if (!ReadTritonStringInput(request, "PROMPT", &prompt, &error))
    return SendFinal(request, response,
                     TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, error.c_str()));
  std::vector<float> embedding;
  {
    std::lock_guard<std::mutex> lock(instance.embedding_mutex);
    embedding = ComputeEmbedding(instance, prompt);
  }
  SendFinal(request, response, WriteTritonFp32Vector(response, "EMBEDDING", embedding));
}

void Enqueue(Instance& instance, TRITONBACKEND_Request* request, TRITONBACKEND_Response* response) {
  const bool want_embedding = IsOutputRequested(request, "EMBEDDING");
  const bool want_reply = IsOutputRequested(request, "REPLY");
  const bool want_metrics = IsOutputRequested(request, "METRICS");
  if (want_embedding && (want_reply || want_metrics))
    return SendFinal(request, response,
                     TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG,
                                           "EMBEDDING cannot be combined with REPLY or METRICS"));
  if (instance.embedding_task || want_embedding) {
    if (!want_embedding)
      return SendFinal(request, response,
                       TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG,
                                             "Embedding models require the EMBEDDING output"));
    if (!instance.embedding_context)
      return SendFinal(request, response,
                       TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG,
                                             "Model config must declare an FP32 EMBEDDING output"));
    return EnqueueEmbedding(instance, request, response);
  }
  if (!instance.scheduler)
    return SendFinal(request, response,
                     TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG,
                                           "This model is configured for embeddings only"));

  std::string prompt, error;
  if (!ReadTritonStringInput(request, "PROMPT", &prompt, &error))
    return SendFinal(request, response,
                     TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, error.c_str()));
  int32_t limit = 0;
  bool has_limit = false;
  float temperature = 0;
  TRITONSERVER_Error* input_error =
      ReadOptionalScalarInput(request, "MAX_TOKENS", &limit, &has_limit);
  if (!input_error) input_error = ReadOptionalScalarInput(request, "TEMPERATURE", &temperature);
  if (input_error) return SendFinal(request, response, input_error);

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
  instance.scheduler->Submit(prompt, has_limit ? std::optional<int>{limit} : std::nullopt,
                             temperature, std::move(callbacks));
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
    const bool embedding_task = IsEmbeddingTask(config);
    const bool embedding_output = DeclaresEmbeddingOutput(config);
    if (embedding_task && !embedding_output)
      throw std::invalid_argument("task=embed requires an FP32 EMBEDDING output");
    static std::once_flag init;
    std::call_once(init, llama_backend_init);
    if (!llama_supports_gpu_offload()) throw std::runtime_error("No GPU offload backend");
    const auto file = std::filesystem::path(path) / std::to_string(version) / "model.gguf";
    auto instance = std::make_unique<Instance>();
    instance->embedding_task = embedding_task;
    auto params = llama_model_default_params();
    params.n_gpu_layers = -1;
    instance->model.reset(llama_model_load_from_file(file.c_str(), params));
    if (!instance->model) throw std::runtime_error("Could not load " + file.string());
    if (embedding_output) InitializeEmbeddingContext(*instance, scheduler_config);
    if (!embedding_task)
      instance->scheduler = std::make_unique<Scheduler>(instance->model.get(), scheduler_config);
    instance->load_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::string message = embedding_task ? "libllama embedding model: last-token pooling, dimension=" +
                                               std::to_string(instance->embedding_dimension) +
                                               " context_tokens=" +
                                               std::to_string(instance->embedding_context_tokens)
                                         : "libllama scheduler";
    if (instance->scheduler) {
      const auto& c = instance->scheduler->config();
      message += ": max_active_sequences=" + std::to_string(c.max_active_sequences) +
                 " max_sequence_tokens=" + std::to_string(c.max_sequence_tokens) +
                 " context_tokens=" + std::to_string(instance->scheduler->context_tokens()) +
                 " max_queued_requests=" + std::to_string(c.max_queued_requests) +
                 " batch_tokens=" + std::to_string(c.batch_tokens);
    }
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
    } catch (const std::invalid_argument& e) {
      SendFinal(reqs[i], response, TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, e.what()));
    } catch (const std::exception& e) {
      SendFinal(reqs[i], response, TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, e.what()));
    }
  }
  return nullptr;
}
}
