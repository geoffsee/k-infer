#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "triton_io.h"

namespace {
using namespace kinfer::triton_io;
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
struct Engine {
  std::unique_ptr<llama_model, decltype(&llama_model_free)> model{
      nullptr, llama_model_free};
  std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr,
                                                            llama_free};
  std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{
      nullptr, llama_batch_ext_free};
  double load_ms = 0;
  explicit Engine(const std::filesystem::path& path) {
    auto start = Clock::now();
    static std::once_flag init;
    std::call_once(init, llama_backend_init);
    if (!llama_supports_gpu_offload())
      throw std::runtime_error("No GPU offload backend");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    model.reset(llama_model_load_from_file(path.c_str(), mp));
    if (!model) throw std::runtime_error("Could not load " + path.string());
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    ctx.reset(llama_init_from_model(model.get(), cp));
    if (!ctx) throw std::runtime_error("Could not create llama context");
    batch.reset(llama_batch_ext_init(ctx.get()));
    if (!batch) throw std::runtime_error("Could not create llama batch");
    load_ms = elapsed(start);
  }

  void decode(const llama_token* ids, int count, llama_pos start) {
    llama_batch_ext_clear(batch.get());
    for (int i = 0; i < count; ++i) {
      const int index = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
      const llama_pos position = start + i;
      if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &position))
        throw std::runtime_error("Could not populate llama batch");
    }
    if (!llama_batch_ext_set_output_logits(batch.get(), count - 1, true) ||
        llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0)
      throw std::runtime_error("Could not decode llama batch");
  }

  std::pair<std::string, std::string> generate(const std::string& prompt,
                                               int limit, float temp) {
    auto start = Clock::now();
    if (limit <= 0 || !std::isfinite(temp) || temp < 0)
      throw std::invalid_argument(
          "Expected positive MAX_TOKENS and finite nonnegative TEMPERATURE");
    if (prompt.size() > INT32_MAX)
      throw std::invalid_argument("Prompt is too large to tokenize");
    const auto* vocab = llama_model_get_vocab(model.get());
    std::vector<llama_token> ids(llama_n_ctx(ctx.get()));
    int n = llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(),
                           ids.size(), true, true);
    if (n <= 0 || size_t(n) + limit > ids.size())
      throw std::invalid_argument(
          "Prompt and MAX_TOKENS exceed context capacity");
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    auto sampler =
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>(
            llama_sampler_chain_init(llama_sampler_chain_default_params()),
            llama_sampler_free);
    if (temp > 0) {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temp));
      llama_sampler_chain_add(sampler.get(),
                              llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    } else {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    }
    auto prefill = Clock::now();
    for (int i = 0; i < n; i += 512)
      decode(ids.data() + i, std::min(512, n - i), i);
    llama_synchronize(ctx.get());
    const double prefill_ms = elapsed(prefill);
    auto token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
    const double ttft = elapsed(start);
    auto decode_start = Clock::now();
    std::string reply;
    int generated = 0, steps = 0;
    while (generated < limit && !llama_vocab_is_eog(vocab, token)) {
      char piece[256];
      int len =
          llama_token_to_piece(vocab, token, piece, sizeof(piece), 0, true);
      if (len < 0) {
        std::string large(-len, '\0');
        len = llama_token_to_piece(vocab, token, large.data(), large.size(), 0,
                                   true);
        if (len < 0) throw std::runtime_error("Token decoding failed");
        reply.append(large.data(), len);
      } else
        reply.append(piece, len);
      if (++generated == limit) break;
      decode(&token, 1, n + generated - 1);
      token = llama_sampler_sample(sampler.get(), ctx.get(), -1);
      ++steps;
    }
    double decode_ms = elapsed(decode_start);
    nlohmann::json metrics = {
        {"load", {{"engine_total_ms", load_ms}}},
        {"inference",
         {{"prompt_tokens", n},
          {"generated_tokens", generated},
          {"decode_steps", steps},
          {"ttft_ms", ttft},
          {"prefill_gpu_ms", prefill_ms},
          {"decode_ms", decode_ms},
          {"total_ms", elapsed(start)},
          {"input_tokens_per_sec", 1000 * n / prefill_ms},
          {"output_tokens_per_sec", steps ? 1000 * steps / decode_ms : 0}}}};
    return {reply, metrics.dump()};
  }
};

TRITONSERVER_Error* infer(Engine& engine, TRITONBACKEND_Request* req,
                          TRITONBACKEND_Response* resp) {
  std::string prompt, error;
  if (!ReadTritonStringInput(req, "PROMPT", &prompt, &error))
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, error.c_str());
  int limit = 128;
  float temperature = 0;
  RETURN_IF_ERR(ReadOptionalScalarInput(req, "MAX_TOKENS", &limit));
  RETURN_IF_ERR(ReadOptionalScalarInput(req, "TEMPERATURE", &temperature));
  auto [reply, metrics] = engine.generate(prompt, limit, temperature);
  if (IsOutputRequested(req, "REPLY"))
    RETURN_IF_ERR(WriteTritonBytesOutput(resp, "REPLY", reply));
  if (IsOutputRequested(req, "METRICS"))
    RETURN_IF_ERR(WriteTritonBytesOutput(resp, "METRICS", metrics));
  return nullptr;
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
  try {
    auto engine = std::make_unique<Engine>(
        std::filesystem::path(path) / std::to_string(version) / "model.gguf");
    RETURN_IF_ERR(TRITONBACKEND_ModelInstanceSetState(inst, engine.get()));
    engine.release();
    return nullptr;
  } catch (const std::exception& e) {
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, e.what());
  }
}
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceFinalize(
    TRITONBACKEND_ModelInstance* inst) {
  void* state;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceState(inst, &state));
  delete static_cast<Engine*>(state);
  return nullptr;
}
TRITONBACKEND_ISPEC TRITONSERVER_Error* TRITONBACKEND_ModelInstanceExecute(
    TRITONBACKEND_ModelInstance* inst, TRITONBACKEND_Request** reqs,
    uint32_t count) {
  void* state;
  RETURN_IF_ERR(TRITONBACKEND_ModelInstanceState(inst, &state));
  for (uint32_t i = 0; i < count; ++i) {
    TRITONBACKEND_Response* resp = nullptr;
    auto* err = TRITONBACKEND_ResponseNew(&resp, reqs[i]);
    if (!err) {
      try {
        err = infer(*static_cast<Engine*>(state), reqs[i], resp);
      } catch (const std::invalid_argument& e) {
        err = TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG, e.what());
      } catch (const std::exception& e) {
        err = TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, e.what());
      }
      TRITONSERVER_ErrorDelete(TRITONBACKEND_ResponseSend(
          resp, TRITONSERVER_RESPONSE_COMPLETE_FINAL, err));
    }
    TRITONSERVER_ErrorDelete(err);
    TRITONSERVER_ErrorDelete(TRITONBACKEND_RequestRelease(
        reqs[i], TRITONSERVER_REQUEST_RELEASE_ALL));
  }
  return nullptr;
}
}
