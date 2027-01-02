#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "triton/core/tritonserver.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double ElapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

void CheckTriton(TRITONSERVER_Error* err, const char* step) {
  if (err != nullptr) {
    std::cerr << "Triton error at " << step << ": ["
              << TRITONSERVER_ErrorCodeString(err) << "] "
              << TRITONSERVER_ErrorMessage(err) << "\n";
    TRITONSERVER_ErrorDelete(err);
    std::exit(1);
  }
}

struct AllocContext {
  std::vector<std::vector<uint8_t>*> buffers;
};

TRITONSERVER_Error* ResponseAlloc(
    TRITONSERVER_ResponseAllocator*, const char*, size_t byte_size,
    TRITONSERVER_MemoryType, int64_t, void* userp, void** buffer,
    void** buffer_userp, TRITONSERVER_MemoryType* actual_memory_type,
    int64_t* actual_memory_type_id) {
  *actual_memory_type = TRITONSERVER_MEMORY_CPU;
  *actual_memory_type_id = 0;
  if (byte_size == 0) {
    *buffer = nullptr;
    *buffer_userp = nullptr;
    return nullptr;
  }
  auto* vec = new std::vector<uint8_t>(byte_size);
  auto* ctx = static_cast<AllocContext*>(userp);
  if (ctx) ctx->buffers.push_back(vec);
  *buffer = vec->data();
  *buffer_userp = vec;
  return nullptr;
}

TRITONSERVER_Error* ResponseRelease(
    TRITONSERVER_ResponseAllocator*, void*, void* buffer_userp, size_t,
    TRITONSERVER_MemoryType, int64_t) {
  delete static_cast<std::vector<uint8_t>*>(buffer_userp);
  return nullptr;
}

void RequestRelease(TRITONSERVER_InferenceRequest* request, const uint32_t flags, void*) {
  if ((flags & TRITONSERVER_REQUEST_RELEASE_ALL) != 0) {
    TRITONSERVER_ErrorDelete(TRITONSERVER_InferenceRequestDelete(request));
  }
}

void ResponseComplete(
    TRITONSERVER_InferenceResponse* response, const uint32_t, void* userp) {
  auto* prom = static_cast<std::promise<TRITONSERVER_InferenceResponse*>*>(userp);
  prom->set_value(response);
}

std::string UnpackTritonBytes(const void* base, size_t byte_size) {
  if (!base || byte_size < 4) return "";
  uint32_t len = 0;
  std::memcpy(&len, base, sizeof(uint32_t));
  if (4 + len > byte_size) len = static_cast<uint32_t>(byte_size - 4);
  return std::string(static_cast<const char*>(base) + 4, len);
}

struct InferResult {
  std::string reply;
  nlohmann::json metrics;
  double triton_e2e_ms = 0.0;
};

InferResult RunTritonInfer(
    TRITONSERVER_Server* server, TRITONSERVER_ResponseAllocator* allocator,
    const std::string& model_name, const std::string& prompt, int32_t max_tokens,
    float temperature) {
  auto t0 = Clock::now();

  TRITONSERVER_InferenceRequest* req = nullptr;
  CheckTriton(
      TRITONSERVER_InferenceRequestNew(&req, server, model_name.c_str(), -1),
      "InferenceRequestNew");
  CheckTriton(
      TRITONSERVER_InferenceRequestSetReleaseCallback(req, RequestRelease, nullptr),
      "SetReleaseCallback");

  std::vector<uint8_t> packed_prompt(4 + prompt.size());
  uint32_t plen = static_cast<uint32_t>(prompt.size());
  std::memcpy(packed_prompt.data(), &plen, 4);
  if (plen > 0) std::memcpy(packed_prompt.data() + 4, prompt.data(), plen);

  const int64_t shape[1] = {1};
  CheckTriton(
      TRITONSERVER_InferenceRequestAddInput(
          req, "PROMPT", TRITONSERVER_TYPE_BYTES, shape, 1),
      "AddInput(PROMPT)");
  CheckTriton(
      TRITONSERVER_InferenceRequestAppendInputData(
          req, "PROMPT", packed_prompt.data(), packed_prompt.size(),
          TRITONSERVER_MEMORY_CPU, 0),
      "AppendInputData(PROMPT)");

  CheckTriton(
      TRITONSERVER_InferenceRequestAddInput(
          req, "MAX_TOKENS", TRITONSERVER_TYPE_INT32, shape, 1),
      "AddInput(MAX_TOKENS)");
  CheckTriton(
      TRITONSERVER_InferenceRequestAppendInputData(
          req, "MAX_TOKENS", &max_tokens, sizeof(int32_t), TRITONSERVER_MEMORY_CPU, 0),
      "AppendInputData(MAX_TOKENS)");

  CheckTriton(
      TRITONSERVER_InferenceRequestAddInput(
          req, "TEMPERATURE", TRITONSERVER_TYPE_FP32, shape, 1),
      "AddInput(TEMPERATURE)");
  CheckTriton(
      TRITONSERVER_InferenceRequestAppendInputData(
          req, "TEMPERATURE", &temperature, sizeof(float), TRITONSERVER_MEMORY_CPU, 0),
      "AppendInputData(TEMPERATURE)");

  CheckTriton(
      TRITONSERVER_InferenceRequestAddRequestedOutput(req, "REPLY"),
      "AddRequestedOutput(REPLY)");
  CheckTriton(
      TRITONSERVER_InferenceRequestAddRequestedOutput(req, "METRICS"),
      "AddRequestedOutput(METRICS)");

  std::promise<TRITONSERVER_InferenceResponse*> resp_promise;
  auto resp_future = resp_promise.get_future();
  CheckTriton(
      TRITONSERVER_InferenceRequestSetResponseCallback(
          req, allocator, nullptr, ResponseComplete, &resp_promise),
      "SetResponseCallback");

  CheckTriton(TRITONSERVER_ServerInferAsync(server, req, nullptr), "ServerInferAsync");
  TRITONSERVER_InferenceResponse* resp = resp_future.get();
  auto t1 = Clock::now();

  CheckTriton(TRITONSERVER_InferenceResponseError(resp), "InferenceResponseError");

  InferResult res;
  res.triton_e2e_ms = ElapsedMs(t0, t1);

  uint32_t out_count = 0;
  CheckTriton(
      TRITONSERVER_InferenceResponseOutputCount(resp, &out_count),
      "InferenceResponseOutputCount");

  for (uint32_t i = 0; i < out_count; ++i) {
    const char* oname = nullptr;
    TRITONSERVER_DataType dtype;
    const int64_t* oshape = nullptr;
    uint64_t dims = 0;
    const void* base = nullptr;
    size_t byte_size = 0;
    TRITONSERVER_MemoryType mem_type;
    int64_t mem_id = 0;
    void* userp = nullptr;
    CheckTriton(
        TRITONSERVER_InferenceResponseOutput(
            resp, i, &oname, &dtype, &oshape, &dims, &base, &byte_size, &mem_type,
            &mem_id, &userp),
        "InferenceResponseOutput");
    std::string val = UnpackTritonBytes(base, byte_size);
    if (oname && std::strcmp(oname, "REPLY") == 0) {
      res.reply = val;
    } else if (oname && std::strcmp(oname, "METRICS") == 0) {
      res.metrics = nlohmann::json::parse(val);
    }
  }

  CheckTriton(TRITONSERVER_InferenceResponseDelete(resp), "InferenceResponseDelete");
  return res;
}

double Median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t mid = v.size() / 2;
  return (v.size() % 2 == 1) ? v[mid] : 0.5 * (v[mid - 1] + v[mid]);
}

std::string BuildSyntheticPrompt(int approx_words) {
  // Deterministic technical prose passage for controlled input token scaling
  static const char* kSentence =
      "Modern unified memory architectures allow the CPU and GPU to share physical DRAM "
      "without PCIe bus copies, making memory bandwidth and cache hierarchy the primary "
      "determinants of transformer prefill and autoregressive token generation latency. ";
  std::string out = "RAW:";
  while (static_cast<int>(out.size()) < approx_words * 5) {
    out += kSentence;
  }
  out += "\nSummarize the core architectural principle in one sentence:";
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_name = "model";
  std::string model_dir;
  std::string repo_dir =
      (std::getenv("TRITON_MODEL_REPOSITORY") != nullptr)
          ? std::string(std::getenv("TRITON_MODEL_REPOSITORY"))
          : std::string("./models");
  std::string backend_dir =
      std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/tritonserver/backends";
  int runs = 3;
  int decode_tokens = 64;
  int long_prompt_tokens = 0;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--model-name" && i + 1 < argc) {
      model_name = argv[++i];
    } else if (arg == "--model-dir" && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (arg == "--repo" && i + 1 < argc) {
      repo_dir = argv[++i];
    } else if (arg == "--backend-dir" && i + 1 < argc) {
      backend_dir = argv[++i];
    } else if (arg == "--runs" && i + 1 < argc) {
      runs = std::stoi(argv[++i]);
    } else if (arg == "--decode-tokens" && i + 1 < argc) {
      decode_tokens = std::stoi(argv[++i]);
    } else if (arg == "--long-prompt-tokens" && i + 1 < argc) {
      long_prompt_tokens = std::stoi(argv[++i]);
    }
  }

  fs::path temp_repo;
  if (!model_dir.empty()) {
    temp_repo = fs::temp_directory_path() /
                ("triton_metal_bench_" + std::to_string(::getpid()) + "_" + model_name);
    fs::create_directories(temp_repo / model_name / "1");
    std::ofstream pb(temp_repo / model_name / "config.pbtxt");
    pb << "name: \"" << model_name << "\"\n"
       << "backend: \"metal\"\n"
       << "max_batch_size: 0\n"
       << "input [\n"
       << "  { name: \"PROMPT\", data_type: TYPE_STRING, dims: [ 1 ] },\n"
       << "  { name: \"MAX_TOKENS\", data_type: TYPE_INT32, dims: [ 1 ], optional: true },\n"
       << "  { name: \"TEMPERATURE\", data_type: TYPE_FP32, dims: [ 1 ], optional: true }\n"
       << "]\n"
       << "output [\n"
       << "  { name: \"REPLY\", data_type: TYPE_STRING, dims: [ 1 ] },\n"
       << "  { name: \"METRICS\", data_type: TYPE_STRING, dims: [ 1 ] }\n"
       << "]\n"
       << "instance_group [ { count: 1, kind: KIND_CPU } ]\n"
       << "parameters: { key: \"model_dir\", value: { string_value: \"" << model_dir << "\" } }\n"
       << "parameters: { key: \"max_new_tokens\", value: { string_value: \"" << decode_tokens
       << "\" } }\n"
       << "parameters: { key: \"temperature\", value: { string_value: \"0.0\" } }\n";
    pb.close();
    repo_dir = temp_repo.string();
  }

  auto t_srv0 = Clock::now();
  TRITONSERVER_ServerOptions* opts = nullptr;
  CheckTriton(TRITONSERVER_ServerOptionsNew(&opts), "ServerOptionsNew");
  CheckTriton(
      TRITONSERVER_ServerOptionsSetModelRepositoryPath(opts, repo_dir.c_str()),
      "SetModelRepositoryPath");
  CheckTriton(
      TRITONSERVER_ServerOptionsSetBackendDirectory(opts, backend_dir.c_str()),
      "SetBackendDirectory");
  CheckTriton(TRITONSERVER_ServerOptionsSetLogWarn(opts, true), "SetLogWarn");
  CheckTriton(TRITONSERVER_ServerOptionsSetLogError(opts, true), "SetLogError");

  TRITONSERVER_Server* server = nullptr;
  CheckTriton(TRITONSERVER_ServerNew(&server, opts), "ServerNew");
  CheckTriton(TRITONSERVER_ServerOptionsDelete(opts), "ServerOptionsDelete");

  bool ready = false;
  CheckTriton(TRITONSERVER_ServerModelIsReady(server, model_name.c_str(), -1, &ready), "ModelIsReady");
  auto t_srv1 = Clock::now();
  double triton_server_new_ms = ElapsedMs(t_srv0, t_srv1);

  if (!ready) {
    std::cerr << "Model " << model_name << " is not ready!\n";
    return 1;
  }

  TRITONSERVER_ResponseAllocator* allocator = nullptr;
  CheckTriton(
      TRITONSERVER_ResponseAllocatorNew(&allocator, ResponseAlloc, ResponseRelease, nullptr),
      "ResponseAllocatorNew");

  // 1. Sanity & warm-up chat check
  InferResult sanity = RunTritonInfer(
      server, allocator, model_name,
      "What is the capital of France? Answer in one short sentence.", 32, 0.0f);

  // 2. Benchmark across 3 prompt scales: Short (~32 tok), Medium (~128 tok), Long (~512 tok)
  struct CaseSpec {
    std::string label;
    std::string prompt;
  };
  std::vector<CaseSpec> cases = {
      {"chat_short", "Explain why Apple Silicon unified memory helps local LLM inference in two sentences."},
      {"prefill_128", BuildSyntheticPrompt(105)},
      {"prefill_512", BuildSyntheticPrompt(455)},
  };
  if (long_prompt_tokens > 0) {
    // Exercises contexts past the old 4096-token attention ceiling.
    cases.push_back({"prefill_" + std::to_string(long_prompt_tokens),
                     BuildSyntheticPrompt(long_prompt_tokens - 64)});
  }

  nlohmann::json report;
  report["model_name"] = model_name;
  report["model_dir"] = model_dir.empty() ? (repo_dir + "/" + model_name + "/1") : model_dir;
  report["triton_server_new_ms"] = triton_server_new_ms;
  report["load"] = sanity.metrics["load"];
  report["model_config"] = sanity.metrics["model_config"];
  report["device"] = sanity.metrics["device"];
  report["sanity_reply"] = sanity.reply;
  report["benchmarks"] = nlohmann::json::array();

  for (const auto& c : cases) {
    // Also measure 1-token E2E Triton C API TTFT
    std::vector<double> e2e_ttft_ms;
    for (int r = 0; r < runs; ++r) {
      InferResult r1 = RunTritonInfer(server, allocator, model_name, c.prompt, 1, 0.0f);
      e2e_ttft_ms.push_back(r1.triton_e2e_ms);
    }

    std::vector<double> prefill_ms, engine_ttft_ms, decode_ms, in_tps, out_tps, e2e_total_ms;
    int prompt_toks = 0;
    int gen_toks = 0;
    int decode_steps = 0;

    for (int r = 0; r < runs; ++r) {
      InferResult rn =
          RunTritonInfer(server, allocator, model_name, c.prompt, decode_tokens, 0.0f);
      const auto& inf = rn.metrics["inference"];
      prompt_toks = inf["prompt_tokens"].get<int>();
      gen_toks = inf["generated_tokens"].get<int>();
      decode_steps = inf["decode_steps"].get<int>();
      prefill_ms.push_back(inf["prefill_gpu_ms"].get<double>());
      engine_ttft_ms.push_back(inf["ttft_ms"].get<double>());
      decode_ms.push_back(inf["decode_ms"].get<double>());
      in_tps.push_back(inf["input_tokens_per_sec"].get<double>());
      out_tps.push_back(inf["output_tokens_per_sec"].get<double>());
      e2e_total_ms.push_back(rn.triton_e2e_ms);
    }

    report["benchmarks"].push_back({
        {"case", c.label},
        {"prompt_tokens", prompt_toks},
        {"generated_tokens", gen_toks},
        {"decode_steps", decode_steps},
        {"prefill_gpu_ms_median", Median(prefill_ms)},
        {"engine_ttft_ms_median", Median(engine_ttft_ms)},
        {"triton_e2e_ttft_ms_median", Median(e2e_ttft_ms)},
        {"decode_ms_median", Median(decode_ms)},
        {"input_tok_per_sec_median", Median(in_tps)},
        {"output_tok_per_sec_median", Median(out_tps)},
        {"triton_e2e_total_ms_median", Median(e2e_total_ms)},
    });
  }

  std::cout << report.dump(2) << "\n";

  CheckTriton(TRITONSERVER_ResponseAllocatorDelete(allocator), "AllocatorDelete");
  CheckTriton(TRITONSERVER_ServerDelete(server), "ServerDelete");

  if (!temp_repo.empty()) {
    std::error_code ec;
    fs::remove_all(temp_repo, ec);
  }
  return 0;
}
