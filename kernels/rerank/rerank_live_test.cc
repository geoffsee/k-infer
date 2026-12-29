// Live rerank check against embedded Triton with the Metal or libllama backend.
#include <triton/core/tritonserver.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void Check(TRITONSERVER_Error* error) {
  if (!error) return;
  const std::string message = TRITONSERVER_ErrorMessage(error);
  TRITONSERVER_ErrorDelete(error);
  Require(false, message);
}

TRITONSERVER_Error* Allocate(TRITONSERVER_ResponseAllocator*, const char*, size_t size,
                             TRITONSERVER_MemoryType, int64_t, void*, void** buffer, void** user,
                             TRITONSERVER_MemoryType* type, int64_t* id) {
  *buffer = size ? std::malloc(size) : nullptr;
  *user = nullptr;
  *type = TRITONSERVER_MEMORY_CPU;
  *id = 0;
  return nullptr;
}

TRITONSERVER_Error* Free(TRITONSERVER_ResponseAllocator*, void* buffer, void*, size_t,
                         TRITONSERVER_MemoryType, int64_t) {
  std::free(buffer);
  return nullptr;
}

struct Completion {
  std::promise<TRITONSERVER_InferenceResponse*> response;
  std::promise<void> released;
};

void Respond(TRITONSERVER_InferenceResponse* response, uint32_t, void* user) {
  static_cast<Completion*>(user)->response.set_value(response);
}

void Release(TRITONSERVER_InferenceRequest* request, uint32_t, void* user) {
  Check(TRITONSERVER_InferenceRequestDelete(request));
  static_cast<Completion*>(user)->released.set_value();
}

std::string Prompt(const std::string& query, const std::string& document) {
  return "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
         "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
         "<|im_start|>user\n<Instruct>: Given a web search query, retrieve relevant passages that "
         "answer the query\n<Query>: " +
         query + "\n<Document>: " + document +
         "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

TRITONSERVER_Server* Start(const std::string& repository, const char* backends, const std::string& model) {
  TRITONSERVER_ServerOptions* options = nullptr;
  Check(TRITONSERVER_ServerOptionsNew(&options));
  Check(TRITONSERVER_ServerOptionsSetModelRepositoryPath(options, repository.c_str()));
  Check(TRITONSERVER_ServerOptionsSetBackendDirectory(options, backends));
  Check(TRITONSERVER_ServerOptionsSetModelControlMode(options, TRITONSERVER_MODEL_CONTROL_EXPLICIT));
  Check(TRITONSERVER_ServerOptionsSetStrictReadiness(options, false));
  if (!model.empty()) Check(TRITONSERVER_ServerOptionsSetStartupModel(options, model.c_str()));
  Check(TRITONSERVER_ServerOptionsSetLogInfo(options, false));
  TRITONSERVER_Server* server = nullptr;
  Check(TRITONSERVER_ServerNew(&server, options));
  Check(TRITONSERVER_ServerOptionsDelete(options));
  return server;
}

float Score(TRITONSERVER_Server* server, TRITONSERVER_ResponseAllocator* allocator, const char* model,
            const std::string& prompt) {
  Completion completion;
  auto response_future = completion.response.get_future();
  auto release_future = completion.released.get_future();
  TRITONSERVER_InferenceRequest* request = nullptr;
  Check(TRITONSERVER_InferenceRequestNew(&request, server, model, -1));
  const int64_t shape[] = {1};
  const uint32_t length = static_cast<uint32_t>(prompt.size());
  std::vector<char> input(sizeof(length) + length);
  std::memcpy(input.data(), &length, sizeof(length));
  std::memcpy(input.data() + sizeof(length), prompt.data(), length);
  Check(TRITONSERVER_InferenceRequestAddInput(request, "PROMPT", TRITONSERVER_TYPE_BYTES, shape, 1));
  Check(TRITONSERVER_InferenceRequestAppendInputData(request, "PROMPT", input.data(), input.size(),
                                                     TRITONSERVER_MEMORY_CPU, 0));
  Check(TRITONSERVER_InferenceRequestAddRequestedOutput(request, "SCORE"));
  Check(TRITONSERVER_InferenceRequestSetReleaseCallback(request, Release, &completion));
  Check(TRITONSERVER_InferenceRequestSetResponseCallback(request, allocator, nullptr, Respond, &completion));
  Check(TRITONSERVER_ServerInferAsync(server, request, nullptr));
  Require(response_future.wait_for(std::chrono::seconds(180)) == std::future_status::ready, "timeout");
  auto* response = response_future.get();
  auto* error = TRITONSERVER_InferenceResponseError(response);
  Require(!error, error ? TRITONSERVER_ErrorMessage(error) : "");
  const char* name;
  TRITONSERVER_DataType type;
  const int64_t* output_shape;
  uint64_t dimensions;
  const void* data;
  size_t bytes;
  TRITONSERVER_MemoryType memory;
  int64_t memory_id;
  void* user;
  Check(TRITONSERVER_InferenceResponseOutput(response, 0, &name, &type, &output_shape, &dimensions,
                                             &data, &bytes, &memory, &memory_id, &user));
  Require(std::string(name) == "SCORE" && type == TRITONSERVER_TYPE_FP32 && dimensions == 1 &&
              output_shape[0] == 1 && bytes == sizeof(float),
          "SCORE must be FP32 [1]");
  float score = 0;
  std::memcpy(&score, data, sizeof(score));
  Check(TRITONSERVER_InferenceResponseDelete(response));
  Require(release_future.wait_for(std::chrono::seconds(60)) == std::future_status::ready, "release");
  return score;
}

std::string BackendOf(const fs::path& config) {
  std::ifstream in(config);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const auto key = text.find("backend");
  Require(key != std::string::npos, "config has no backend");
  const auto open = text.find('"', key);
  return text.substr(open + 1, text.find('"', open + 1) - open - 1);
}

// Mixed SCORE configs must fail before any weights are read.
void RequireMixedConfigsRejected(const char* backends, const std::string& backend) {
  const fs::path repository = fs::temp_directory_path() / ("k-infer-rerank-" + std::to_string(getpid()));
  for (const std::string other : {"EMBEDDING", "REPLY"}) {
    fs::create_directories(repository / other / "1");
    std::ofstream(repository / other / "config.pbtxt")
        << "name: \"" << other << "\"\nbackend: \"" << backend << "\"\nmax_batch_size: 0\n"
        << "input [ { name: \"PROMPT\" data_type: TYPE_STRING dims: [ 1 ] } ]\n"
        << "output [ { name: \"SCORE\" data_type: TYPE_FP32 dims: [ 1 ] }, { name: \"" << other
        << "\" data_type: " << (other == "REPLY" ? "TYPE_STRING" : "TYPE_FP32") << " dims: [ 1 ] } ]\n"
        << "instance_group [ { count: 1 kind: KIND_CPU } ]\n"
        << "parameters { key: \"task\" value: { string_value: \"rerank\" } }\n";
  }
  auto* server = Start(repository.string(), backends, "");
  for (const char* other : {"EMBEDDING", "REPLY"}) {
    auto* error = TRITONSERVER_ServerLoadModel(server, other);
    Require(error != nullptr, std::string("SCORE + ") + other + " was loaded");
    const std::string message = TRITONSERVER_ErrorMessage(error);
    TRITONSERVER_ErrorDelete(error);
    Require(message.find("cannot be combined") != std::string::npos, "Unexpected load error: " + message);
    std::cout << "REJECTED SCORE + " << other << '\n';
  }
  Check(TRITONSERVER_ServerDelete(server));
  fs::remove_all(repository);
}
}  // namespace

int main(int argc, char** argv) {
  Require(argc == 4, "Usage: rerank_live_test MODEL_REPO BACKEND_DIR MODEL_NAME");
  RequireMixedConfigsRejected(argv[2], BackendOf(fs::path(argv[1]) / argv[3] / "config.pbtxt"));

  auto* server = Start(argv[1], argv[2], argv[3]);
  bool ready = false;
  Check(TRITONSERVER_ServerModelIsReady(server, argv[3], -1, &ready));
  Require(ready, "Rerank model was not ready");
  TRITONSERVER_ResponseAllocator* allocator = nullptr;
  Check(TRITONSERVER_ResponseAllocatorNew(&allocator, Allocate, Free, nullptr));

  const std::string query = "What is the capital of China?";
  const std::string beijing = "The capital of China is Beijing.";
  const std::string gravity =
      "Gravity is a force that attracts two bodies towards each other. It gives weight to physical "
      "objects and is responsible for the movement of planets around the sun.";
  const float relevant = Score(server, allocator, argv[3], Prompt(query, beijing));
  const float irrelevant = Score(server, allocator, argv[3], Prompt(query, gravity));
  std::cout << "beijing=" << relevant << " gravity=" << irrelevant << '\n';
  Require(relevant > 0.9f && relevant <= 1.0f, "Beijing should score near 1");
  Require(irrelevant < 0.1f && irrelevant >= 0.0f, "gravity should score near 0");
  Require(Score(server, allocator, argv[3], Prompt(query, beijing)) == relevant, "score is not repeatable");

  Check(TRITONSERVER_ServerDelete(server));
  Check(TRITONSERVER_ResponseAllocatorDelete(allocator));
  std::cout << "PASS live rerank\n";
}
