#include <triton/core/tritonserver.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <string>
#include <vector>

namespace {
void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << message << '\n';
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
                            TRITONSERVER_MemoryType, int64_t, void*, void** buffer,
                            void** user, TRITONSERVER_MemoryType* type, int64_t* id) {
  *buffer = size ? std::malloc(size) : nullptr;
  *user = nullptr;
  *type = TRITONSERVER_MEMORY_CPU;
  *id = 0;
  return size && !*buffer
             ? TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL, "Allocation failed")
             : nullptr;
}

TRITONSERVER_Error* Free(TRITONSERVER_ResponseAllocator*, void* buffer, void*, size_t,
                        TRITONSERVER_MemoryType, int64_t) {
  std::free(buffer);
  return nullptr;
}

struct Completion {
  std::promise<TRITONSERVER_InferenceResponse*> response;
  std::promise<void> released;
  std::atomic<int> finals{0};
  std::atomic<int> releases{0};
};

void Respond(TRITONSERVER_InferenceResponse* response, uint32_t flags, void* user) {
  auto& completion = *static_cast<Completion*>(user);
  Require(flags & TRITONSERVER_RESPONSE_COMPLETE_FINAL, "Response was not final");
  Require(completion.finals.fetch_add(1) == 0, "Duplicate final response");
  completion.response.set_value(response);
}

void Release(TRITONSERVER_InferenceRequest* request, uint32_t flags, void* user) {
  auto& completion = *static_cast<Completion*>(user);
  Require(flags & TRITONSERVER_REQUEST_RELEASE_ALL, "Request was not fully released");
  Require(completion.releases.fetch_add(1) == 0, "Duplicate request release");
  Check(TRITONSERVER_InferenceRequestDelete(request));
  completion.released.set_value();
}

void Run(TRITONSERVER_Server* server, TRITONSERVER_ResponseAllocator* allocator,
         const char* model, const std::vector<std::string>& outputs, bool reject) {
  Completion completion;
  auto response_future = completion.response.get_future();
  auto release_future = completion.released.get_future();
  TRITONSERVER_InferenceRequest* request = nullptr;
  Check(TRITONSERVER_InferenceRequestNew(&request, server, model, -1));
  const int64_t shape[] = {1};
  const std::string prompt = "Hello";
  const uint32_t length = prompt.size();
  std::vector<char> input(sizeof(length) + length);
  std::memcpy(input.data(), &length, sizeof(length));
  std::memcpy(input.data() + sizeof(length), prompt.data(), length);
  Check(TRITONSERVER_InferenceRequestAddInput(request, "PROMPT", TRITONSERVER_TYPE_BYTES,
                                             shape, 1));
  Check(TRITONSERVER_InferenceRequestAppendInputData(
      request, "PROMPT", input.data(), input.size(), TRITONSERVER_MEMORY_CPU, 0));
  const int32_t limit = 2;
  Check(TRITONSERVER_InferenceRequestAddInput(request, "MAX_TOKENS", TRITONSERVER_TYPE_INT32,
                                             shape, 1));
  Check(TRITONSERVER_InferenceRequestAppendInputData(
      request, "MAX_TOKENS", &limit, sizeof(limit), TRITONSERVER_MEMORY_CPU, 0));
  for (const auto& output : outputs)
    Check(TRITONSERVER_InferenceRequestAddRequestedOutput(request, output.c_str()));
  Check(TRITONSERVER_InferenceRequestSetReleaseCallback(request, Release, &completion));
  Check(TRITONSERVER_InferenceRequestSetResponseCallback(
      request, allocator, nullptr, Respond, &completion));
  Check(TRITONSERVER_ServerInferAsync(server, request, nullptr));
  Require(response_future.wait_for(std::chrono::seconds(60)) == std::future_status::ready,
          "Response timed out");
  auto* response = response_future.get();
  Require(response != nullptr, "Missing response");
  auto* error = TRITONSERVER_InferenceResponseError(response);
  uint32_t count = 0;
  Check(TRITONSERVER_InferenceResponseOutputCount(response, &count));
  if (reject) {
    Require(error && TRITONSERVER_ErrorCode(error) == TRITONSERVER_ERROR_INVALID_ARG,
            "Mixed outputs must return INVALID_ARG, not success");
    Require(std::string(TRITONSERVER_ErrorMessage(error)).find("cannot be combined") !=
                std::string::npos,
            "Rejection did not come from the mixed-output guard");
    Require(count == 0, "Rejected request returned partial outputs");
  } else {
    Require(!error, error ? TRITONSERVER_ErrorMessage(error) : "");
    Require(count == outputs.size(), "Successful request omitted a requested output");
    for (uint32_t i = 0; i < count; ++i) {
      const char* name;
      TRITONSERVER_DataType type;
      const int64_t* output_shape;
      uint64_t dimensions;
      const void* data;
      size_t bytes;
      TRITONSERVER_MemoryType memory;
      int64_t memory_id;
      void* user;
      Check(TRITONSERVER_InferenceResponseOutput(response, i, &name, &type, &output_shape,
                                                &dimensions, &data, &bytes, &memory,
                                                &memory_id, &user));
      bool requested = false;
      for (const auto& output : outputs) requested |= output == name;
      Require(requested && bytes > 0, "Unexpected or empty output");
    }
  }
  Check(TRITONSERVER_InferenceResponseDelete(response));
  Require(release_future.wait_for(std::chrono::seconds(60)) == std::future_status::ready,
          "Request release timed out");
  Require(completion.finals == 1 && completion.releases == 1,
          "Expected exactly one final response and release");
  std::cout << (reject ? "REJECTED" : "OK");
  for (const auto& output : outputs) std::cout << ' ' << output;
  if (outputs.empty()) std::cout << " (all outputs by default)";
  std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  Require(argc == 4, "Usage: libllama_output_test MODEL_REPO BACKEND_DIR DUAL_MODEL_NAME");
  TRITONSERVER_ServerOptions* options = nullptr;
  Check(TRITONSERVER_ServerOptionsNew(&options));
  Check(TRITONSERVER_ServerOptionsSetModelRepositoryPath(options, argv[1]));
  Check(TRITONSERVER_ServerOptionsSetBackendDirectory(options, argv[2]));
  Check(TRITONSERVER_ServerOptionsSetModelControlMode(options, TRITONSERVER_MODEL_CONTROL_EXPLICIT));
  Check(TRITONSERVER_ServerOptionsSetStartupModel(options, argv[3]));
  Check(TRITONSERVER_ServerOptionsSetLogInfo(options, false));
  TRITONSERVER_Server* server = nullptr;
  Check(TRITONSERVER_ServerNew(&server, options));
  Check(TRITONSERVER_ServerOptionsDelete(options));
  bool ready = false;
  Check(TRITONSERVER_ServerModelIsReady(server, argv[3], -1, &ready));
  Require(ready, "Dual-output model was not ready");
  TRITONSERVER_ResponseAllocator* allocator = nullptr;
  Check(TRITONSERVER_ResponseAllocatorNew(&allocator, Allocate, Free, nullptr));

  Run(server, allocator, argv[3], {"EMBEDDING", "REPLY"}, true);
  Run(server, allocator, argv[3], {"EMBEDDING", "METRICS"}, true);
  Run(server, allocator, argv[3], {"EMBEDDING", "REPLY", "METRICS"}, true);
  Run(server, allocator, argv[3], {}, true);
  Run(server, allocator, argv[3], {"REPLY"}, false);
  Run(server, allocator, argv[3], {"EMBEDDING"}, false);
  Run(server, allocator, argv[3], {"METRICS"}, false);
  Run(server, allocator, argv[3], {"REPLY", "METRICS"}, false);
  Run(server, allocator, argv[3], {"EMBEDDING"}, false);
  Run(server, allocator, argv[3], {"REPLY"}, false);

  Check(TRITONSERVER_ServerDelete(server));
  Check(TRITONSERVER_ResponseAllocatorDelete(allocator));
  std::cout << "PASS 10 output-contract cases\n";
}
