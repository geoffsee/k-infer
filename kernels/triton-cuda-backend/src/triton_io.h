#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "triton/core/tritonbackend.h"
#include "triton/core/tritonserver.h"

namespace kinfer::triton_io {

#define RETURN_IF_ERR(X)             \
  do {                               \
    TRITONSERVER_Error* err__ = (X); \
    if (err__ != nullptr) {          \
      return err__;                  \
    }                                \
  } while (false)

inline bool IsOutputRequested(TRITONBACKEND_Request* request,
                              const char* target_name) {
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

inline bool HostAccessible(TRITONSERVER_MemoryType type) {
  return type == TRITONSERVER_MEMORY_CPU ||
         type == TRITONSERVER_MEMORY_CPU_PINNED;
}

inline TRITONSERVER_Error* WriteTritonBytesOutput(
    TRITONBACKEND_Response* response, const char* output_name,
    const std::string& payload) {
  const int64_t out_shape[1] = {1};
  TRITONBACKEND_Output* output = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ResponseOutput(
      response, &output, output_name, TRITONSERVER_TYPE_BYTES, out_shape, 1));

  if (payload.size() > UINT32_MAX)
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL,
                                 "String output too large");
  uint32_t str_len = static_cast<uint32_t>(payload.size());
  uint64_t total_bytes = sizeof(uint32_t) + str_len;
  void* out_buffer = nullptr;
  TRITONSERVER_MemoryType out_mem_type = TRITONSERVER_MEMORY_CPU;
  int64_t out_mem_id = 0;
  RETURN_IF_ERR(TRITONBACKEND_OutputBuffer(output, &out_buffer, total_bytes,
                                           &out_mem_type, &out_mem_id));

  if (!HostAccessible(out_mem_type) || !out_buffer)
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL,
                                 "Expected host output buffer");
  std::memcpy(out_buffer, &str_len, sizeof(uint32_t));
  if (str_len > 0)
    std::memcpy(static_cast<uint8_t*>(out_buffer) + sizeof(uint32_t),
                payload.data(), str_len);
  return nullptr;
}

inline TRITONSERVER_Error* WriteTritonFp32Vector(
    TRITONBACKEND_Response* response, const char* output_name,
    const std::vector<float>& values) {
  const int64_t out_shape[1] = {static_cast<int64_t>(values.size())};
  TRITONBACKEND_Output* output = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_ResponseOutput(
      response, &output, output_name, TRITONSERVER_TYPE_FP32, out_shape, 1));

  uint64_t total_bytes = values.size() * sizeof(float);
  void* out_buffer = nullptr;
  TRITONSERVER_MemoryType out_mem_type = TRITONSERVER_MEMORY_CPU;
  int64_t out_mem_id = 0;
  RETURN_IF_ERR(TRITONBACKEND_OutputBuffer(output, &out_buffer, total_bytes,
                                           &out_mem_type, &out_mem_id));
  if (total_bytes && (!HostAccessible(out_mem_type) || !out_buffer))
    return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INTERNAL,
                                 "Expected host output buffer");
  if (total_bytes > 0) {
    std::memcpy(out_buffer, values.data(), total_bytes);
  }
  return nullptr;
}

inline TRITONSERVER_Error* InvalidInput(const char* name, const char* message) {
  return TRITONSERVER_ErrorNew(TRITONSERVER_ERROR_INVALID_ARG,
                               (std::string(name) + ": " + message).c_str());
}

// Triton may split one tensor across multiple host buffers.
inline TRITONSERVER_Error* ReadSingleValue(TRITONBACKEND_Request* request,
                                           const char* name,
                                           TRITONSERVER_DataType expected,
                                           std::vector<uint8_t>& bytes) {
  TRITONBACKEND_Input* input = nullptr;
  RETURN_IF_ERR(TRITONBACKEND_RequestInput(request, name, &input));
  TRITONSERVER_DataType dtype;
  const int64_t* shape = nullptr;
  uint32_t dims, count;
  uint64_t size;
  RETURN_IF_ERR(TRITONBACKEND_InputProperties(input, nullptr, &dtype, &shape,
                                              &dims, &size, &count));
  if (dtype != expected || dims != 1 || !shape || shape[0] != 1)
    return InvalidInput(name, "expected one element of the configured type");
  if (expected != TRITONSERVER_TYPE_BYTES && size != sizeof(uint32_t))
    return InvalidInput(name, "expected a 4-byte scalar");
  if (expected == TRITONSERVER_TYPE_BYTES &&
      (size < 4 || size - 4 > UINT32_MAX))
    return InvalidInput(name, "invalid BYTES tensor length");
  for (uint32_t i = 0; i < count; ++i) {
    const void* data = nullptr;
    uint64_t length = 0;
    TRITONSERVER_MemoryType type = TRITONSERVER_MEMORY_CPU;
    int64_t id = 0;
    RETURN_IF_ERR(
        TRITONBACKEND_InputBuffer(input, i, &data, &length, &type, &id));
    if (!length) continue;
    if (!HostAccessible(type) || !data || length > size - bytes.size())
      return InvalidInput(name, "invalid host input buffer");
    auto first = static_cast<const uint8_t*>(data);
    bytes.insert(bytes.end(), first, first + length);
  }
  return bytes.size() == size ? nullptr
                              : InvalidInput(name, "incomplete input");
}

inline bool ReadTritonStringInput(TRITONBACKEND_Request* request,
                                  const char* name, std::string* out,
                                  std::string* message) {
  std::vector<uint8_t> bytes;
  auto* error = ReadSingleValue(request, name, TRITONSERVER_TYPE_BYTES, bytes);
  if (error) {
    *message = TRITONSERVER_ErrorMessage(error);
    TRITONSERVER_ErrorDelete(error);
    return false;
  }
  uint32_t length;
  std::memcpy(&length, bytes.data(), sizeof(length));
  if (length != bytes.size() - sizeof(length)) {
    *message = "invalid length prefix";
    return false;
  }
  out->assign(reinterpret_cast<const char*>(bytes.data() + sizeof(length)),
              length);
  return true;
}

template <typename T>
TRITONSERVER_Error* ReadOptionalScalarInput(TRITONBACKEND_Request* request,
                                            const char* name, T* value,
                                            bool* present = nullptr) {
  static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, float>);
  if (present) *present = false;
  uint32_t count;
  RETURN_IF_ERR(TRITONBACKEND_RequestInputCount(request, &count));
  for (uint32_t i = 0; i < count; ++i) {
    const char* candidate;
    RETURN_IF_ERR(TRITONBACKEND_RequestInputName(request, i, &candidate));
    if (std::strcmp(candidate, name) != 0) continue;
    std::vector<uint8_t> bytes;
    auto dtype = std::is_same_v<T, float> ? TRITONSERVER_TYPE_FP32
                                          : TRITONSERVER_TYPE_INT32;
    RETURN_IF_ERR(ReadSingleValue(request, name, dtype, bytes));
    std::memcpy(value, bytes.data(), sizeof(T));
    if (present) *present = true;
    break;
  }
  return nullptr;
}

}  // namespace kinfer::triton_io
