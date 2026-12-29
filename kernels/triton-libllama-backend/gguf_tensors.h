#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace kinfer::libllama {

// Reads only the GGUF header to report whether a tensor is present. libllama does not expose
// tensor names, and the backend links libllama alone, so this avoids a ggml-base dependency.
class GgufHeader {
 public:
  explicit GgufHeader(const std::filesystem::path& file)
      : in_(file, std::ios::binary), size_(std::filesystem::file_size(file)) {
    if (!in_) throw std::runtime_error("Could not open " + file.string());
  }

  bool HasTensor(const std::string& wanted) {
    char magic[4];
    Read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::invalid_argument("model.gguf is not a GGUF file");
    const auto version = Value<uint32_t>();
    if (version < 2 || version > 3) throw std::invalid_argument("Unsupported GGUF version");
    const auto tensors = Value<uint64_t>();
    const auto entries = Value<uint64_t>();
    for (uint64_t i = 0; i < entries; ++i) {
      Skip(Value<uint64_t>());
      SkipValue(Value<uint32_t>(), 0);
    }
    for (uint64_t i = 0; i < tensors; ++i) {
      const auto length = Value<uint64_t>();
      if (length == wanted.size()) {
        std::string name(length, '\0');
        Read(name.data(), length);
        if (name == wanted) return true;
      } else {
        Skip(length);
      }
      const auto dims = Value<uint32_t>();
      Skip(uint64_t{dims} * 8 + 4 + 8);  // dimensions, type, offset
    }
    return false;
  }

 private:
  void Read(char* out, uint64_t bytes) {
    if (bytes > size_ - offset_ || !in_.read(out, static_cast<std::streamsize>(bytes)))
      throw std::invalid_argument("Truncated GGUF header");
    offset_ += bytes;
  }

  template <typename T>
  T Value() {
    T value{};
    Read(reinterpret_cast<char*>(&value), sizeof(T));
    return value;
  }

  void Skip(uint64_t bytes) {
    if (bytes > size_ - offset_) throw std::invalid_argument("Truncated GGUF header");
    in_.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
    offset_ += bytes;
  }

  static uint64_t ScalarSize(uint32_t type) {
    switch (type) {
      case 0: case 1: case 7: return 1;
      case 2: case 3: return 2;
      case 4: case 5: case 6: return 4;
      case 10: case 11: case 12: return 8;
      default: return 0;
    }
  }

  void SkipValue(uint32_t type, int depth) {
    if (const auto scalar = ScalarSize(type)) return Skip(scalar);
    if (type == 8) return Skip(Value<uint64_t>());
    if (type != 9 || depth > 4) throw std::invalid_argument("Invalid GGUF metadata type");
    const auto element = Value<uint32_t>();
    const auto count = Value<uint64_t>();
    if (const auto scalar = ScalarSize(element)) {
      if (count > size_ / scalar) throw std::invalid_argument("Truncated GGUF header");
      return Skip(count * scalar);
    }
    for (uint64_t i = 0; i < count; ++i) SkipValue(element, depth + 1);
  }

  std::ifstream in_;
  uint64_t size_;
  uint64_t offset_ = 0;
};

}  // namespace kinfer::libllama
