#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace triton::backend::metal {

struct TokenizerLoadTiming {
  double file_read_ms = 0.0;
  double json_parse_ms = 0.0;
  double table_build_ms = 0.0;
  double total_ms = 0.0;
};

class BpeTokenizer {
 public:
  bool Load(
      const std::string& tokenizer_json_path, std::string* err,
      TokenizerLoadTiming* timing = nullptr);

  std::vector<int32_t> Encode(const std::string& text) const;
  std::string Decode(const std::vector<int32_t>& ids) const;
  std::string DecodeToken(int32_t id) const;

  bool HasToken(const std::string& token) const {
    return token_to_id_.find(token) != token_to_id_.end();
  }
  int32_t TokenId(const std::string& token) const {
    auto it = token_to_id_.find(token);
    return it != token_to_id_.end() ? it->second : -1;
  }

  int32_t bos_id() const { return bos_id_; }
  int32_t eos_id() const { return eos_id_; }
  int32_t im_start_id() const { return im_start_id_; }
  int32_t im_end_id() const { return im_end_id_; }
  size_t vocab_size() const { return id_to_token_.size(); }

 private:
  void InitByteMaps();
  std::vector<std::string> PreTokenize(const std::string& text) const;
  std::vector<std::string> Bpe(const std::string& token_bytes_encoded) const;

  std::unordered_map<std::string, int32_t> token_to_id_;
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<std::pair<std::string, int32_t>> special_tokens_;

  std::string byte_to_unicode_[256];
  std::unordered_map<std::string, uint8_t> unicode_to_byte_;

  int32_t bos_id_ = -1;
  int32_t eos_id_ = -1;
  int32_t im_start_id_ = -1;
  int32_t im_end_id_ = -1;
  int32_t max_digit_group_ = 1;
  // `[^\r\n\p{L}\p{N}]?\p{L}+`: any single non-letter may prefix a word, e.g. "<Document".
  bool any_letter_prefix_ = false;
};

}  // namespace triton::backend::metal
