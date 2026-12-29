#include "bpe_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>

namespace triton::backend::metal {

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string CodepointToUtf8(uint32_t cp) {
  std::string out;
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

std::vector<std::string> SplitUtf8Codepoints(const std::string& s) {
  std::vector<std::string> chars;
  chars.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    uint8_t c = static_cast<uint8_t>(s[i]);
    size_t len = 1;
    if ((c & 0x80) == 0) {
      len = 1;
    } else if ((c & 0xE0) == 0xC0) {
      len = 2;
    } else if ((c & 0xF0) == 0xE0) {
      len = 3;
    } else if ((c & 0xF8) == 0xF0) {
      len = 4;
    }
    if (i + len > s.size()) {
      len = s.size() - i;
    }
    chars.push_back(s.substr(i, len));
    i += len;
  }
  return chars;
}

}  // namespace

void BpeTokenizer::InitByteMaps() {
  unicode_to_byte_.clear();
  bool direct[256] = {false};
  for (int b = 33; b <= 126; ++b) direct[b] = true;
  for (int b = 161; b <= 172; ++b) direct[b] = true;
  for (int b = 174; b <= 255; ++b) direct[b] = true;

  uint32_t extra = 0;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
    std::string u8 = CodepointToUtf8(cp);
    byte_to_unicode_[b] = u8;
    unicode_to_byte_[u8] = static_cast<uint8_t>(b);
  }
}

bool BpeTokenizer::Load(
    const std::string& tokenizer_json_path, std::string* err,
    TokenizerLoadTiming* timing) {
  auto t0 = Clock::now();
  InitByteMaps();

  std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
  if (!ifs.good()) {
    if (err) *err = "Unable to open tokenizer.json at " + tokenizer_json_path;
    return false;
  }
  std::streamsize sz = ifs.tellg();
  if (sz <= 0) {
    if (err) *err = "Empty tokenizer.json at " + tokenizer_json_path;
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  std::string raw(static_cast<size_t>(sz), '\0');
  if (!ifs.read(raw.data(), sz)) {
    if (err) *err = "Failed reading tokenizer.json at " + tokenizer_json_path;
    return false;
  }
  auto t1 = Clock::now();

  nlohmann::json root;
  try {
    root = nlohmann::json::parse(raw.begin(), raw.end());
  } catch (const std::exception& ex) {
    if (err) *err = std::string("Failed parsing tokenizer.json: ") + ex.what();
    return false;
  }
  raw.clear();
  raw.shrink_to_fit();
  auto t2 = Clock::now();

  if (!root.contains("model") || !root["model"].contains("vocab")) {
    if (err) *err = "tokenizer.json missing model.vocab";
    return false;
  }

  max_digit_group_ = 1;
  any_letter_prefix_ = false;
  if (root.contains("pre_tokenizer")) {
    std::string pt_dump = root["pre_tokenizer"].dump();
    any_letter_prefix_ =
        pt_dump.find(R"([^\\r\\n\\p{L}\\p{N}]?\\p{L}+)") != std::string::npos;
    if (pt_dump.find("{1,3}") != std::string::npos) {
      max_digit_group_ = 3;
    }
  }

  const auto& vocab = root["model"]["vocab"];
  int32_t max_id = -1;
  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    int32_t id = it.value().get<int32_t>();
    if (id > max_id) max_id = id;
  }

  if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
    for (const auto& item : root["added_tokens"]) {
      int32_t id = item.value("id", -1);
      if (id > max_id) max_id = id;
    }
  }

  if (max_id < 0) {
    if (err) *err = "Empty vocabulary in tokenizer.json";
    return false;
  }

  id_to_token_.assign(static_cast<size_t>(max_id + 1), "");
  token_to_id_.clear();
  token_to_id_.reserve(static_cast<size_t>(max_id + 1));

  for (auto it = vocab.begin(); it != vocab.end(); ++it) {
    int32_t id = it.value().get<int32_t>();
    token_to_id_[it.key()] = id;
    id_to_token_[static_cast<size_t>(id)] = it.key();
  }

  special_tokens_.clear();
  bos_id_ = -1;
  eos_id_ = -1;
  im_start_id_ = -1;
  im_end_id_ = -1;

  if (root.contains("added_tokens") && root["added_tokens"].is_array()) {
    for (const auto& item : root["added_tokens"]) {
      int32_t id = item.value("id", -1);
      std::string content = item.value("content", "");
      bool special = item.value("special", false);
      if (id >= 0 && !content.empty()) {
        token_to_id_[content] = id;
        id_to_token_[static_cast<size_t>(id)] = content;
        // Include all added_tokens (e.g. Qwen3 <think> / </think> as well as
        // special=true ChatML / Llama-3 header tags) for exact tag matching.
        special_tokens_.emplace_back(content, id);
        if (special) {
          if (content == "<|im_start|>") {
            im_start_id_ = id;
            if (bos_id_ < 0) bos_id_ = id;
          } else if (content == "<|begin_of_text|>" || content == "<s>") {
            bos_id_ = id;
          } else if (content == "<|im_end|>") {
            im_end_id_ = id;
            eos_id_ = id;
          } else if (content == "<|eot_id|>") {
            im_end_id_ = id;
            if (eos_id_ < 0) eos_id_ = id;
          } else if ((content == "<|end_of_text|>" || content == "<|endoftext|>" ||
                      content == "</s>") &&
                     eos_id_ < 0) {
            eos_id_ = id;
          }
        }
      }
    }
  }

  std::sort(
      special_tokens_.begin(), special_tokens_.end(),
      [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

  merge_ranks_.clear();
  if (root["model"].contains("merges") && root["model"]["merges"].is_array()) {
    const auto& merges = root["model"]["merges"];
    merge_ranks_.reserve(merges.size());
    int32_t rank = 0;
    for (const auto& m : merges) {
      std::string key;
      if (m.is_string()) {
        key = m.get<std::string>();
      } else if (m.is_array() && m.size() == 2) {
        key = m[0].get<std::string>() + " " + m[1].get<std::string>();
      }
      if (!key.empty()) {
        merge_ranks_[key] = rank++;
      }
    }
  }
  auto t3 = Clock::now();

  if (timing) {
    timing->file_read_ms = ElapsedMs(t0, t1);
    timing->json_parse_ms = ElapsedMs(t1, t2);
    timing->table_build_ms = ElapsedMs(t2, t3);
    timing->total_ms = ElapsedMs(t0, t3);
  }
  return true;
}

std::vector<std::string> BpeTokenizer::PreTokenize(const std::string& text) const {
  std::vector<std::string> chunks;
  size_t i = 0;
  const size_t n = text.size();

  auto is_ascii_letter = [](unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  auto is_ascii_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
  auto is_newline = [](unsigned char c) { return c == '\n' || c == '\r'; };
  auto is_space = [](unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  };

  while (i < n) {
    unsigned char c = static_cast<unsigned char>(text[i]);

    // Contractions: 's, 't, 're, 've, 'm, 'll, 'd
    if (c == '\'' && i + 1 < n) {
      unsigned char next = static_cast<unsigned char>(std::tolower(text[i + 1]));
      if (next == 's' || next == 't' || next == 'm' || next == 'd') {
        chunks.push_back(text.substr(i, 2));
        i += 2;
        continue;
      }
      if (i + 2 < n) {
        unsigned char next2 = static_cast<unsigned char>(std::tolower(text[i + 2]));
        if ((next == 'r' && next2 == 'e') || (next == 'v' && next2 == 'e') ||
            (next == 'l' && next2 == 'l')) {
          chunks.push_back(text.substr(i, 3));
          i += 3;
          continue;
        }
      }
    }

    if (any_letter_prefix_ && c < 128 && !is_newline(c) && !is_ascii_letter(c) &&
        !is_ascii_digit(c) && i + 1 < n) {
      unsigned char next = static_cast<unsigned char>(text[i + 1]);
      if (is_ascii_letter(next) || next >= 128) {
        size_t start = i;
        i += 1;
        while (i < n) {
          unsigned char ch = static_cast<unsigned char>(text[i]);
          if (!is_ascii_letter(ch) && ch < 128) break;
          ++i;
        }
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
    }

    // Optional single space followed by letters (or non-ASCII UTF-8 letters)
    if (c == ' ' && i + 1 < n) {
      unsigned char next = static_cast<unsigned char>(text[i + 1]);
      if (is_ascii_letter(next) || next >= 128) {
        size_t start = i;
        i += 1;
        while (i < n) {
          unsigned char ch = static_cast<unsigned char>(text[i]);
          if (is_ascii_letter(ch) || ch >= 128) {
            ++i;
          } else {
            break;
          }
        }
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
      if (!is_space(next) && !is_ascii_digit(next)) {
        size_t start = i;
        i += 1;
        while (i < n) {
          unsigned char ch = static_cast<unsigned char>(text[i]);
          if (!is_space(ch) && !is_ascii_letter(ch) && !is_ascii_digit(ch) && ch < 128) {
            ++i;
          } else {
            break;
          }
        }
        while (i < n && is_newline(static_cast<unsigned char>(text[i]))) ++i;
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
    }

    // Digits (1 or up to max_digit_group_, e.g. 3 for Llama-3)
    if (is_ascii_digit(c)) {
      size_t start = i;
      int count = 0;
      while (i < n && is_ascii_digit(static_cast<unsigned char>(text[i])) &&
             count < max_digit_group_) {
        ++i;
        ++count;
      }
      chunks.push_back(text.substr(start, i - start));
      continue;
    }

    // Letters / UTF-8 sequence
    if (is_ascii_letter(c) || c >= 128) {
      size_t start = i;
      while (i < n) {
        unsigned char ch = static_cast<unsigned char>(text[i]);
        if (is_ascii_letter(ch) || ch >= 128) {
          ++i;
        } else {
          break;
        }
      }
      chunks.push_back(text.substr(start, i - start));
      continue;
    }

    // Whitespace / newlines
    if (is_space(c)) {
      size_t start = i;
      if (is_newline(c)) {
        while (i < n && is_newline(static_cast<unsigned char>(text[i]))) ++i;
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
      while (i < n && text[i] == ' ') ++i;
      if (i < n && is_newline(static_cast<unsigned char>(text[i]))) {
        while (i < n && is_newline(static_cast<unsigned char>(text[i]))) ++i;
        chunks.push_back(text.substr(start, i - start));
        continue;
      }
      if (i < n && !is_space(static_cast<unsigned char>(text[i])) && (i - start) > 1 &&
          !is_ascii_digit(static_cast<unsigned char>(text[i]))) {
        chunks.push_back(text.substr(start, (i - start) - 1));
        i -= 1;
      } else {
        chunks.push_back(text.substr(start, i - start));
      }
      continue;
    }

    // Punctuation run (+ optional trailing newlines per GPT-4/Llama-3/Qwen regex)
    size_t start = i;
    while (i < n) {
      unsigned char ch = static_cast<unsigned char>(text[i]);
      if (!is_space(ch) && !is_ascii_letter(ch) && !is_ascii_digit(ch) && ch < 128) {
        ++i;
      } else {
        break;
      }
    }
    while (i < n && is_newline(static_cast<unsigned char>(text[i]))) ++i;
    chunks.push_back(text.substr(start, i - start));
  }

  return chunks;
}

std::vector<std::string> BpeTokenizer::Bpe(const std::string& token_bytes_encoded) const {
  std::vector<std::string> word = SplitUtf8Codepoints(token_bytes_encoded);
  if (word.size() <= 1) return word;

  while (word.size() > 1) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    size_t best_idx = std::numeric_limits<size_t>::max();

    for (size_t i = 0; i + 1 < word.size(); ++i) {
      std::string pair_key = word[i] + " " + word[i + 1];
      auto it = merge_ranks_.find(pair_key);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }

    if (best_idx == std::numeric_limits<size_t>::max()) {
      break;
    }

    std::string first = word[best_idx];
    std::string second = word[best_idx + 1];
    std::vector<std::string> next_word;
    next_word.reserve(word.size() - 1);
    size_t i = 0;
    while (i < word.size()) {
      if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
        next_word.push_back(first + second);
        i += 2;
      } else {
        next_word.push_back(word[i]);
        i += 1;
      }
    }
    word = std::move(next_word);
  }

  return word;
}

std::vector<int32_t> BpeTokenizer::Encode(const std::string& text) const {
  std::vector<int32_t> ids;
  size_t pos = 0;

  // Pre-filter special tokens that actually appear in `text` so models with
  // hundreds of reserved special tokens don't rescan all of them per segment.
  std::vector<std::pair<std::string, int32_t>> active_specials;
  for (const auto& sp : special_tokens_) {
    if (text.find(sp.first) != std::string::npos) {
      active_specials.push_back(sp);
    }
  }

  auto encode_segment = [&](const std::string& seg) {
    if (seg.empty()) return;
    for (const std::string& chunk : PreTokenize(seg)) {
      std::string byte_encoded;
      byte_encoded.reserve(chunk.size() * 2);
      for (unsigned char b : chunk) {
        byte_encoded += byte_to_unicode_[b];
      }
      for (const std::string& piece : Bpe(byte_encoded)) {
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
          ids.push_back(it->second);
        }
      }
    }
  };

  if (active_specials.empty()) {
    encode_segment(text);
    return ids;
  }

  while (pos < text.size()) {
    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    int32_t best_id = -1;

    for (const auto& sp : active_specials) {
      size_t found = text.find(sp.first, pos);
      if (found != std::string::npos) {
        if (best_pos == std::string::npos || found < best_pos ||
            (found == best_pos && sp.first.size() > best_len)) {
          best_pos = found;
          best_len = sp.first.size();
          best_id = sp.second;
        }
      }
    }

    if (best_pos == std::string::npos) {
      encode_segment(text.substr(pos));
      break;
    }

    if (best_pos > pos) {
      encode_segment(text.substr(pos, best_pos - pos));
    }
    ids.push_back(best_id);
    pos = best_pos + best_len;
  }

  return ids;
}

std::string BpeTokenizer::DecodeToken(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
  const std::string& tok = id_to_token_[static_cast<size_t>(id)];
  for (const auto& sp : special_tokens_) {
    if (sp.second == id) {
      return "";
    }
  }

  std::string out;
  for (const std::string& cp : SplitUtf8Codepoints(tok)) {
    auto it = unicode_to_byte_.find(cp);
    if (it != unicode_to_byte_.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out += cp;
    }
  }
  return out;
}

std::string BpeTokenizer::Decode(const std::vector<int32_t>& ids) const {
  std::string out;
  for (int32_t id : ids) {
    out += DecodeToken(id);
  }
  return out;
}

}  // namespace triton::backend::metal
