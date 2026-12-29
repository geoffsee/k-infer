#pragma once

#include <cmath>
#include <cstddef>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace kinfer::rerank {

// Must match Qwen3Rerank.SUFFIX in runtime/src/openai/Qwen3Rerank.kt.
inline constexpr std::string_view kSuffix =
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
inline constexpr std::string_view kQueryTag = "\n<Query>: ";
inline constexpr std::string_view kDocumentTag = "\n<Document>: ";

// p(yes) = softmax([logit(no), logit(yes)])[yes].
inline float RelevanceScore(float yes_logit, float no_logit) {
  if (!std::isfinite(yes_logit) || !std::isfinite(no_logit))
    throw std::runtime_error("Rerank logits are not finite");
  const double difference = static_cast<double>(yes_logit) - static_cast<double>(no_logit);
  if (difference >= 0) return static_cast<float>(1.0 / (1.0 + std::exp(-difference)));
  const double odds = std::exp(difference);
  return static_cast<float>(odds / (1.0 + odds));
}

// Tokenizes a formatted Qwen3 rerank prompt. When it exceeds max_tokens, only the tail of the
// document is dropped, so the prefix, instruction, query, and assistant suffix survive.
template <typename Encode>
auto TokenizePrompt(const std::string& prompt, size_t max_tokens, Encode encode)
    -> decltype(encode(prompt)) {
  auto tokens = encode(prompt);
  if (tokens.empty()) throw std::invalid_argument("PROMPT produced no tokens");
  if (tokens.size() <= max_tokens) return tokens;

  const std::string_view text(prompt);
  if (!text.ends_with(kSuffix))
    throw std::invalid_argument("PROMPT exceeds the rerank context and has no Qwen3 rerank suffix");
  const size_t query = text.find(kQueryTag);
  const size_t document = query == std::string_view::npos ? query : text.find(kDocumentTag, query);
  if (document == std::string_view::npos)
    throw std::invalid_argument("PROMPT exceeds the rerank context and has no <Document> section");
  // A repeated tag could sit inside the query, so the real document boundary is unknown.
  if (text.find(kDocumentTag, document + kDocumentTag.size()) != std::string_view::npos)
    throw std::invalid_argument("PROMPT exceeds the rerank context and has an ambiguous <Document> section");

  const size_t body_end = prompt.size() - kSuffix.size();
  const size_t document_start = document + kDocumentTag.size();
  auto head = encode(prompt.substr(0, document_start));
  auto body = encode(prompt.substr(0, body_end));
  auto suffix = encode(std::string(kSuffix));
  if (head.size() + suffix.size() > max_tokens)
    throw std::invalid_argument("The rerank instruction and query exceed the configured context");

  // The final head token may merge with the document's first characters, so keep the body
  // prefix rather than splicing separately tokenized head and document tokens.
  body.resize(max_tokens - suffix.size());
  body.insert(body.end(), suffix.begin(), suffix.end());
  return body;
}

// Validates a model config's SCORE contract. Returns true for a rerank model.
inline bool ValidateScoreContract(const nlohmann::json& config, bool rerank_task) {
  bool has_score = false;
  bool has_other = false;
  auto outputs = config.find("output");
  if (outputs != config.end() && outputs->is_array()) {
    for (const auto& output : *outputs) {
      const auto name = output.value("name", std::string{});
      if (name == "EMBEDDING" || name == "REPLY" || name == "IMAGE") has_other = true;
      if (name != "SCORE") continue;
      has_score = true;
      if (output.value("data_type", std::string{}) != "TYPE_FP32")
        throw std::invalid_argument("SCORE output must use TYPE_FP32");
      auto dims = output.find("dims");
      if (dims == output.end() || !dims->is_array() || dims->size() != 1 ||
          !(dims->front() == 1 || dims->front() == "1"))
        throw std::invalid_argument("SCORE output must have dims [1]");
    }
  }
  if (has_score && has_other)
    throw std::invalid_argument("SCORE cannot be combined with EMBEDDING, REPLY, or IMAGE");
  if (rerank_task && !has_score)
    throw std::invalid_argument("task=rerank requires an FP32 SCORE output");
  if (has_score && !rerank_task)
    throw std::invalid_argument("SCORE output requires task=rerank");
  return rerank_task;
}

// Request-level guard mirroring ValidateScoreContract.
inline std::string ScoreRequestError(bool rerank_task, bool want_score, bool want_other) {
  if ((rerank_task || want_score) && want_other)
    return "SCORE cannot be combined with EMBEDDING, REPLY, or IMAGE";
  if (want_score && !rerank_task) return "SCORE output requires task=rerank";
  if (rerank_task && !want_score) return "Rerank models require the SCORE output";
  return {};
}

inline bool IsRerankTask(std::string_view lowercase_task) {
  return lowercase_task == "rerank" || lowercase_task == "reranker" || lowercase_task == "reranking";
}

}  // namespace kinfer::rerank
