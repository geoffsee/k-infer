// Unit tests for the rerank helpers shared by the Metal and libllama backends.
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "../triton-libllama-backend/gguf_tensors.h"
#include "../triton-metal-backend/src/bpe_tokenizer.h"
#include "rerank.h"

namespace {
using kinfer::rerank::IsRerankTask;
using kinfer::rerank::RelevanceScore;
using kinfer::rerank::ScoreRequestError;
using kinfer::rerank::TokenizePrompt;
using kinfer::rerank::ValidateScoreContract;

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

template <typename F>
void RequireThrows(F action, const std::string& fragment) {
  try {
    action();
  } catch (const std::exception& error) {
    Require(std::string(error.what()).find(fragment) != std::string::npos,
            std::string("Unexpected error: ") + error.what());
    return;
  }
  Require(false, "Expected error containing: " + fragment);
}

std::string Prompt(const std::string& document) {
  return "<|im_start|>system\nJudge<|im_end|>\n<|im_start|>user\n<Instruct>: find\n"
         "<Query>: What is the capital of China?\n<Document>: " +
         document + std::string(kinfer::rerank::kSuffix);
}

std::vector<int> Bytes(const std::string& text) {
  return std::vector<int>(text.begin(), text.end());
}

nlohmann::json Config(std::initializer_list<const char*> names, const char* type = "TYPE_FP32",
                      nlohmann::json dims = nlohmann::json::array({"1"})) {
  nlohmann::json outputs = nlohmann::json::array();
  for (const char* name : names)
    outputs.push_back({{"name", name}, {"data_type", type}, {"dims", dims}});
  return {{"output", outputs}};
}

void WriteGguf(const std::filesystem::path& path, const std::string& tensor) {
  std::ofstream out(path, std::ios::binary);
  auto put = [&](auto value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
  auto text = [&](const std::string& value) {
    put(static_cast<uint64_t>(value.size()));
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
  };
  out.write("GGUF", 4);
  put(uint32_t{3});
  put(uint64_t{2});
  put(uint64_t{2});
  text("general.architecture");
  put(uint32_t{8});
  text("qwen3");
  text("qwen3.classifier.output_labels");
  put(uint32_t{9});
  put(uint32_t{8});
  put(uint64_t{2});
  text("yes");
  text("no");
  for (const std::string& name : {std::string("token_embd.weight"), tensor}) {
    text(name);
    put(uint32_t{2});
    put(uint64_t{4});
    put(uint64_t{2});
    put(uint32_t{0});
    put(uint64_t{0});
  }
}
// Qwen's pre-tokenizer keeps "<Document" together; splitting it shifts rerank scores.
void CheckQwenPreTokenizer() {
  const auto path = std::filesystem::temp_directory_path() / "k-infer-rerank-tokenizer.json";
  nlohmann::json root = {
      {"pre_tokenizer", {{"type", "Split"}, {"pattern", {{"Regex", R"([^\r\n\p{L}\p{N}]?\p{L}+|\p{N})"}}}}},
      {"model", {{"vocab", {{"<", 0}, {"D", 1}, {"<D", 2}}}, {"merges", {"< D"}}}}};
  std::ofstream(path) << root.dump();
  triton::backend::metal::BpeTokenizer tokenizer;
  std::string error;
  Require(tokenizer.Load(path.string(), &error), error);
  Require(tokenizer.Encode("<D") == std::vector<int32_t>{2}, "Qwen word prefix is merged");
  root.erase("pre_tokenizer");
  std::ofstream(path) << root.dump();
  Require(tokenizer.Load(path.string(), &error), error);
  Require(tokenizer.Encode("<D") == std::vector<int32_t>{0, 1}, "other tokenizers keep their split");
  std::filesystem::remove(path);
}
}  // namespace

int main() {
  CheckQwenPreTokenizer();
  Require(IsRerankTask("rerank") && !IsRerankTask("embed"), "task detection");

  // Model-card logit differences for Beijing and gravity.
  const float beijing = RelevanceScore(6.4375f, 0.0f);
  const float gravity = RelevanceScore(-14.375f, 0.0f);
  Require(std::fabs(beijing - 1.0 / (1.0 + std::exp(-6.4375))) < 1e-6, "Beijing probability");
  Require(gravity < 1e-5f && gravity > 0.0f, "gravity probability");
  Require(RelevanceScore(1.0f, 1.0f) == 0.5f, "tie probability");
  RequireThrows([] { RelevanceScore(std::numeric_limits<float>::quiet_NaN(), 0.0f); }, "not finite");

  const std::string document(200, 'd');
  const std::string prompt = Prompt(document);
  Require(TokenizePrompt(prompt, prompt.size(), Bytes) == Bytes(prompt), "fitting prompt unchanged");
  const size_t budget = prompt.size() - 50;
  Require(TokenizePrompt(prompt, budget, Bytes) == Bytes(Prompt(document.substr(0, 150))),
          "only the document is truncated");
  RequireThrows([&] { TokenizePrompt(prompt, Prompt("").size() - 1, Bytes); }, "query exceed");
  const std::string ambiguous = Prompt("x\n<Document>: " + document);
  Require(TokenizePrompt(ambiguous, ambiguous.size(), Bytes) == Bytes(ambiguous),
          "fitting prompt with a repeated tag unchanged");
  RequireThrows([&] { TokenizePrompt(ambiguous, budget, Bytes); }, "ambiguous <Document> section");
  RequireThrows([] { TokenizePrompt("plain text", 4, Bytes); }, "no Qwen3 rerank suffix");
  RequireThrows([] { TokenizePrompt("x" + std::string(kinfer::rerank::kSuffix), 4, Bytes); },
                "no <Document> section");
  RequireThrows([] { TokenizePrompt("", 4, Bytes); }, "no tokens");

  Require(ValidateScoreContract(Config({"SCORE"}), true), "rerank contract");
  Require(ValidateScoreContract(Config({"SCORE", "METRICS"}, "TYPE_FP32", nlohmann::json::array({1})), true),
          "numeric dims");
  Require(!ValidateScoreContract(Config({"REPLY", "EMBEDDING"}), false), "non-rerank contract");
  RequireThrows([] { ValidateScoreContract(Config({"SCORE", "EMBEDDING"}), true); }, "cannot be combined");
  RequireThrows([] { ValidateScoreContract(Config({"SCORE", "REPLY"}), true); }, "cannot be combined");
  RequireThrows([] { ValidateScoreContract(Config({"SCORE", "REPLY"}), false); }, "cannot be combined");
  RequireThrows([] { ValidateScoreContract(Config({"REPLY"}), true); }, "requires an FP32 SCORE");
  RequireThrows([] { ValidateScoreContract(Config({"SCORE"}), false); }, "requires task=rerank");
  RequireThrows([] { ValidateScoreContract(Config({"SCORE"}, "TYPE_FP16"), true); }, "TYPE_FP32");
  RequireThrows([] { ValidateScoreContract(Config({"SCORE"}, "TYPE_FP32", nlohmann::json::array({"2"})), true); },
                "dims [1]");

  Require(ScoreRequestError(true, true, false).empty(), "score request");
  Require(ScoreRequestError(false, false, true).empty(), "chat request");
  Require(ScoreRequestError(true, true, true).find("cannot be combined") != std::string::npos, "mixed request");
  Require(!ScoreRequestError(false, true, false).empty(), "score on chat model");
  Require(!ScoreRequestError(true, false, false).empty(), "missing score");

  const auto gguf = std::filesystem::temp_directory_path() / "k-infer-rerank-test.gguf";
  WriteGguf(gguf, "cls.output.weight");
  Require(kinfer::libllama::GgufHeader(gguf).HasTensor("cls.output.weight"), "classifier head found");
  WriteGguf(gguf, "output_norm.weight");
  Require(!kinfer::libllama::GgufHeader(gguf).HasTensor("cls.output.weight"), "classifier head absent");
  std::filesystem::resize_file(gguf, 30);
  RequireThrows([&] { kinfer::libllama::GgufHeader(gguf).HasTensor("cls.output.weight"); }, "Truncated");
  std::filesystem::remove(gguf);

  std::cout << "PASS rerank helpers\n";
}
