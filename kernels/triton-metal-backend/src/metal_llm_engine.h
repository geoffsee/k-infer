#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "bpe_tokenizer.h"

namespace triton::backend::metal {

struct LlamaConfig {
  std::string model_type = "llama";
  int32_t hidden_size = 576;
  int32_t intermediate_size = 1536;
  int32_t num_hidden_layers = 30;
  int32_t num_attention_heads = 9;
  int32_t num_key_value_heads = 3;
  int32_t explicit_head_dim = 64;
  int32_t vocab_size = 49152;
  int32_t max_seq_len = 2048;
  float rms_norm_eps = 1e-5f;
  float rope_theta = 100000.0f;
  bool tie_word_embeddings = true;
  bool has_qk_norm = false;
  int32_t quant_bits = 0;       // 0 = BF16/F16, 4 = MLX Q4, 8 = MLX Q8
  int32_t quant_group_size = 64;
  std::vector<int32_t> stop_token_ids;

  int32_t head_dim() const { return explicit_head_dim; }
  int32_t q_dim() const { return num_attention_heads * explicit_head_dim; }
  int32_t kv_dim() const { return num_key_value_heads * explicit_head_dim; }
};

struct LoadMetrics {
  double metal_init_shader_ms = 0.0;
  double config_parse_ms = 0.0;
  double tokenizer_file_read_ms = 0.0;
  double tokenizer_json_parse_ms = 0.0;
  double tokenizer_table_build_ms = 0.0;
  double tokenizer_total_ms = 0.0;
  double safetensors_header_ms = 0.0;
  double weights_upload_ms = 0.0;
  double kv_activation_alloc_ms = 0.0;
  double engine_total_ms = 0.0;
  double triton_model_init_ms = 0.0;

  uint64_t weight_bytes = 0;
  uint64_t kv_cache_bytes = 0;
  uint64_t activation_bytes = 0;
  uint32_t num_shards = 0;
  int32_t quant_bits = 0;
};

struct InferenceMetrics {
  int32_t prompt_tokens = 0;
  int32_t generated_tokens = 0;
  int32_t decode_steps = 0;
  double tokenize_ms = 0.0;
  double prefill_gpu_ms = 0.0;
  double first_token_sample_ms = 0.0;
  double ttft_ms = 0.0;
  double decode_ms = 0.0;
  double detokenize_ms = 0.0;
  double total_ms = 0.0;
  double input_tokens_per_sec = 0.0;
  double ttft_tokens_per_sec = 0.0;
  double output_tokens_per_sec = 0.0;
};

class MetalLlmEngine {
 public:
  MetalLlmEngine();
  ~MetalLlmEngine();

  bool Initialize(
      const std::string& model_version_dir, std::string* err,
      int32_t max_seq_len_override = 0);

  bool GenerateChatReply(
      const std::string& prompt_or_chatml, int32_t max_new_tokens,
      float temperature, std::string* reply, std::string* err,
      InferenceMetrics* metrics = nullptr);

  /** Mean-pool last-layer hidden states (post final RMSNorm) and L2-normalize. */
  bool Embed(
      const std::string& text, std::vector<float>* embedding, std::string* err,
      InferenceMetrics* metrics = nullptr);

  /**
   * Prefills a formatted Qwen3 rerank prompt and returns p(yes) from the last-token
   * `yes`/`no` logits. Only the document is truncated to fit the context.
   */
  bool Score(
      const std::string& prompt, float* score, std::string* err,
      InferenceMetrics* metrics = nullptr);

  /** True when the tokenizer and vocabulary contain the `yes` and `no` tokens. */
  bool SupportsScore() const;

  std::string device_name() const;
  const LlamaConfig& config() const { return config_; }
  const LoadMetrics& load_metrics() const { return load_metrics_; }
  void set_triton_model_init_ms(double ms) { load_metrics_.triton_model_init_ms = ms; }

 private:
  // Shared prefill path; a non-null score stops after the last-token logits.
  bool RunPrompt(
      const std::string& prompt_or_chatml, int32_t max_new_tokens,
      float temperature, std::string* reply, float* score, std::string* err,
      InferenceMetrics* metrics);

  struct Impl;
  std::unique_ptr<Impl> impl_;
  LlamaConfig config_;
  LoadMetrics load_metrics_;
  BpeTokenizer tokenizer_;
  std::mutex infer_mu_;
};

}  // namespace triton::backend::metal
