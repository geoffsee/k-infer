#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "bpe_tokenizer.h"

namespace triton::backend::cuda {

using Tokenizer = triton::backend::metal::BpeTokenizer;

struct Lfm2MoeConfig {
  std::string model_type = "lfm2_moe";
  int32_t hidden_size = 0;
  int32_t intermediate_size = 0;
  int32_t moe_intermediate_size = 0;
  int32_t num_hidden_layers = 0;
  int32_t num_dense_layers = 0;
  int32_t num_attention_heads = 0;
  int32_t num_key_value_heads = 0;
  int32_t num_experts = 0;
  int32_t num_experts_per_tok = 0;
  int32_t conv_kernel = 3;
  int32_t vocab_size = 0;
  int32_t max_seq_len = 4096;
  float norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  float routed_scaling_factor = 1.0f;
  bool norm_topk_prob = true;
  bool use_expert_bias = false;
  int32_t quant_bits = 4;
  std::vector<bool> is_attention;  // per layer
  std::vector<int32_t> stop_token_ids;

  int32_t head_dim() const { return hidden_size / num_attention_heads; }
  int32_t q_dim() const { return num_attention_heads * head_dim(); }
  int32_t kv_dim() const { return num_key_value_heads * head_dim(); }
};

struct LoadMetrics {
  double cuda_init_ms = 0.0;
  double config_parse_ms = 0.0;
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
  int32_t quant_bits = 4;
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

/** LFM2 MoE (hybrid short-conv + GQA attention, sigmoid top-k experts) with BF16 or ModelOpt NVFP4 weights. */
class Lfm2MoeEngine {
 public:
  Lfm2MoeEngine();
  ~Lfm2MoeEngine();

  bool Initialize(
      const std::string& model_version_dir, std::string* err, int32_t max_seq_len_override = 0);

  /** Plain text is wrapped in the model's ChatML template; text containing <|im_start|> is used as-is. */
  bool GenerateChatReply(
      const std::string& prompt_or_chatml, int32_t max_new_tokens, float temperature,
      std::string* reply, std::string* err, InferenceMetrics* metrics = nullptr);

  /** Mean-pool final-norm hidden states over all tokens and L2-normalize. */
  bool Embed(
      const std::string& text, std::vector<float>* embedding, std::string* err,
      InferenceMetrics* metrics = nullptr);

  // Validation hooks.
  std::string FormatChat(const std::string& prompt_or_chatml) const;
  std::vector<int32_t> Tokenize(const std::string& text) const { return tokenizer_.Encode(text); }
  std::string Detokenize(const std::vector<int32_t>& ids) const { return tokenizer_.Decode(ids); }
  /** Prefill `ids` from position 0 and return last-position logits. */
  bool PrefillLogits(const std::vector<int32_t>& ids, std::vector<float>* logits, std::string* err);
  /** Greedy decode without repetition penalty; returns generated ids (stop token excluded). */
  bool GreedyIds(
      const std::vector<int32_t>& prompt_ids, int32_t max_new_tokens, std::vector<int32_t>* out,
      std::string* err);

  std::string device_name() const;
  const Lfm2MoeConfig& config() const { return config_; }
  const LoadMetrics& load_metrics() const { return load_metrics_; }
  void set_triton_model_init_ms(double ms) { load_metrics_.triton_model_init_ms = ms; }

 private:
  struct Impl;
  bool Forward(const int32_t* tokens, int32_t m, int32_t pos0, int mode, std::string* err);
  bool RunPrefill(const std::vector<int32_t>& ids, std::string* err);
  void ResetState();

  std::unique_ptr<Impl> impl_;
  Lfm2MoeConfig config_;
  LoadMetrics load_metrics_;
  Tokenizer tokenizer_;
  std::mutex infer_mu_;
};

}  // namespace triton::backend::cuda
