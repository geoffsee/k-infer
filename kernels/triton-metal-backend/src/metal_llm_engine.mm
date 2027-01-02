#include "metal_llm_engine.h"

#include "metal_llm_shaders.h"

#include "../../rerank/rerank.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <random>
#include <unordered_map>

namespace triton::backend::metal {

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr int32_t kPrefillChunkMax = 64;

struct TensorSlice {
  uint16_t shard_idx = 0;
  uint64_t byte_offset = 0;
  size_t byte_size = 0;
  int is_f16 = 0;
};

struct LinearWeight {
  int quant_bits = 0;  // 0 = dense BF16/F16, 4 = MLX Q4, 8 = MLX Q8
  TensorSlice weight;
  TensorSlice scales;
  TensorSlice biases;
};

struct LayerWeights {
  TensorSlice input_layernorm;
  LinearWeight q_proj;
  LinearWeight k_proj;
  LinearWeight v_proj;
  LinearWeight o_proj;
  TensorSlice q_norm;
  TensorSlice k_norm;
  TensorSlice post_attention_layernorm;
  LinearWeight gate_proj;
  LinearWeight up_proj;
  LinearWeight down_proj;
};

}  // namespace

struct MetalLlmEngine::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;

  id<MTLComputePipelineState> pso_embed_dense = nil;
  id<MTLComputePipelineState> pso_embed_q4 = nil;
  id<MTLComputePipelineState> pso_embed_q8 = nil;
  id<MTLComputePipelineState> pso_rmsnorm = nil;
  id<MTLComputePipelineState> pso_head_rmsnorm = nil;
  id<MTLComputePipelineState> pso_matvec_dense = nil;
  id<MTLComputePipelineState> pso_matvec_q4 = nil;
  id<MTLComputePipelineState> pso_matvec_q8 = nil;
  id<MTLComputePipelineState> pso_matmul_dense = nil;
  id<MTLComputePipelineState> pso_matmul_q4 = nil;
  id<MTLComputePipelineState> pso_matmul_q8 = nil;
  id<MTLComputePipelineState> pso_rope_kv = nil;
  id<MTLComputePipelineState> pso_attn = nil;
  id<MTLComputePipelineState> pso_attn_flash = nil;
  id<MTLComputePipelineState> pso_swiglu = nil;
  id<MTLComputePipelineState> pso_residual = nil;
  id<MTLComputePipelineState> pso_argmax = nil;

  std::vector<id<MTLBuffer>> weight_shards;
  LinearWeight embed_tokens;
  TensorSlice final_norm;
  LinearWeight lm_head;
  std::vector<LayerWeights> layers;

  id<MTLBuffer> buf_rope_freqs = nil;
  id<MTLBuffer> buf_tokens = nil;
  id<MTLBuffer> buf_argmax = nil;

  // Activation & KV-cache Metal buffers (shared unified memory on Apple Silicon)
  id<MTLBuffer> buf_x = nil;
  id<MTLBuffer> buf_norm = nil;
  id<MTLBuffer> buf_q = nil;
  id<MTLBuffer> buf_k = nil;
  id<MTLBuffer> buf_v = nil;
  id<MTLBuffer> buf_attn_out = nil;
  id<MTLBuffer> buf_proj_out = nil;
  id<MTLBuffer> buf_gate = nil;
  id<MTLBuffer> buf_up = nil;
  id<MTLBuffer> buf_mlp_hidden = nil;
  id<MTLBuffer> buf_logits = nil;
  id<MTLBuffer> buf_k_cache = nil;
  id<MTLBuffer> buf_v_cache = nil;

  std::vector<float> host_logits;
};

MetalLlmEngine::MetalLlmEngine() : impl_(std::make_unique<Impl>()) {}
MetalLlmEngine::~MetalLlmEngine() = default;

std::string MetalLlmEngine::device_name() const {
  if (!impl_ || !impl_->device) return "Unavailable";
  return std::string([impl_->device.name UTF8String]);
}

bool MetalLlmEngine::Initialize(
    const std::string& model_version_dir, std::string* err,
    int32_t max_seq_len_override) {
  @autoreleasepool {
    auto t_init_start = Clock::now();
    load_metrics_ = LoadMetrics{};

    // Phase 1: Metal device + queue + shader compilation
    auto t0 = Clock::now();
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
      if (err) *err = "MTLCreateSystemDefaultDevice() returned nil — Metal GPU unavailable";
      return false;
    }
    impl_->queue = [impl_->device newCommandQueue];
    if (!impl_->queue) {
      if (err) *err = "Failed creating Metal command queue";
      return false;
    }

    NSError* ns_err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeFast;
    id<MTLLibrary> lib = [impl_->device
        newLibraryWithSource:[NSString stringWithUTF8String:kMetalShaderSource]
                     options:opts
                       error:&ns_err];
    if (!lib) {
      if (err) {
        *err = std::string("Metal shader compilation failed: ") +
               (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
      }
      return false;
    }

    auto make_pso = [&](const char* fn_name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fn_name]];
      if (!fn) {
        if (err) *err = std::string("Missing Metal kernel function: ") + fn_name;
        return nil;
      }
      NSError* p_err = nil;
      id<MTLComputePipelineState> pso =
          [impl_->device newComputePipelineStateWithFunction:fn error:&p_err];
      if (!pso && err) {
        *err = std::string("Pipeline creation failed for ") + fn_name + ": " +
               (p_err ? [[p_err localizedDescription] UTF8String] : "unknown");
      }
      return pso;
    };

    if (!(impl_->pso_embed_dense = make_pso("embed_dense"))) return false;
    if (!(impl_->pso_embed_q4 = make_pso("embed_q4"))) return false;
    if (!(impl_->pso_embed_q8 = make_pso("embed_q8"))) return false;
    if (!(impl_->pso_rmsnorm = make_pso("rms_norm"))) return false;
    if (!(impl_->pso_head_rmsnorm = make_pso("head_rms_norm"))) return false;
    if (!(impl_->pso_matvec_dense = make_pso("matvec_dense"))) return false;
    if (!(impl_->pso_matvec_q4 = make_pso("matvec_q4"))) return false;
    if (!(impl_->pso_matvec_q8 = make_pso("matvec_q8"))) return false;
    if (!(impl_->pso_matmul_dense = make_pso("matmul_dense_tm8"))) return false;
    if (!(impl_->pso_matmul_q4 = make_pso("matmul_q4_tm8"))) return false;
    if (!(impl_->pso_matmul_q8 = make_pso("matmul_q8_tm8"))) return false;
    if (!(impl_->pso_rope_kv = make_pso("rope_kv_append"))) return false;
    if (!(impl_->pso_attn = make_pso("gqa_attention_tiled"))) return false;
    if (!(impl_->pso_attn_flash = make_pso("attn_flash_q8k32"))) return false;
    if (!(impl_->pso_swiglu = make_pso("swiglu"))) return false;
    if (!(impl_->pso_residual = make_pso("residual_add"))) return false;
    if (!(impl_->pso_argmax = make_pso("argmax_f32"))) return false;
    auto t1 = Clock::now();
    load_metrics_.metal_init_shader_ms = ElapsedMs(t0, t1);

    // Phase 2: Load config.json & compute RoPE frequency table
    t0 = Clock::now();
    std::string config_path = model_version_dir + "/config.json";
    std::ifstream cfg_in(config_path);
    if (!cfg_in.good()) {
      if (err) *err = "Missing model config.json at " + config_path;
      return false;
    }
    nlohmann::json cfg_json;
    try {
      cfg_in >> cfg_json;
    } catch (const std::exception& ex) {
      if (err) *err = std::string("Invalid config.json: ") + ex.what();
      return false;
    }

    config_ = LlamaConfig{};
    config_.model_type = cfg_json.value("model_type", "llama");
    config_.hidden_size = cfg_json.value("hidden_size", 576);
    config_.intermediate_size = cfg_json.value("intermediate_size", 1536);
    config_.num_hidden_layers = cfg_json.value("num_hidden_layers", 30);
    config_.num_attention_heads = cfg_json.value("num_attention_heads", 9);
    config_.num_key_value_heads =
        cfg_json.value("num_key_value_heads", config_.num_attention_heads);
    config_.explicit_head_dim =
        cfg_json.value("head_dim", config_.hidden_size / config_.num_attention_heads);
    config_.vocab_size = cfg_json.value("vocab_size", 49152);
    config_.rms_norm_eps = cfg_json.value("rms_norm_eps", 1e-5f);
    config_.rope_theta = cfg_json.value("rope_theta", 100000.0f);
    config_.tie_word_embeddings = cfg_json.value("tie_word_embeddings", true);

    int32_t max_pos = cfg_json.value("max_position_embeddings", 2048);
    // Attention carries no sequence-length-sized scratch, so an explicit override
    // is bounded by the checkpoint rather than a fixed 4096 ceiling.
    int32_t cap = (max_seq_len_override > 0) ? max_seq_len_override : 2048;
    config_.max_seq_len = std::max(1, std::min(max_pos, cap));

    if (cfg_json.contains("quantization") && cfg_json["quantization"].is_object()) {
      config_.quant_bits = cfg_json["quantization"].value("bits", 0);
      config_.quant_group_size = cfg_json["quantization"].value("group_size", 64);
    } else if (cfg_json.contains("quantization_config") &&
               cfg_json["quantization_config"].is_object()) {
      config_.quant_bits = cfg_json["quantization_config"].value("bits", 0);
      config_.quant_group_size = cfg_json["quantization_config"].value("group_size", 64);
    }
    load_metrics_.quant_bits = config_.quant_bits;

    if (cfg_json.contains("eos_token_id")) {
      if (cfg_json["eos_token_id"].is_number_integer()) {
        config_.stop_token_ids.push_back(cfg_json["eos_token_id"].get<int32_t>());
      } else if (cfg_json["eos_token_id"].is_array()) {
        for (const auto& v : cfg_json["eos_token_id"]) {
          if (v.is_number_integer()) {
            config_.stop_token_ids.push_back(v.get<int32_t>());
          }
        }
      }
    }

    // Precompute RoPE inverse frequencies (supports default and llama3 smooth scaling)
    int32_t half_dim = config_.head_dim() / 2;
    std::vector<float> inv_freqs(static_cast<size_t>(half_dim));
    bool llama3_rope = false;
    float rope_factor = 1.0f;
    float low_freq_factor = 1.0f;
    float high_freq_factor = 4.0f;
    float old_context_len = 8192.0f;
    if (cfg_json.contains("rope_scaling") && cfg_json["rope_scaling"].is_object()) {
      const auto& rs = cfg_json["rope_scaling"];
      std::string rtype = rs.value("rope_type", rs.value("type", ""));
      if (rtype == "llama3") {
        llama3_rope = true;
        rope_factor = rs.value("factor", 32.0f);
        low_freq_factor = rs.value("low_freq_factor", 1.0f);
        high_freq_factor = rs.value("high_freq_factor", 4.0f);
        old_context_len =
            static_cast<float>(rs.value("original_max_position_embeddings", 8192));
      }
    }
    const float two_pi = 6.28318530717958647692f;
    for (int32_t i = 0; i < half_dim; ++i) {
      float inv_f = 1.0f / std::pow(config_.rope_theta,
                                    static_cast<float>(2 * i) / static_cast<float>(config_.head_dim()));
      if (llama3_rope) {
        float wavelen = two_pi / inv_f;
        float low_wavelen = old_context_len / low_freq_factor;
        float high_wavelen = old_context_len / high_freq_factor;
        if (wavelen > low_wavelen) {
          inv_f = inv_f / rope_factor;
        } else if (wavelen >= high_wavelen) {
          float smooth =
              (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
          inv_f = (1.0f - smooth) * (inv_f / rope_factor) + smooth * inv_f;
        }
      }
      inv_freqs[static_cast<size_t>(i)] = inv_f;
    }
    impl_->buf_rope_freqs = [impl_->device newBufferWithBytes:inv_freqs.data()
                                                       length:inv_freqs.size() * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
    t1 = Clock::now();
    load_metrics_.config_parse_ms = ElapsedMs(t0, t1);

    // Phase 3: Load tokenizer.json
    TokenizerLoadTiming tok_timing;
    if (!tokenizer_.Load(model_version_dir + "/tokenizer.json", err, &tok_timing)) {
      return false;
    }
    load_metrics_.tokenizer_file_read_ms = tok_timing.file_read_ms;
    load_metrics_.tokenizer_json_parse_ms = tok_timing.json_parse_ms;
    load_metrics_.tokenizer_table_build_ms = tok_timing.table_build_ms;
    load_metrics_.tokenizer_total_ms = tok_timing.total_ms;

    auto add_stop = [&](int32_t id) {
      if (id >= 0 &&
          std::find(config_.stop_token_ids.begin(), config_.stop_token_ids.end(), id) ==
              config_.stop_token_ids.end()) {
        config_.stop_token_ids.push_back(id);
      }
    };
    add_stop(tokenizer_.eos_id());
    add_stop(tokenizer_.im_end_id());
    add_stop(tokenizer_.TokenId("<|eot_id|>"));
    add_stop(tokenizer_.TokenId("<|im_end|>"));
    add_stop(tokenizer_.TokenId("<|end_of_text|>"));
    add_stop(tokenizer_.TokenId("<|endoftext|>"));

    // Phase 4 & 5: Parse single or sharded safetensors headers + upload weights to Metal
    t0 = Clock::now();
    std::vector<std::string> shard_files;
    std::string index_path = model_version_dir + "/model.safetensors.index.json";
    std::string single_st_path = model_version_dir + "/model.safetensors";

    struct stat single_stat;
    if (stat(single_st_path.c_str(), &single_stat) == 0) {
      shard_files.push_back("model.safetensors");
    } else {
      std::ifstream idx_in(index_path);
      if (!idx_in.good()) {
        if (err) *err = "Neither model.safetensors nor model.safetensors.index.json found in " + model_version_dir;
        return false;
      }
      nlohmann::json idx_json;
      try {
        idx_in >> idx_json;
      } catch (const std::exception& ex) {
        if (err) *err = std::string("Failed parsing model.safetensors.index.json: ") + ex.what();
        return false;
      }
      if (!idx_json.contains("weight_map") || !idx_json["weight_map"].is_object()) {
        if (err) *err = "model.safetensors.index.json missing weight_map";
        return false;
      }
      for (auto it = idx_json["weight_map"].begin(); it != idx_json["weight_map"].end(); ++it) {
        std::string fname = it.value().get<std::string>();
        if (std::find(shard_files.begin(), shard_files.end(), fname) == shard_files.end()) {
          shard_files.push_back(fname);
        }
      }
      std::sort(shard_files.begin(), shard_files.end());
    }

    load_metrics_.num_shards = static_cast<uint32_t>(shard_files.size());
    impl_->weight_shards.resize(shard_files.size(), nil);

    struct TensorRecord {
      uint16_t shard_idx = 0;
      std::string dtype;
      uint64_t begin_bytes = 0;
      uint64_t end_bytes = 0;
    };
    std::unordered_map<std::string, TensorRecord> tensor_map;

    double header_ms_acc = ElapsedMs(t0, Clock::now());
    double upload_ms_acc = 0.0;

    for (size_t s = 0; s < shard_files.size(); ++s) {
      auto th0 = Clock::now();
      std::string st_path = model_version_dir + "/" + shard_files[s];
      int fd = open(st_path.c_str(), O_RDONLY);
      if (fd < 0) {
        if (err) *err = "Unable to open safetensors shard at " + st_path;
        return false;
      }
      struct stat st;
      if (fstat(fd, &st) != 0 || st.st_size < 16) {
        close(fd);
        if (err) *err = "Invalid safetensors shard at " + st_path;
        return false;
      }

      size_t file_size = static_cast<size_t>(st.st_size);
      const uint8_t* mapped =
          static_cast<const uint8_t*>(mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0));
      close(fd);
      if (mapped == MAP_FAILED) {
        if (err) *err = "mmap failed for " + st_path;
        return false;
      }

      uint64_t header_len = 0;
      std::memcpy(&header_len, mapped, sizeof(uint64_t));
      if (8 + header_len > file_size) {
        munmap(const_cast<uint8_t*>(mapped), file_size);
        if (err) *err = "Corrupt safetensors header length in " + st_path;
        return false;
      }

      nlohmann::json st_header;
      try {
        st_header = nlohmann::json::parse(
            reinterpret_cast<const char*>(mapped + 8),
            reinterpret_cast<const char*>(mapped + 8 + header_len));
      } catch (const std::exception& ex) {
        munmap(const_cast<uint8_t*>(mapped), file_size);
        if (err) *err = std::string("Failed parsing safetensors header: ") + ex.what();
        return false;
      }

      for (auto it = st_header.begin(); it != st_header.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& meta = it.value();
        TensorRecord rec;
        rec.shard_idx = static_cast<uint16_t>(s);
        rec.dtype = meta.value("dtype", "");
        rec.begin_bytes = meta["data_offsets"][0].get<uint64_t>();
        rec.end_bytes = meta["data_offsets"][1].get<uint64_t>();
        tensor_map[it.key()] = rec;
      }
      auto th1 = Clock::now();
      header_ms_acc += ElapsedMs(th0, th1);

      const size_t data_start = 8 + static_cast<size_t>(header_len);
      const size_t payload_bytes = file_size - data_start;
      load_metrics_.weight_bytes += static_cast<uint64_t>(payload_bytes);

      auto tu0 = Clock::now();
      impl_->weight_shards[s] = [impl_->device newBufferWithBytes:(mapped + data_start)
                                                           length:payload_bytes
                                                          options:MTLResourceStorageModeShared];
      auto tu1 = Clock::now();
      upload_ms_acc += ElapsedMs(tu0, tu1);

      munmap(const_cast<uint8_t*>(mapped), file_size);

      if (!impl_->weight_shards[s]) {
        if (err) *err = "Failed allocating Metal buffer for safetensors shard " + shard_files[s];
        return false;
      }
    }

    auto tr0 = Clock::now();
    auto resolve_16_tensor = [&](const std::string& name, TensorSlice* out) -> bool {
      auto it = tensor_map.find(name);
      if (it == tensor_map.end()) {
        if (err) *err = "Missing tensor in safetensors: " + name;
        return false;
      }
      const auto& rec = it->second;
      if (rec.dtype != "BF16" && rec.dtype != "F16") {
        if (err) *err = "Expected BF16/F16 tensor for " + name + ", got " + rec.dtype;
        return false;
      }
      out->shard_idx = rec.shard_idx;
      out->byte_offset = rec.begin_bytes;
      out->byte_size = static_cast<size_t>(rec.end_bytes - rec.begin_bytes);
      out->is_f16 = (rec.dtype == "F16") ? 1 : 0;
      return true;
    };

    auto resolve_linear = [&](const std::string& prefix, LinearWeight* out) -> bool {
      std::string w_name = prefix + ".weight";
      auto it = tensor_map.find(w_name);
      if (it == tensor_map.end()) {
        if (err) *err = "Missing weight tensor: " + w_name;
        return false;
      }
      const auto& w_rec = it->second;
      if (w_rec.dtype == "U32") {
        if (config_.quant_bits != 4 && config_.quant_bits != 8) {
          if (err) *err = "Found U32 quantized tensor " + w_name + " without 4/8-bit config";
          return false;
        }
        if (config_.quant_group_size != 64) {
          if (err) {
            *err = "Unsupported MLX quantization group_size=" +
                   std::to_string(config_.quant_group_size) + " (expected 64)";
          }
          return false;
        }
        out->quant_bits = config_.quant_bits;
        out->weight.shard_idx = w_rec.shard_idx;
        out->weight.byte_offset = w_rec.begin_bytes;
        out->weight.byte_size = static_cast<size_t>(w_rec.end_bytes - w_rec.begin_bytes);
        out->weight.is_f16 = 0;
        if (!resolve_16_tensor(prefix + ".scales", &out->scales)) return false;
        if (!resolve_16_tensor(prefix + ".biases", &out->biases)) return false;
        return true;
      }
      out->quant_bits = 0;
      return resolve_16_tensor(w_name, &out->weight);
    };

    if (!resolve_linear("model.embed_tokens", &impl_->embed_tokens)) return false;
    if (!resolve_16_tensor("model.norm.weight", &impl_->final_norm)) return false;
    if (config_.tie_word_embeddings || tensor_map.find("lm_head.weight") == tensor_map.end()) {
      impl_->lm_head = impl_->embed_tokens;
    } else {
      if (!resolve_linear("lm_head", &impl_->lm_head)) return false;
    }

    config_.has_qk_norm =
        (tensor_map.find("model.layers.0.self_attn.q_norm.weight") != tensor_map.end());

    impl_->layers.resize(static_cast<size_t>(config_.num_hidden_layers));
    for (int l = 0; l < config_.num_hidden_layers; ++l) {
      std::string p = "model.layers." + std::to_string(l) + ".";
      auto& lw = impl_->layers[static_cast<size_t>(l)];
      if (!resolve_16_tensor(p + "input_layernorm.weight", &lw.input_layernorm)) return false;
      if (!resolve_linear(p + "self_attn.q_proj", &lw.q_proj)) return false;
      if (!resolve_linear(p + "self_attn.k_proj", &lw.k_proj)) return false;
      if (!resolve_linear(p + "self_attn.v_proj", &lw.v_proj)) return false;
      if (!resolve_linear(p + "self_attn.o_proj", &lw.o_proj)) return false;
      if (config_.has_qk_norm) {
        if (!resolve_16_tensor(p + "self_attn.q_norm.weight", &lw.q_norm)) return false;
        if (!resolve_16_tensor(p + "self_attn.k_norm.weight", &lw.k_norm)) return false;
      }
      if (!resolve_16_tensor(p + "post_attention_layernorm.weight", &lw.post_attention_layernorm)) {
        return false;
      }
      if (!resolve_linear(p + "mlp.gate_proj", &lw.gate_proj)) return false;
      if (!resolve_linear(p + "mlp.up_proj", &lw.up_proj)) return false;
      if (!resolve_linear(p + "mlp.down_proj", &lw.down_proj)) return false;
    }
    header_ms_acc += ElapsedMs(tr0, Clock::now());
    load_metrics_.safetensors_header_ms = header_ms_acc;
    load_metrics_.weights_upload_ms = upload_ms_acc;

    // Phase 6: Allocate activation and KV cache buffers on Metal unified memory
    t0 = Clock::now();
    uint64_t act_bytes = 0;
    auto alloc_floats = [&](size_t count, bool is_kv) -> id<MTLBuffer> {
      size_t bytes = count * sizeof(float);
      if (is_kv) {
        load_metrics_.kv_cache_bytes += static_cast<uint64_t>(bytes);
      } else {
        act_bytes += static_cast<uint64_t>(bytes);
      }
      return [impl_->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };

    const size_t B = static_cast<size_t>(kPrefillChunkMax);
    impl_->buf_tokens = [impl_->device newBufferWithLength:B * sizeof(int32_t)
                                                   options:MTLResourceStorageModeShared];
    impl_->buf_argmax = [impl_->device newBufferWithLength:sizeof(int32_t)
                                                   options:MTLResourceStorageModeShared];
    act_bytes += B * sizeof(int32_t) + sizeof(int32_t);

    impl_->buf_x = alloc_floats(B * static_cast<size_t>(config_.hidden_size), false);
    impl_->buf_norm = alloc_floats(B * static_cast<size_t>(config_.hidden_size), false);
    impl_->buf_q = alloc_floats(B * static_cast<size_t>(config_.q_dim()), false);
    impl_->buf_k = alloc_floats(B * static_cast<size_t>(config_.kv_dim()), false);
    impl_->buf_v = alloc_floats(B * static_cast<size_t>(config_.kv_dim()), false);
    impl_->buf_attn_out = alloc_floats(B * static_cast<size_t>(config_.q_dim()), false);
    impl_->buf_proj_out = alloc_floats(B * static_cast<size_t>(config_.hidden_size), false);
    impl_->buf_gate = alloc_floats(B * static_cast<size_t>(config_.intermediate_size), false);
    impl_->buf_up = alloc_floats(B * static_cast<size_t>(config_.intermediate_size), false);
    impl_->buf_mlp_hidden =
        alloc_floats(B * static_cast<size_t>(config_.intermediate_size), false);
    impl_->buf_logits = alloc_floats(static_cast<size_t>(config_.vocab_size), false);
    load_metrics_.activation_bytes = act_bytes;

    size_t kv_cache_elems = static_cast<size_t>(config_.num_hidden_layers) *
                            static_cast<size_t>(config_.max_seq_len) *
                            static_cast<size_t>(config_.kv_dim());
    impl_->buf_k_cache = alloc_floats(kv_cache_elems, true);
    impl_->buf_v_cache = alloc_floats(kv_cache_elems, true);

    impl_->host_logits.resize(static_cast<size_t>(config_.vocab_size));

    t1 = Clock::now();
    load_metrics_.kv_activation_alloc_ms = ElapsedMs(t0, t1);
    load_metrics_.engine_total_ms = ElapsedMs(t_init_start, t1);

    return true;
  }
}

bool MetalLlmEngine::GenerateChatReply(
    const std::string& prompt_or_chatml, int32_t max_new_tokens, float temperature,
    std::string* reply, std::string* err, InferenceMetrics* metrics_out) {
  return RunPrompt(prompt_or_chatml, max_new_tokens, temperature, reply, nullptr, err,
                   metrics_out);
}

bool MetalLlmEngine::SupportsScore() const {
  const int32_t yes = tokenizer_.TokenId("yes");
  const int32_t no = tokenizer_.TokenId("no");
  return yes >= 0 && no >= 0 && yes < config_.vocab_size && no < config_.vocab_size;
}

bool MetalLlmEngine::Score(
    const std::string& prompt, float* score, std::string* err, InferenceMetrics* metrics_out) {
  if (!score) {
    if (err) *err = "score output pointer is null";
    return false;
  }
  if (!SupportsScore()) {
    if (err) *err = "Tokenizer has no yes/no tokens for rerank scoring";
    return false;
  }
  return RunPrompt(prompt, 0, 1.0f, nullptr, score, err, metrics_out);
}

bool MetalLlmEngine::RunPrompt(
    const std::string& prompt_or_chatml, int32_t max_new_tokens, float temperature,
    std::string* reply, float* score, std::string* err, InferenceMetrics* metrics_out) {
  std::lock_guard<std::mutex> lock(infer_mu_);

  @autoreleasepool {
    auto t_total_start = Clock::now();
    InferenceMetrics metrics{};

    // 1. Format chat template & tokenize
    auto t_tok0 = Clock::now();
    std::string formatted;
    if (score != nullptr) {
      formatted = prompt_or_chatml;
    } else if (prompt_or_chatml.rfind("RAW:", 0) == 0) {
      formatted = prompt_or_chatml.substr(4);
    } else if (prompt_or_chatml.find("<|im_start|>") != std::string::npos ||
               prompt_or_chatml.find("<|begin_of_text|>") != std::string::npos ||
               prompt_or_chatml.find("<|start_header_id|>") != std::string::npos) {
      formatted = prompt_or_chatml;
    } else if (tokenizer_.HasToken("<|start_header_id|>") && tokenizer_.HasToken("<|eot_id|>")) {
      formatted =
          "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
          "You are a helpful assistant. Answer concisely.<|eot_id|>"
          "<|start_header_id|>user<|end_header_id|>\n\n" +
          prompt_or_chatml + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    } else if (config_.model_type == "qwen3") {
      formatted =
          "<|im_start|>system\nYou are a helpful assistant. Answer concisely.<|im_end|>\n"
          "<|im_start|>user\n" +
          prompt_or_chatml + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    } else {
      formatted =
          "<|im_start|>system\nYou are a helpful assistant. Answer concisely.<|im_end|>\n"
          "<|im_start|>user\n" +
          prompt_or_chatml + "<|im_end|>\n<|im_start|>assistant\n";
    }

    std::vector<int32_t> prompt_tokens;
    if (score != nullptr) {
      try {
        prompt_tokens = kinfer::rerank::TokenizePrompt(
            formatted, static_cast<size_t>(std::max(1, config_.max_seq_len)),
            [&](const std::string& text) { return tokenizer_.Encode(text); });
      } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
      }
    } else {
      prompt_tokens = tokenizer_.Encode(formatted);
      if (prompt_tokens.empty()) {
        if (err) *err = "Tokenizer produced 0 tokens for prompt";
        return false;
      }

      if (max_new_tokens <= 0) max_new_tokens = 128;
      int32_t max_prompt = std::max(1, config_.max_seq_len - max_new_tokens - 4);
      if (static_cast<int32_t>(prompt_tokens.size()) > max_prompt) {
        prompt_tokens.erase(
            prompt_tokens.begin(),
            prompt_tokens.end() - static_cast<ptrdiff_t>(max_prompt));
      }
    }
    auto t_tok1 = Clock::now();
    metrics.prompt_tokens = static_cast<int32_t>(prompt_tokens.size());
    metrics.tokenize_ms = ElapsedMs(t_tok0, t_tok1);

    const int32_t hidden = config_.hidden_size;
    const int32_t inter = config_.intermediate_size;
    const int32_t q_dim = config_.q_dim();
    const int32_t kv_dim = config_.kv_dim();
    const int32_t head_dim = config_.head_dim();
    const int32_t q_heads = config_.num_attention_heads;
    const int32_t kv_heads = config_.num_key_value_heads;
    const int32_t vocab = config_.vocab_size;
    const float eps = config_.rms_norm_eps;
    const bool greedy = (temperature <= 1e-4f);
    const uint64_t layer_kv_stride =
        static_cast<uint64_t>(config_.max_seq_len) * static_cast<uint64_t>(kv_dim);

    auto shard = [&](uint16_t idx) -> id<MTLBuffer> { return impl_->weight_shards[idx]; };

    auto encode_linear = [&](id<MTLComputeCommandEncoder> enc, const LinearWeight& w,
                             id<MTLBuffer> x_buf, NSUInteger x_byte_offset, id<MTLBuffer> y_buf,
                             int32_t rows, int32_t cols, int32_t M) {
      NSUInteger row_groups = static_cast<NSUInteger>((rows + 3) / 4);
      if (M == 1) {
        if (w.quant_bits == 4) {
          [enc setComputePipelineState:impl_->pso_matvec_q4];
          [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
          [enc setBuffer:shard(w.scales.shard_idx) offset:w.scales.byte_offset atIndex:1];
          [enc setBuffer:shard(w.biases.shard_idx) offset:w.biases.byte_offset atIndex:2];
          [enc setBuffer:x_buf offset:x_byte_offset atIndex:3];
          [enc setBuffer:y_buf offset:0 atIndex:4];
          [enc setBytes:&rows length:sizeof(int32_t) atIndex:5];
          [enc setBytes:&cols length:sizeof(int32_t) atIndex:6];
          [enc setBytes:&w.scales.is_f16 length:sizeof(int32_t) atIndex:7];
        } else if (w.quant_bits == 8) {
          [enc setComputePipelineState:impl_->pso_matvec_q8];
          [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
          [enc setBuffer:shard(w.scales.shard_idx) offset:w.scales.byte_offset atIndex:1];
          [enc setBuffer:shard(w.biases.shard_idx) offset:w.biases.byte_offset atIndex:2];
          [enc setBuffer:x_buf offset:x_byte_offset atIndex:3];
          [enc setBuffer:y_buf offset:0 atIndex:4];
          [enc setBytes:&rows length:sizeof(int32_t) atIndex:5];
          [enc setBytes:&cols length:sizeof(int32_t) atIndex:6];
          [enc setBytes:&w.scales.is_f16 length:sizeof(int32_t) atIndex:7];
        } else {
          [enc setComputePipelineState:impl_->pso_matvec_dense];
          [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
          [enc setBuffer:x_buf offset:x_byte_offset atIndex:1];
          [enc setBuffer:y_buf offset:0 atIndex:2];
          [enc setBytes:&rows length:sizeof(int32_t) atIndex:3];
          [enc setBytes:&cols length:sizeof(int32_t) atIndex:4];
          [enc setBytes:&w.weight.is_f16 length:sizeof(int32_t) atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake(row_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      } else {
        NSUInteger m_groups = static_cast<NSUInteger>((M + 7) / 8);
        if (w.quant_bits == 4) {
          [enc setComputePipelineState:impl_->pso_matmul_q4];
          [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
          [enc setBuffer:shard(w.scales.shard_idx) offset:w.scales.byte_offset atIndex:1];
          [enc setBuffer:shard(w.biases.shard_idx) offset:w.biases.byte_offset atIndex:2];
          [enc setBuffer:x_buf offset:x_byte_offset atIndex:3];
          [enc setBuffer:y_buf offset:0 atIndex:4];
          [enc setBytes:&rows length:sizeof(int32_t) atIndex:5];
          [enc setBytes:&cols length:sizeof(int32_t) atIndex:6];
          [enc setBytes:&M length:sizeof(int32_t) atIndex:7];
          [enc setBytes:&w.scales.is_f16 length:sizeof(int32_t) atIndex:8];
        } else if (w.quant_bits == 8) {
          [enc setComputePipelineState:impl_->pso_matmul_q8];
          [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
          [enc setBuffer:shard(w.scales.shard_idx) offset:w.scales.byte_offset atIndex:1];
          [enc setBuffer:shard(w.biases.shard_idx) offset:w.biases.byte_offset atIndex:2];
          [enc setBuffer:x_buf offset:x_byte_offset atIndex:3];
          [enc setBuffer:y_buf offset:0 atIndex:4];
          [enc setBytes:&rows length:sizeof(int32_t) atIndex:5];
          [enc setBytes:&cols length:sizeof(int32_t) atIndex:6];
          [enc setBytes:&M length:sizeof(int32_t) atIndex:7];
          [enc setBytes:&w.scales.is_f16 length:sizeof(int32_t) atIndex:8];
        } else {
          [enc setComputePipelineState:impl_->pso_matmul_dense];
          [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
          [enc setBuffer:x_buf offset:x_byte_offset atIndex:1];
          [enc setBuffer:y_buf offset:0 atIndex:2];
          [enc setBytes:&rows length:sizeof(int32_t) atIndex:3];
          [enc setBytes:&cols length:sizeof(int32_t) atIndex:4];
          [enc setBytes:&M length:sizeof(int32_t) atIndex:5];
          [enc setBytes:&w.weight.is_f16 length:sizeof(int32_t) atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(row_groups, m_groups, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    };

    auto run_forward_batch = [&](const int32_t* tok_ptr, int32_t M, int32_t start_pos,
                                 bool compute_last_logits) {
      std::memcpy([impl_->buf_tokens contents], tok_ptr, static_cast<size_t>(M) * sizeof(int32_t));

      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      // 1. Embedding lookup for M tokens
      const auto& emb = impl_->embed_tokens;
      if (emb.quant_bits == 4) {
        [enc setComputePipelineState:impl_->pso_embed_q4];
        [enc setBuffer:impl_->buf_tokens offset:0 atIndex:0];
        [enc setBuffer:shard(emb.weight.shard_idx) offset:emb.weight.byte_offset atIndex:1];
        [enc setBuffer:shard(emb.scales.shard_idx) offset:emb.scales.byte_offset atIndex:2];
        [enc setBuffer:shard(emb.biases.shard_idx) offset:emb.biases.byte_offset atIndex:3];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:4];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&emb.scales.is_f16 length:sizeof(int32_t) atIndex:7];
      } else if (emb.quant_bits == 8) {
        [enc setComputePipelineState:impl_->pso_embed_q8];
        [enc setBuffer:impl_->buf_tokens offset:0 atIndex:0];
        [enc setBuffer:shard(emb.weight.shard_idx) offset:emb.weight.byte_offset atIndex:1];
        [enc setBuffer:shard(emb.scales.shard_idx) offset:emb.scales.byte_offset atIndex:2];
        [enc setBuffer:shard(emb.biases.shard_idx) offset:emb.biases.byte_offset atIndex:3];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:4];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&emb.scales.is_f16 length:sizeof(int32_t) atIndex:7];
      } else {
        [enc setComputePipelineState:impl_->pso_embed_dense];
        [enc setBuffer:impl_->buf_tokens offset:0 atIndex:0];
        [enc setBuffer:shard(emb.weight.shard_idx) offset:emb.weight.byte_offset atIndex:1];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:4];
        [enc setBytes:&emb.weight.is_f16 length:sizeof(int32_t) atIndex:5];
      }
      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(hidden),
                                       static_cast<NSUInteger>(M), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      const int32_t total_hidden = M * hidden;
      const int32_t total_inter = M * inter;
      const int32_t rope_pairs = q_heads * (head_dim / 2);

      for (int32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const auto& lw = impl_->layers[static_cast<size_t>(l)];
        uint64_t kv_layer_offset = static_cast<uint64_t>(l) * layer_kv_stride;

        // Input RMSNorm
        [enc setComputePipelineState:impl_->pso_rmsnorm];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:shard(lw.input_layernorm.shard_idx)
                offset:lw.input_layernorm.byte_offset
               atIndex:1];
        [enc setBuffer:impl_->buf_norm offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc setBytes:&lw.input_layernorm.is_f16 length:sizeof(int32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // Q, K, V projections
        encode_linear(enc, lw.q_proj, impl_->buf_norm, 0, impl_->buf_q, q_dim, hidden, M);
        encode_linear(enc, lw.k_proj, impl_->buf_norm, 0, impl_->buf_k, kv_dim, hidden, M);
        encode_linear(enc, lw.v_proj, impl_->buf_norm, 0, impl_->buf_v, kv_dim, hidden, M);

        // Optional Qwen3 per-head QK-Norm
        if (config_.has_qk_norm) {
          [enc setComputePipelineState:impl_->pso_head_rmsnorm];
          [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
          [enc setBuffer:shard(lw.q_norm.shard_idx) offset:lw.q_norm.byte_offset atIndex:1];
          [enc setBytes:&q_heads length:sizeof(int32_t) atIndex:2];
          [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:3];
          [enc setBytes:&eps length:sizeof(float) atIndex:4];
          [enc setBytes:&lw.q_norm.is_f16 length:sizeof(int32_t) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(q_heads),
                                                static_cast<NSUInteger>(M), 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

          [enc setComputePipelineState:impl_->pso_head_rmsnorm];
          [enc setBuffer:impl_->buf_k offset:0 atIndex:0];
          [enc setBuffer:shard(lw.k_norm.shard_idx) offset:lw.k_norm.byte_offset atIndex:1];
          [enc setBytes:&kv_heads length:sizeof(int32_t) atIndex:2];
          [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:3];
          [enc setBytes:&eps length:sizeof(float) atIndex:4];
          [enc setBytes:&lw.k_norm.is_f16 length:sizeof(int32_t) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(kv_heads),
                                                static_cast<NSUInteger>(M), 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // RoPE + KV cache append
        [enc setComputePipelineState:impl_->pso_rope_kv];
        [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_k offset:0 atIndex:1];
        [enc setBuffer:impl_->buf_v offset:0 atIndex:2];
        [enc setBuffer:impl_->buf_k_cache offset:0 atIndex:3];
        [enc setBuffer:impl_->buf_v_cache offset:0 atIndex:4];
        [enc setBuffer:impl_->buf_rope_freqs offset:0 atIndex:5];
        [enc setBytes:&q_heads length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&kv_heads length:sizeof(int32_t) atIndex:7];
        [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:8];
        [enc setBytes:&start_pos length:sizeof(int32_t) atIndex:9];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:10];
        [enc setBytes:&kv_layer_offset length:sizeof(uint64_t) atIndex:11];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(rope_pairs),
                                         static_cast<NSUInteger>(M), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // Grouped-Query Causal Attention. Prompt rows go through the tensor-unit
        // kernel (8-row tiles, 32-key blocks); a single decode row stays on the
        // streaming kernel, and head_dim above 128 keeps the streaming path.
        const bool flash_attn = (M >= 8) && (head_dim <= 128) && (head_dim % 8 == 0);
        [enc setComputePipelineState:flash_attn ? impl_->pso_attn_flash : impl_->pso_attn];
        [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_k_cache offset:0 atIndex:1];
        [enc setBuffer:impl_->buf_v_cache offset:0 atIndex:2];
        [enc setBuffer:impl_->buf_attn_out offset:0 atIndex:3];
        [enc setBytes:&q_heads length:sizeof(int32_t) atIndex:4];
        [enc setBytes:&kv_heads length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&start_pos length:sizeof(int32_t) atIndex:7];
        [enc setBytes:&kv_layer_offset length:sizeof(uint64_t) atIndex:8];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(q_heads),
                                              static_cast<NSUInteger>(flash_attn ? (M + 7) / 8 : M), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Output projection + residual
        encode_linear(enc, lw.o_proj, impl_->buf_attn_out, 0, impl_->buf_proj_out, hidden, q_dim, M);

        [enc setComputePipelineState:impl_->pso_residual];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_proj_out offset:0 atIndex:1];
        [enc setBytes:&total_hidden length:sizeof(int32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total_hidden), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        // Post-attention RMSNorm
        [enc setComputePipelineState:impl_->pso_rmsnorm];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:shard(lw.post_attention_layernorm.shard_idx)
                offset:lw.post_attention_layernorm.byte_offset
               atIndex:1];
        [enc setBuffer:impl_->buf_norm offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc setBytes:&lw.post_attention_layernorm.is_f16 length:sizeof(int32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // SwiGLU MLP
        encode_linear(enc, lw.gate_proj, impl_->buf_norm, 0, impl_->buf_gate, inter, hidden, M);
        encode_linear(enc, lw.up_proj, impl_->buf_norm, 0, impl_->buf_up, inter, hidden, M);

        [enc setComputePipelineState:impl_->pso_swiglu];
        [enc setBuffer:impl_->buf_gate offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_up offset:0 atIndex:1];
        [enc setBuffer:impl_->buf_mlp_hidden offset:0 atIndex:2];
        [enc setBytes:&total_inter length:sizeof(int32_t) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total_inter), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_linear(enc, lw.down_proj, impl_->buf_mlp_hidden, 0, impl_->buf_proj_out, hidden, inter, M);

        [enc setComputePipelineState:impl_->pso_residual];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_proj_out offset:0 atIndex:1];
        [enc setBytes:&total_hidden length:sizeof(int32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total_hidden), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      if (compute_last_logits) {
        NSUInteger last_offset =
            static_cast<NSUInteger>(M - 1) * static_cast<NSUInteger>(hidden) * sizeof(float);
        [enc setComputePipelineState:impl_->pso_rmsnorm];
        [enc setBuffer:impl_->buf_x offset:last_offset atIndex:0];
        [enc setBuffer:shard(impl_->final_norm.shard_idx)
                offset:impl_->final_norm.byte_offset
               atIndex:1];
        [enc setBuffer:impl_->buf_norm offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc setBytes:&impl_->final_norm.is_f16 length:sizeof(int32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear(enc, impl_->lm_head, impl_->buf_norm, 0, impl_->buf_logits, vocab, hidden, 1);

        if (greedy) {
          [enc setComputePipelineState:impl_->pso_argmax];
          [enc setBuffer:impl_->buf_logits offset:0 atIndex:0];
          [enc setBuffer:impl_->buf_argmax offset:0 atIndex:1];
          [enc setBytes:&vocab length:sizeof(int32_t) atIndex:2];
          [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
      }

      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
    };

    // 2. Prefill prompt tokens in chunks of up to kPrefillChunkMax (64)
    auto t_prefill0 = Clock::now();
    int32_t pos = 0;
    const int32_t total_prompt = static_cast<int32_t>(prompt_tokens.size());
    while (pos < total_prompt) {
      int32_t chunk = std::min(kPrefillChunkMax, total_prompt - pos);
      bool is_last_chunk = (pos + chunk == total_prompt);
      run_forward_batch(prompt_tokens.data() + pos, chunk, pos, is_last_chunk);
      pos += chunk;
    }
    auto t_prefill1 = Clock::now();
    metrics.prefill_gpu_ms = ElapsedMs(t_prefill0, t_prefill1);

    if (score != nullptr) {
      const float* logits = static_cast<const float*>([impl_->buf_logits contents]);
      try {
        *score = kinfer::rerank::RelevanceScore(
            logits[tokenizer_.TokenId("yes")], logits[tokenizer_.TokenId("no")]);
      } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
      }
      metrics.total_ms = ElapsedMs(t_total_start, Clock::now());
      if (metrics.prefill_gpu_ms > 0.0) {
        metrics.input_tokens_per_sec =
            static_cast<double>(metrics.prompt_tokens) / (metrics.prefill_gpu_ms / 1000.0);
      }
      if (metrics_out) *metrics_out = metrics;
      return true;
    }

    std::mt19937 rng(42);
    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(max_new_tokens));

    auto is_stop_token = [&](int32_t tok) -> bool {
      return std::find(config_.stop_token_ids.begin(), config_.stop_token_ids.end(), tok) !=
             config_.stop_token_ids.end();
    };

    auto sample_next = [&]() -> int32_t {
      if (greedy) {
        return *static_cast<const int32_t*>([impl_->buf_argmax contents]);
      }

      const float* logits = static_cast<const float*>([impl_->buf_logits contents]);
      std::memcpy(
          impl_->host_logits.data(), logits, static_cast<size_t>(vocab) * sizeof(float));
      for (int32_t prev : generated) {
        if (prev >= 0 && prev < vocab) {
          float& v = impl_->host_logits[static_cast<size_t>(prev)];
          v = (v > 0.0f) ? (v / 1.1f) : (v * 1.1f);
        }
      }

      const int k = std::min(40, vocab);
      std::vector<int32_t> indices(static_cast<size_t>(vocab));
      for (int32_t i = 0; i < vocab; ++i) indices[static_cast<size_t>(i)] = i;
      std::partial_sort(
          indices.begin(), indices.begin() + k, indices.end(),
          [&](int32_t a, int32_t b) {
            return impl_->host_logits[static_cast<size_t>(a)] >
                   impl_->host_logits[static_cast<size_t>(b)];
          });

      float max_l = impl_->host_logits[static_cast<size_t>(indices[0])];
      std::vector<float> probs(static_cast<size_t>(k));
      for (int i = 0; i < k; ++i) {
        probs[static_cast<size_t>(i)] = std::exp(
            (impl_->host_logits[static_cast<size_t>(indices[static_cast<size_t>(i)])] - max_l) /
            temperature);
      }
      std::discrete_distribution<int> dist(probs.begin(), probs.end());
      return indices[static_cast<size_t>(dist(rng))];
    };

    // 3. First token selection -> completes TTFT!
    int32_t first_tok = sample_next();
    auto t_ttft = Clock::now();
    metrics.first_token_sample_ms = ElapsedMs(t_prefill1, t_ttft);
    metrics.ttft_ms = ElapsedMs(t_total_start, t_ttft);

    auto t_decode0 = Clock::now();
    int32_t decode_steps = 0;
    if (!is_stop_token(first_tok)) {
      generated.push_back(first_tok);
      int32_t cur_tok = first_tok;
      for (int32_t step = 1; step < max_new_tokens && pos < config_.max_seq_len; ++step) {
        run_forward_batch(&cur_tok, 1, pos, true);
        ++pos;
        ++decode_steps;
        int32_t next_tok = sample_next();
        if (is_stop_token(next_tok)) {
          break;
        }
        generated.push_back(next_tok);
        cur_tok = next_tok;
      }
    }
    auto t_decode1 = Clock::now();
    metrics.decode_steps = decode_steps;
    metrics.decode_ms = ElapsedMs(t_decode0, t_decode1);
    metrics.generated_tokens = static_cast<int32_t>(generated.size());

    // 4. Detokenize
    auto t_detok0 = Clock::now();
    *reply = tokenizer_.Decode(generated);
    size_t first = reply->find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      reply->clear();
    } else {
      size_t last = reply->find_last_not_of(" \t\r\n");
      *reply = reply->substr(first, last - first + 1);
    }
    auto t_end = Clock::now();
    metrics.detokenize_ms = ElapsedMs(t_detok0, t_end);
    metrics.total_ms = ElapsedMs(t_total_start, t_end);

    if (metrics.prefill_gpu_ms > 0.0) {
      metrics.input_tokens_per_sec =
          static_cast<double>(metrics.prompt_tokens) / (metrics.prefill_gpu_ms / 1000.0);
    }
    if (metrics.ttft_ms > 0.0) {
      metrics.ttft_tokens_per_sec =
          static_cast<double>(metrics.prompt_tokens) / (metrics.ttft_ms / 1000.0);
    }
    if (metrics.decode_steps > 0 && metrics.decode_ms > 0.0) {
      metrics.output_tokens_per_sec =
          static_cast<double>(metrics.decode_steps) / (metrics.decode_ms / 1000.0);
    }

    if (metrics_out) {
      *metrics_out = metrics;
    }
    return true;
  }
}

bool MetalLlmEngine::Embed(
    const std::string& text, std::vector<float>* embedding, std::string* err,
    InferenceMetrics* metrics_out) {
  if (!embedding) {
    if (err) *err = "embedding output pointer is null";
    return false;
  }
  std::lock_guard<std::mutex> lock(infer_mu_);

  @autoreleasepool {
    auto t_total_start = Clock::now();
    InferenceMetrics metrics{};

    auto t_tok0 = Clock::now();
    // Embeddings use raw text (no chat template).
    std::string formatted = text;
    if (formatted.rfind("RAW:", 0) == 0) {
      formatted = formatted.substr(4);
    }
    std::vector<int32_t> prompt_tokens = tokenizer_.Encode(formatted);
    if (prompt_tokens.empty()) {
      // Fall back to a single unknown/pad-like encode of a space so we still return a vector.
      prompt_tokens = tokenizer_.Encode(" ");
    }
    if (prompt_tokens.empty()) {
      if (err) *err = "Tokenizer produced 0 tokens for embedding input";
      return false;
    }
    int32_t max_prompt = std::max(1, config_.max_seq_len - 4);
    if (static_cast<int32_t>(prompt_tokens.size()) > max_prompt) {
      prompt_tokens.erase(
          prompt_tokens.begin(),
          prompt_tokens.end() - static_cast<ptrdiff_t>(max_prompt));
    }
    auto t_tok1 = Clock::now();
    metrics.prompt_tokens = static_cast<int32_t>(prompt_tokens.size());
    metrics.tokenize_ms = ElapsedMs(t_tok0, t_tok1);

    const int32_t hidden = config_.hidden_size;
    const int32_t inter = config_.intermediate_size;
    const int32_t q_dim = config_.q_dim();
    const int32_t kv_dim = config_.kv_dim();
    const int32_t head_dim = config_.head_dim();
    const int32_t q_heads = config_.num_attention_heads;
    const int32_t kv_heads = config_.num_key_value_heads;
    const float eps = config_.rms_norm_eps;
    const uint64_t layer_kv_stride =
        static_cast<uint64_t>(config_.max_seq_len) * static_cast<uint64_t>(kv_dim);

    auto shard = [&](uint16_t idx) -> id<MTLBuffer> { return impl_->weight_shards[idx]; };

    auto encode_linear = [&](id<MTLComputeCommandEncoder> enc, const LinearWeight& w,
                             id<MTLBuffer> x_buf, NSUInteger x_byte_offset, id<MTLBuffer> y_buf,
                             int32_t rows, int32_t cols, int32_t M) {
      NSUInteger row_groups = static_cast<NSUInteger>((rows + 3) / 4);
      NSUInteger m_groups = static_cast<NSUInteger>((M + 7) / 8);
      if (w.quant_bits == 4) {
        [enc setComputePipelineState:impl_->pso_matmul_q4];
        [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
        [enc setBuffer:shard(w.scales.shard_idx) offset:w.scales.byte_offset atIndex:1];
        [enc setBuffer:shard(w.biases.shard_idx) offset:w.biases.byte_offset atIndex:2];
        [enc setBuffer:x_buf offset:x_byte_offset atIndex:3];
        [enc setBuffer:y_buf offset:0 atIndex:4];
        [enc setBytes:&rows length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&cols length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:7];
        [enc setBytes:&w.scales.is_f16 length:sizeof(int32_t) atIndex:8];
      } else if (w.quant_bits == 8) {
        [enc setComputePipelineState:impl_->pso_matmul_q8];
        [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
        [enc setBuffer:shard(w.scales.shard_idx) offset:w.scales.byte_offset atIndex:1];
        [enc setBuffer:shard(w.biases.shard_idx) offset:w.biases.byte_offset atIndex:2];
        [enc setBuffer:x_buf offset:x_byte_offset atIndex:3];
        [enc setBuffer:y_buf offset:0 atIndex:4];
        [enc setBytes:&rows length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&cols length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:7];
        [enc setBytes:&w.scales.is_f16 length:sizeof(int32_t) atIndex:8];
      } else {
        [enc setComputePipelineState:impl_->pso_matmul_dense];
        [enc setBuffer:shard(w.weight.shard_idx) offset:w.weight.byte_offset atIndex:0];
        [enc setBuffer:x_buf offset:x_byte_offset atIndex:1];
        [enc setBuffer:y_buf offset:0 atIndex:2];
        [enc setBytes:&rows length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&cols length:sizeof(int32_t) atIndex:4];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&w.weight.is_f16 length:sizeof(int32_t) atIndex:6];
      }
      [enc dispatchThreadgroups:MTLSizeMake(row_groups, m_groups, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };

    auto run_forward_embed_chunk = [&](const int32_t* tok_ptr, int32_t M, int32_t start_pos) {
      std::memcpy([impl_->buf_tokens contents], tok_ptr, static_cast<size_t>(M) * sizeof(int32_t));

      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

      const auto& emb = impl_->embed_tokens;
      if (emb.quant_bits == 4) {
        [enc setComputePipelineState:impl_->pso_embed_q4];
        [enc setBuffer:impl_->buf_tokens offset:0 atIndex:0];
        [enc setBuffer:shard(emb.weight.shard_idx) offset:emb.weight.byte_offset atIndex:1];
        [enc setBuffer:shard(emb.scales.shard_idx) offset:emb.scales.byte_offset atIndex:2];
        [enc setBuffer:shard(emb.biases.shard_idx) offset:emb.biases.byte_offset atIndex:3];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:4];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&emb.scales.is_f16 length:sizeof(int32_t) atIndex:7];
      } else if (emb.quant_bits == 8) {
        [enc setComputePipelineState:impl_->pso_embed_q8];
        [enc setBuffer:impl_->buf_tokens offset:0 atIndex:0];
        [enc setBuffer:shard(emb.weight.shard_idx) offset:emb.weight.byte_offset atIndex:1];
        [enc setBuffer:shard(emb.scales.shard_idx) offset:emb.scales.byte_offset atIndex:2];
        [enc setBuffer:shard(emb.biases.shard_idx) offset:emb.biases.byte_offset atIndex:3];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:4];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&emb.scales.is_f16 length:sizeof(int32_t) atIndex:7];
      } else {
        [enc setComputePipelineState:impl_->pso_embed_dense];
        [enc setBuffer:impl_->buf_tokens offset:0 atIndex:0];
        [enc setBuffer:shard(emb.weight.shard_idx) offset:emb.weight.byte_offset atIndex:1];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:4];
        [enc setBytes:&emb.weight.is_f16 length:sizeof(int32_t) atIndex:5];
      }
      [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(hidden),
                                       static_cast<NSUInteger>(M), 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      const int32_t total_hidden = M * hidden;
      const int32_t total_inter = M * inter;
      const int32_t rope_pairs = q_heads * (head_dim / 2);

      for (int32_t l = 0; l < config_.num_hidden_layers; ++l) {
        const auto& lw = impl_->layers[static_cast<size_t>(l)];
        uint64_t kv_layer_offset = static_cast<uint64_t>(l) * layer_kv_stride;

        [enc setComputePipelineState:impl_->pso_rmsnorm];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:shard(lw.input_layernorm.shard_idx)
                offset:lw.input_layernorm.byte_offset
               atIndex:1];
        [enc setBuffer:impl_->buf_norm offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc setBytes:&lw.input_layernorm.is_f16 length:sizeof(int32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear(enc, lw.q_proj, impl_->buf_norm, 0, impl_->buf_q, q_dim, hidden, M);
        encode_linear(enc, lw.k_proj, impl_->buf_norm, 0, impl_->buf_k, kv_dim, hidden, M);
        encode_linear(enc, lw.v_proj, impl_->buf_norm, 0, impl_->buf_v, kv_dim, hidden, M);

        if (config_.has_qk_norm) {
          [enc setComputePipelineState:impl_->pso_head_rmsnorm];
          [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
          [enc setBuffer:shard(lw.q_norm.shard_idx) offset:lw.q_norm.byte_offset atIndex:1];
          [enc setBytes:&q_heads length:sizeof(int32_t) atIndex:2];
          [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:3];
          [enc setBytes:&eps length:sizeof(float) atIndex:4];
          [enc setBytes:&lw.q_norm.is_f16 length:sizeof(int32_t) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(q_heads),
                                                static_cast<NSUInteger>(M), 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

          [enc setComputePipelineState:impl_->pso_head_rmsnorm];
          [enc setBuffer:impl_->buf_k offset:0 atIndex:0];
          [enc setBuffer:shard(lw.k_norm.shard_idx) offset:lw.k_norm.byte_offset atIndex:1];
          [enc setBytes:&kv_heads length:sizeof(int32_t) atIndex:2];
          [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:3];
          [enc setBytes:&eps length:sizeof(float) atIndex:4];
          [enc setBytes:&lw.k_norm.is_f16 length:sizeof(int32_t) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(kv_heads),
                                                static_cast<NSUInteger>(M), 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc setComputePipelineState:impl_->pso_rope_kv];
        [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_k offset:0 atIndex:1];
        [enc setBuffer:impl_->buf_v offset:0 atIndex:2];
        [enc setBuffer:impl_->buf_k_cache offset:0 atIndex:3];
        [enc setBuffer:impl_->buf_v_cache offset:0 atIndex:4];
        [enc setBuffer:impl_->buf_rope_freqs offset:0 atIndex:5];
        [enc setBytes:&q_heads length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&kv_heads length:sizeof(int32_t) atIndex:7];
        [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:8];
        [enc setBytes:&start_pos length:sizeof(int32_t) atIndex:9];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:10];
        [enc setBytes:&kv_layer_offset length:sizeof(uint64_t) atIndex:11];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(rope_pairs),
                                         static_cast<NSUInteger>(M), 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        const bool flash_attn = (M >= 8) && (head_dim <= 128) && (head_dim % 8 == 0);
        [enc setComputePipelineState:flash_attn ? impl_->pso_attn_flash : impl_->pso_attn];
        [enc setBuffer:impl_->buf_q offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_k_cache offset:0 atIndex:1];
        [enc setBuffer:impl_->buf_v_cache offset:0 atIndex:2];
        [enc setBuffer:impl_->buf_attn_out offset:0 atIndex:3];
        [enc setBytes:&q_heads length:sizeof(int32_t) atIndex:4];
        [enc setBytes:&kv_heads length:sizeof(int32_t) atIndex:5];
        [enc setBytes:&head_dim length:sizeof(int32_t) atIndex:6];
        [enc setBytes:&start_pos length:sizeof(int32_t) atIndex:7];
        [enc setBytes:&kv_layer_offset length:sizeof(uint64_t) atIndex:8];
        [enc setBytes:&M length:sizeof(int32_t) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(q_heads),
                                              static_cast<NSUInteger>(flash_attn ? (M + 7) / 8 : M), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_linear(enc, lw.o_proj, impl_->buf_attn_out, 0, impl_->buf_proj_out, hidden, q_dim, M);

        [enc setComputePipelineState:impl_->pso_residual];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_proj_out offset:0 atIndex:1];
        [enc setBytes:&total_hidden length:sizeof(int32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total_hidden), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:impl_->pso_rmsnorm];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:shard(lw.post_attention_layernorm.shard_idx)
                offset:lw.post_attention_layernorm.byte_offset
               atIndex:1];
        [enc setBuffer:impl_->buf_norm offset:0 atIndex:2];
        [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
        [enc setBytes:&eps length:sizeof(float) atIndex:4];
        [enc setBytes:&lw.post_attention_layernorm.is_f16 length:sizeof(int32_t) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        encode_linear(enc, lw.gate_proj, impl_->buf_norm, 0, impl_->buf_gate, inter, hidden, M);
        encode_linear(enc, lw.up_proj, impl_->buf_norm, 0, impl_->buf_up, inter, hidden, M);

        [enc setComputePipelineState:impl_->pso_swiglu];
        [enc setBuffer:impl_->buf_gate offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_up offset:0 atIndex:1];
        [enc setBuffer:impl_->buf_mlp_hidden offset:0 atIndex:2];
        [enc setBytes:&total_inter length:sizeof(int32_t) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total_inter), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_linear(enc, lw.down_proj, impl_->buf_mlp_hidden, 0, impl_->buf_proj_out, hidden, inter, M);

        [enc setComputePipelineState:impl_->pso_residual];
        [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
        [enc setBuffer:impl_->buf_proj_out offset:0 atIndex:1];
        [enc setBytes:&total_hidden length:sizeof(int32_t) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(total_hidden), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // Final RMSNorm over all positions in this chunk → buf_norm [M, hidden]
      [enc setComputePipelineState:impl_->pso_rmsnorm];
      [enc setBuffer:impl_->buf_x offset:0 atIndex:0];
      [enc setBuffer:shard(impl_->final_norm.shard_idx)
              offset:impl_->final_norm.byte_offset
             atIndex:1];
      [enc setBuffer:impl_->buf_norm offset:0 atIndex:2];
      [enc setBytes:&hidden length:sizeof(int32_t) atIndex:3];
      [enc setBytes:&eps length:sizeof(float) atIndex:4];
      [enc setBytes:&impl_->final_norm.is_f16 length:sizeof(int32_t) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(M), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc endEncoding];
      [cmd commit];
      [cmd waitUntilCompleted];
    };

    std::vector<double> acc(static_cast<size_t>(hidden), 0.0);
    int32_t token_count = 0;

    auto t_prefill0 = Clock::now();
    int32_t pos = 0;
    const int32_t total_prompt = static_cast<int32_t>(prompt_tokens.size());
    while (pos < total_prompt) {
      int32_t chunk = std::min(kPrefillChunkMax, total_prompt - pos);
      run_forward_embed_chunk(prompt_tokens.data() + pos, chunk, pos);
      const float* norms = static_cast<const float*>([impl_->buf_norm contents]);
      for (int32_t t = 0; t < chunk; ++t) {
        const float* row = norms + static_cast<size_t>(t) * static_cast<size_t>(hidden);
        for (int32_t h = 0; h < hidden; ++h) {
          acc[static_cast<size_t>(h)] += static_cast<double>(row[h]);
        }
      }
      token_count += chunk;
      pos += chunk;
    }
    auto t_prefill1 = Clock::now();
    metrics.prefill_gpu_ms = ElapsedMs(t_prefill0, t_prefill1);

    embedding->assign(static_cast<size_t>(hidden), 0.0f);
    if (token_count > 0) {
      double inv = 1.0 / static_cast<double>(token_count);
      double norm_sq = 0.0;
      for (int32_t h = 0; h < hidden; ++h) {
        double v = acc[static_cast<size_t>(h)] * inv;
        (*embedding)[static_cast<size_t>(h)] = static_cast<float>(v);
        norm_sq += v * v;
      }
      double norm = std::sqrt(norm_sq);
      if (norm > 1e-12) {
        float inv_n = static_cast<float>(1.0 / norm);
        for (float& v : *embedding) v *= inv_n;
      }
    }

    auto t_end = Clock::now();
    metrics.total_ms = ElapsedMs(t_total_start, t_end);
    metrics.generated_tokens = 0;
    if (metrics.prefill_gpu_ms > 0.0) {
      metrics.input_tokens_per_sec =
          static_cast<double>(metrics.prompt_tokens) / (metrics.prefill_gpu_ms / 1000.0);
    }
    if (metrics_out) *metrics_out = metrics;
    return true;
  }
}

}  // namespace triton::backend::metal
