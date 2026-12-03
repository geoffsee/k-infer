// Compares the CUDA engine with a Transformers reference (reference.json from k-infer-ref).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>

#include "lfm2_moe_engine.h"

using triton::backend::cuda::Lfm2MoeEngine;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: lfm2_check <model_dir> <reference.json>\n";
    return 2;
  }
  auto t0 = std::chrono::steady_clock::now();
  Lfm2MoeEngine engine;
  std::string err;
  if (!engine.Initialize(argv[1], &err)) {
    std::cerr << "init failed: " << err << "\n";
    return 1;
  }
  const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::cout << "loaded on " << engine.device_name() << " in " << load_s << " s, weights "
            << engine.load_metrics().weight_bytes / (1 << 20) << " MiB\n";

  auto ref = nlohmann::json::parse(std::ifstream(argv[2]));
  bool ok = true;
  for (const auto& r : ref) {
    const std::string prompt = r["prompt"];
    const auto want_ids = r["input_ids"].get<std::vector<int32_t>>();
    const auto got_ids = engine.Tokenize(engine.FormatChat(prompt));
    const bool tok_ok = got_ids == want_ids;

    std::vector<float> logits;
    if (!engine.PrefillLogits(want_ids, &logits, &err)) {
      std::cerr << "prefill failed: " << err << "\n";
      return 1;
    }
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    const auto ref_top = r["top10_ids"].get<std::vector<int32_t>>();
    const auto ref_vals = r["top10_logits"].get<std::vector<float>>();
    std::set<int32_t> ours(order.begin(), order.begin() + 10);
    int overlap = 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < ref_top.size(); ++i) {
      overlap += ours.count(ref_top[i]);
      max_diff = std::max(max_diff, std::fabs(logits[ref_top[i]] - ref_vals[i]));
    }

    std::vector<int32_t> gen;
    const auto want_gen = r["generated_ids"].get<std::vector<int32_t>>();
    if (!engine.GreedyIds(want_ids, int32_t(want_gen.size()), &gen, &err)) {
      std::cerr << "greedy failed: " << err << "\n";
      return 1;
    }
    size_t prefix = 0;
    while (prefix < gen.size() && prefix < want_gen.size() && gen[prefix] == want_gen[prefix]) ++prefix;

    nlohmann::json out = {
        {"prompt", prompt},
        {"tokenization_match", tok_ok},
        {"top1_match", order[0] == ref_top[0]},
        {"top10_overlap", overlap},
        {"max_abs_logit_diff_on_ref_top10", max_diff},
        {"greedy_prefix_match", std::to_string(prefix) + "/" + std::to_string(want_gen.size())},
        {"engine_text", engine.Detokenize(gen)},
    };
    std::cout << out.dump() << "\n";
    ok = ok && tok_ok && order[0] == ref_top[0];
  }

  std::string reply;
  triton::backend::cuda::InferenceMetrics m{};
  if (!engine.GenerateChatReply("What is the capital of France? Answer in one word.", 256, 0.0f, &reply, &err, &m)) {
    std::cerr << "chat failed: " << err << "\n";
    return 1;
  }
  std::cout << nlohmann::json({{"reply", reply},
                               {"prompt_tokens", m.prompt_tokens},
                               {"generated_tokens", m.generated_tokens},
                               {"ttft_ms", m.ttft_ms},
                               {"output_tokens_per_sec", m.output_tokens_per_sec}})
                   .dump()
            << "\n";
  return ok ? 0 : 3;
}
