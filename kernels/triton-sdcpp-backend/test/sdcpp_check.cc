// Generates one image through the sdcpp engine and writes it as PNG.
//
//   sdcpp_check <diffusion_model> <vae> <llm> [prompt] [width] [height] [steps] [seed] [out.png]
//
// Used to prove the engine on real weights without a Triton server, and to A/B
// model files or quantizations against a fixed prompt and seed.

#include <cstdio>
#include <cstdlib>
#include <string>

#include "sdcpp_engine.h"

namespace {

void PrintUsage(const char* argv0) {
  std::fprintf(
      stderr,
      "usage: %s <diffusion_model> <vae> <llm> [prompt] [width] [height] [steps] [seed] [out.png]\n"
      "  prompt defaults to \"a lovely cat\"\n"
      "  width/height default to 1024, steps to 4, seed to 0, out.png to out.png\n",
      argv0);
}

bool WriteFile(const std::string& path, const std::string& bytes) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) return false;
  const size_t written = std::fwrite(bytes.data(), 1, bytes.size(), f);
  std::fclose(f);
  return written == bytes.size();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    PrintUsage(argv[0]);
    return 2;
  }

  kinfer::sdcpp::SdConfig config;
  config.diffusion_model = argv[1];
  config.vae = argv[2];
  config.llm = argv[3];

  kinfer::sdcpp::ImageRequest request;
  request.prompt = argc > 4 ? argv[4] : "a lovely cat";
  request.width = argc > 5 ? std::atoi(argv[5]) : 1024;
  request.height = argc > 6 ? std::atoi(argv[6]) : 1024;
  request.steps = argc > 7 ? std::atoi(argv[7]) : 4;
  request.seed = argc > 8 ? std::atoll(argv[8]) : 0;
  const std::string out_path = argc > 9 ? argv[9] : "out.png";

  kinfer::sdcpp::SdcppEngine engine;
  std::string err;
  if (!engine.Initialize(config, "", &err)) {
    std::printf("FAIL initialize: %s\n", err.c_str());
    return 1;
  }
  std::printf(
      "loaded: %s on %s (context %d ms)\n", engine.model_version().c_str(),
      engine.device_name().c_str(), static_cast<int>(engine.load_metrics().ctx_create_ms));

  kinfer::sdcpp::ImageMetrics metrics;
  std::string png;
  if (!engine.GenerateImage(request, &png, &metrics, &err)) {
    std::printf("FAIL generate: %s\n", err.c_str());
    return 1;
  }
  if (!WriteFile(out_path, png)) {
    std::printf("FAIL write %s\n", out_path.c_str());
    return 1;
  }

  std::printf(
      "%dx%d in %d steps, seed %lld: %.0f ms total (%.0f ms/step), %zu bytes PNG -> %s\n",
      metrics.width, metrics.height, metrics.steps, static_cast<long long>(metrics.seed),
      metrics.total_ms, metrics.steps > 0 ? metrics.total_ms / metrics.steps : 0.0, png.size(),
      out_path.c_str());
  return 0;
}
