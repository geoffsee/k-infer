cmake_minimum_required(VERSION 3.25)
project(triton_metal_backend LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT TRITON_HOME)
  message(FATAL_ERROR "Supply -DTRITON_HOME=<verified SDK>; installation uses CMAKE_INSTALL_PREFIX, not the SDK")
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)

find_package(nlohmann_json REQUIRED)

add_library(triton_metal SHARED
  src/triton_metal_backend.mm
  src/metal_llm_engine.mm
  src/metal_diffusion_engine.mm
  src/bpe_tokenizer.cc
)

# Triton loads backends named libtriton_<backend>.so on all non-Windows platforms.
set_target_properties(triton_metal PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "triton_metal"
  SUFFIX ".so"
  POSITION_INDEPENDENT_CODE ON
  INSTALL_RPATH "@loader_path;@loader_path/../../lib"
)

target_compile_definitions(triton_metal PRIVATE _COMPILING_TRITONBACKEND=1)
target_compile_options(triton_metal PRIVATE
  -fobjc-arc
  -O3
  -Wall
  -Wextra
  -Wno-unused-parameter
)

target_include_directories(triton_metal PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  "${TRITON_HOME}/include"
  "${TRITON_HOME}/include/triton/core"
)

target_link_libraries(triton_metal PRIVATE
  "${TRITON_HOME}/lib/libtritonserver.dylib"
  nlohmann_json::nlohmann_json
  "-framework Metal"
  "-framework Foundation"
  "-framework CoreGraphics"
  "-framework ImageIO"
  "-framework UniformTypeIdentifiers"
)

add_executable(triton_metal_bench
  src/triton_metal_bench.cc
)

set_target_properties(triton_metal_bench PROPERTIES
  BUILD_RPATH "${TRITON_HOME}/lib"
  INSTALL_RPATH "@loader_path/../lib"
)

target_compile_options(triton_metal_bench PRIVATE
  -O3
  -Wall
  -Wextra
)

target_include_directories(triton_metal_bench PRIVATE
  "${TRITON_HOME}/include"
  "${TRITON_HOME}/include/triton/core"
)

target_link_libraries(triton_metal_bench PRIVATE
  "${TRITON_HOME}/lib/libtritonserver.dylib"
  nlohmann_json::nlohmann_json
)

install(TARGETS triton_metal
  LIBRARY DESTINATION "backends/metal"
  RUNTIME DESTINATION "backends/metal"
)

# Metal-only kernel test: compiles the engine's MSL at runtime, so it needs no
# Triton runtime or offline Metal toolchain. Includes the shader header directly.
add_executable(triton_metal_attention_test test/attention_test.mm)
target_compile_options(triton_metal_attention_test PRIVATE -fobjc-arc -O2 -Wall -Wextra)
target_link_libraries(triton_metal_attention_test PRIVATE "-framework Metal" "-framework Foundation")

add_executable(k-infer-probe ../native-probe/metal.mm)
target_compile_options(k-infer-probe PRIVATE -fobjc-arc)
target_link_libraries(k-infer-probe PRIVATE "-framework Metal" "-framework Foundation")
install(TARGETS k-infer-probe RUNTIME DESTINATION bin)
