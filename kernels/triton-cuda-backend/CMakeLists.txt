cmake_minimum_required(VERSION 3.25)
project(triton_cuda_backend LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 121)
endif()

if(NOT TRITON_HOME)
  message(FATAL_ERROR "Supply -DTRITON_HOME=<verified SDK>; installation uses CMAKE_INSTALL_PREFIX, not the SDK")
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)
if(NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "121")
  message(FATAL_ERROR "Only the validated GB10/sm_121 variant is supported")
endif()

find_package(nlohmann_json REQUIRED)
find_package(CUDAToolkit REQUIRED)

# The BPE tokenizer is shared with the Metal backend.
set(SHARED_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../triton-metal-backend/src")

add_library(lfm2_moe_engine STATIC
  src/lfm2_moe_engine.cu
  "${SHARED_SRC}/bpe_tokenizer.cc"
)
set_target_properties(lfm2_moe_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(lfm2_moe_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SHARED_SRC}")
target_compile_options(lfm2_moe_engine PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
)
target_link_libraries(lfm2_moe_engine PUBLIC nlohmann_json::nlohmann_json CUDA::cudart)

add_library(triton_cuda SHARED src/triton_cuda_backend.cc)
# Triton loads backends named libtriton_<backend>.so.
set_target_properties(triton_cuda PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "triton_cuda"
  INSTALL_RPATH "$ORIGIN;$ORIGIN/../../lib"
)
target_compile_definitions(triton_cuda PRIVATE _COMPILING_TRITONBACKEND=1)
target_compile_options(triton_cuda PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
target_include_directories(triton_cuda PRIVATE "${TRITON_HOME}/include" "${TRITON_HOME}/include/triton/core")
target_link_libraries(triton_cuda PRIVATE lfm2_moe_engine "${TRITON_HOME}/lib/libtritonserver.so")

add_executable(lfm2_check src/lfm2_check.cc)
target_link_libraries(lfm2_check PRIVATE lfm2_moe_engine)

# Attention kernel test: builds from the header alone, so it needs neither the
# Triton SDK nor model weights. Compares both kernels with a double-precision
# host reference and reports per-context timings.
add_executable(attention_test test/attention_test.cu)
target_include_directories(attention_test PRIVATE src)
target_compile_options(attention_test PRIVATE -O3)

install(TARGETS triton_cuda
  LIBRARY DESTINATION "backends/cuda"
  RUNTIME DESTINATION "backends/cuda"
)

add_executable(k-infer-probe ../native-probe/cuda.cc)
target_link_libraries(k-infer-probe PRIVATE ${CMAKE_DL_LIBS})
install(TARGETS k-infer-probe RUNTIME DESTINATION bin)

option(K_INFER_LIBLLAMA "Build the libllama backend from the verified SDK" OFF)
if(K_INFER_LIBLLAMA)
  set(LLAMA_INCLUDE_DIR "${TRITON_HOME}/include")
  set(GGML_INCLUDE_DIR "${TRITON_HOME}/include")
  set(LLAMA_LIBRARY "${TRITON_HOME}/lib/libllama.so.1")
  add_subdirectory(../triton-libllama-backend libllama)
  install(TARGETS triton_libllama LIBRARY DESTINATION backends/libllama)
endif()

# Image generation through stable-diffusion.cpp. Needs SD_CPP_ROOT to point at a
# checkout whose CUDA build produced libstable-diffusion.a and the ggml archives.
option(K_INFER_SDCPP "Build the stable-diffusion.cpp image backend" OFF)
if(K_INFER_SDCPP)
  add_subdirectory(../triton-sdcpp-backend sdcpp)
endif()
