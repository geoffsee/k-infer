# Rerank tests shared by the Metal and libllama backends.
#   cmake -S kernels/rerank -B build/rerank-test [-DTRITON_HOME=<SDK>]
#   cmake --build build/rerank-test
#   build/rerank-test/rerank_test
#   build/rerank-test/rerank_live_test MODEL_REPO BACKEND_DIR MODEL_NAME
cmake_minimum_required(VERSION 3.25)
project(rerank_tests LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(nlohmann_json REQUIRED)

add_executable(rerank_test rerank_test.cc ../triton-metal-backend/src/bpe_tokenizer.cc)
target_link_libraries(rerank_test PRIVATE nlohmann_json::nlohmann_json)

if(TRITON_HOME)
  find_library(TRITONSERVER_LIBRARY tritonserver PATHS "${TRITON_HOME}/lib" NO_DEFAULT_PATH REQUIRED)
  add_executable(rerank_live_test rerank_live_test.cc)
  target_include_directories(rerank_live_test PRIVATE "${TRITON_HOME}/include")
  target_link_libraries(rerank_live_test PRIVATE "${TRITONSERVER_LIBRARY}")
  set_target_properties(rerank_live_test PROPERTIES BUILD_RPATH "${TRITON_HOME}/lib")
endif()
