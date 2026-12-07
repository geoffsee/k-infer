# Backend-neutral scheduler tests. Needs only llama.cpp, so it runs on a CPU build:
#   cmake -S kernels/triton-libllama-backend/test -B build/libllama-test \
#     -DLLAMA_INCLUDE_DIR=... -DGGML_INCLUDE_DIR=... -DLLAMA_LIBRARY=...
#   cmake --build build/libllama-test
#   build/libllama-test/libllama_scheduler_test path/to/small-chat-model.gguf
cmake_minimum_required(VERSION 3.25)
project(libllama_scheduler_test LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_path(LLAMA_INCLUDE_DIR llama.h REQUIRED)
find_path(GGML_INCLUDE_DIR ggml.h REQUIRED)
find_library(LLAMA_LIBRARY llama REQUIRED)
find_package(Threads REQUIRED)
add_executable(libllama_scheduler_test scheduler_test.cc ../scheduler.cc)
target_include_directories(libllama_scheduler_test PRIVATE .. "${LLAMA_INCLUDE_DIR}" "${GGML_INCLUDE_DIR}")
target_link_libraries(libllama_scheduler_test PRIVATE "${LLAMA_LIBRARY}" Threads::Threads)
get_filename_component(LLAMA_LIBRARY_DIR "${LLAMA_LIBRARY}" DIRECTORY)
set_target_properties(libllama_scheduler_test PROPERTIES BUILD_RPATH "${LLAMA_LIBRARY_DIR}")
