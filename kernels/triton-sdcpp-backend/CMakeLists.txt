cmake_minimum_required(VERSION 3.25)
project(triton_sdcpp LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# stable-diffusion.cpp builds libstable-diffusion.a plus the ggml archives. Point
# SD_CPP_ROOT at that tree; the backend links the archives directly so the
# resulting backend is one self-contained libtriton_sdcpp.so.
if(NOT SD_CPP_ROOT)
  message(FATAL_ERROR "Supply -DSD_CPP_ROOT=<stable-diffusion.cpp checkout with a built libstable-diffusion.a>")
endif()

find_package(nlohmann_json REQUIRED)
find_package(ZLIB REQUIRED)
# ggml-cuda's archive carries device stubs that resolve against the CUDA runtime,
# so the link needs cudart even though this project compiles no .cu files.
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
# ggml-cpu is built with OpenMP, so the final link needs libgomp.
find_package(OpenMP REQUIRED)

find_path(SDCPP_INCLUDE_DIR stable-diffusion.h HINTS "${SD_CPP_ROOT}/include" "${SD_CPP_ROOT}/src" REQUIRED)
# The backend is a shared library, so the component archives must be
# position-independent; build stable-diffusion.cpp with
# -DCMAKE_POSITION_INDEPENDENT_CODE=ON and point SD_CPP_BUILD_DIR at that tree.
set(SD_CPP_BUILD_DIR "${SD_CPP_ROOT}/build" CACHE PATH "stable-diffusion.cpp build directory (PIC build)")
find_library(SDCPP_LIBRARY stable-diffusion HINTS "${SD_CPP_BUILD_DIR}" "${SD_CPP_BUILD_DIR}/bin" REQUIRED)
# ggml contributes the CPU/CUDA kernels the static archive calls into.
find_library(GGML_LIBRARY ggml HINTS "${SD_CPP_BUILD_DIR}/ggml/src" "${SD_CPP_BUILD_DIR}" REQUIRED)
find_library(GGML_BASE_LIBRARY ggml-base HINTS "${SD_CPP_BUILD_DIR}/ggml/src" "${SD_CPP_BUILD_DIR}" REQUIRED)
find_library(GGML_CPU_LIBRARY ggml-cpu HINTS "${SD_CPP_BUILD_DIR}/ggml/src" "${SD_CPP_BUILD_DIR}" REQUIRED)
find_library(GGML_CUDA_LIBRARY ggml-cuda HINTS "${SD_CPP_BUILD_DIR}/ggml/src/ggml-cuda" "${SD_CPP_BUILD_DIR}/ggml/src" REQUIRED)

# sd.cpp vendors WebP/WebM/Opus for media I/O; the archive references them as soon
# as any image or video path is linked in, so link whichever ones the build produced.
foreach(thirdparty_archive webp webpmux sharpyuv webpdemux webm opus)
  string(REPLACE "-" "_" archive_var "SDCPP_TP_${thirdparty_archive}")
  find_library(${archive_var} ${thirdparty_archive}
    HINTS "${SD_CPP_BUILD_DIR}/thirdparty/libwebp" "${SD_CPP_BUILD_DIR}/thirdparty/libwebm"
          "${SD_CPP_BUILD_DIR}/thirdparty/opus" "${SD_CPP_BUILD_DIR}/thirdparty")
endforeach()

add_library(sdcpp_engine STATIC src/sdcpp_engine.cc src/png_writer.cc)
set_target_properties(sdcpp_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(sdcpp_engine PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src" "${SDCPP_INCLUDE_DIR}")
target_compile_options(sdcpp_engine PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
# The ggml archives reference each other in both directions (ggml.a reaches the
# cuda/cpu registry entry points), so they are linked as one rescanning group.
set(GGML_GROUP
  "$<LINK_GROUP:RESCAN,${GGML_LIBRARY},${GGML_BASE_LIBRARY},${GGML_CPU_LIBRARY},${GGML_CUDA_LIBRARY}>")
target_link_libraries(sdcpp_engine PUBLIC "${SDCPP_LIBRARY}" ${GGML_GROUP} ZLIB::ZLIB
                                         CUDA::cudart CUDA::cuda_driver CUDA::cublas CUDA::cublasLt
                                         Threads::Threads OpenMP::OpenMP_C OpenMP::OpenMP_CXX
                                         ${CMAKE_DL_LIBS}
                                         ${SDCPP_TP_webp} ${SDCPP_TP_webpmux} ${SDCPP_TP_sharpyuv}
                                         ${SDCPP_TP_webpdemux} ${SDCPP_TP_webm} ${SDCPP_TP_opus})

# Engine-level check binary: proves the pipeline on real weights without a Triton
# server, so it builds on hosts that have no Triton SDK.
add_executable(sdcpp_check test/sdcpp_check.cc)
target_link_libraries(sdcpp_check PRIVATE sdcpp_engine)

# The Triton backend needs the SDK's headers and libtritonserver.
if(TRITON_HOME)
  # Bundle layouts keep the library in lib/, official SDK/server layouts in
  # lib64/; accept either so one variable describes both.
  find_library(TRITON_SERVER_LIBRARY NAMES tritonserver
    HINTS "${TRITON_HOME}/lib" "${TRITON_HOME}/lib64" REQUIRED)
  add_library(triton_sdcpp SHARED src/triton_sdcpp_backend.cc)
  # Triton loads backends named libtriton_<backend>.so.
  set_target_properties(triton_sdcpp PROPERTIES
    PREFIX "lib"
    OUTPUT_NAME "triton_sdcpp"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../../lib"
  )
  target_compile_definitions(triton_sdcpp PRIVATE _COMPILING_TRITONBACKEND=1)
  target_compile_options(triton_sdcpp PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
  target_include_directories(triton_sdcpp PRIVATE
    "${TRITON_HOME}/include" "${TRITON_HOME}/include/triton/core"
    "${CMAKE_CURRENT_SOURCE_DIR}/../triton-cuda-backend/src"
  )
  target_link_libraries(triton_sdcpp PRIVATE sdcpp_engine nlohmann_json::nlohmann_json
                                            "${TRITON_SERVER_LIBRARY}")
  install(TARGETS triton_sdcpp
    LIBRARY DESTINATION "backends/sdcpp"
    RUNTIME DESTINATION "backends/sdcpp"
  )
else()
  message(STATUS "TRITON_HOME not set: building sdcpp_check only, skipping libtriton_sdcpp.so")
endif()
