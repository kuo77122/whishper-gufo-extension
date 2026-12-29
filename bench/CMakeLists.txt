cmake_minimum_required(VERSION 3.20)
project(whisper_encoder_bench LANGUAGES CXX)

set(GUFO_SOURCE_DIR "" CACHE PATH "Gufo v0.45.0 source checkout")
set(GUFO_PORTABLE_DIR "" CACHE PATH "Gufo v0.45.0 portable release root")
set(GUFO_NPU_DIR "${GUFO_SOURCE_DIR}/src/platform/npu")
set(GUFO_NPU_MODULE "${GUFO_PORTABLE_DIR}/bin/lib/gufo/libgufo_npu_xrt.so")
set(GUFO_NPU_DESIGNS "${GUFO_PORTABLE_DIR}/bin/share/gufo/npu")
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  message(FATAL_ERROR "This benchmark requires the Linux x86-64 Gufo NPU runtime")
endif()
if(NOT EXISTS "${GUFO_NPU_DIR}/bfp_gemm.cpp" OR NOT EXISTS "${GUFO_NPU_MODULE}"
   OR NOT EXISTS "${GUFO_NPU_DESIGNS}/bfpgemm/bfpgemm.xclbin")
  message(FATAL_ERROR "Set GUFO_SOURCE_DIR and GUFO_PORTABLE_DIR to matched Gufo v0.45.0 artifacts")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Threads REQUIRED)
# Use Gufo's platform target without building its full runtime or extension registry.
function(add_gufo_platform)
  set(PROJECT_SOURCE_DIR "${GUFO_SOURCE_DIR}")
  add_subdirectory("${GUFO_SOURCE_DIR}/src/platform/os" gufo-platform EXCLUDE_FROM_ALL)
endfunction()
add_gufo_platform()

add_library(gufo_bfpgemm STATIC
  "${GUFO_NPU_DIR}/bfp_gemm.cpp"
  "${GUFO_NPU_DIR}/common.cpp"
  "${GUFO_NPU_DIR}/host_ops.cpp"
  "${GUFO_NPU_DIR}/probe.cpp"
  "${GUFO_NPU_DIR}/q8_gemm.cpp"
  "${GUFO_NPU_DIR}/xrt.cpp")
set_source_files_properties("${GUFO_NPU_DIR}/host_ops.cpp"
  PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-O3")
target_include_directories(gufo_bfpgemm PUBLIC
  "${GUFO_SOURCE_DIR}/include" "${GUFO_SOURCE_DIR}")
target_compile_definitions(gufo_bfpgemm PRIVATE
  "GUFO_NPU_XRT_BUILD_MODULE=\"${GUFO_NPU_MODULE}\""
  "GUFO_NPU_BUILD_DESIGNS=\"${GUFO_NPU_DESIGNS}\"")
target_link_libraries(gufo_bfpgemm PUBLIC gufo_platform)

foreach(bench IN ITEMS encoder_block attention joint_context decoder_step npu_encoder_attention encoder_cascade xdna2_attention_trace)
  add_executable(${bench} ${bench}.cpp)
  target_compile_options(${bench} PRIVATE -march=native -Wall -Wextra -Wpedantic)
  target_include_directories(${bench} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
  target_link_libraries(${bench} PRIVATE gufo_bfpgemm)
endforeach()

add_executable(encoder_block_short encoder_block.cpp)
target_compile_definitions(encoder_block_short PRIVATE WHISPER_BENCH_SHORT_WINDOW)
target_compile_options(encoder_block_short PRIVATE -march=native -Wall -Wextra -Wpedantic)
target_include_directories(encoder_block_short PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
target_link_libraries(encoder_block_short PRIVATE gufo_bfpgemm)

option(WHISPER_BENCH_ENCODER_CONTEXT "Build the shared encoder context experiment" OFF)
if(WHISPER_BENCH_ENCODER_CONTEXT)
  # Patch a build-local copy; the Gufo checkout and production extension stay untouched.
  set(bfp_context "${CMAKE_CURRENT_BINARY_DIR}/bfp_context")
  file(MAKE_DIRECTORY "${bfp_context}/src/platform/npu")
  foreach(file IN ITEMS bfp_gemm.cpp bfp_gemm.hpp)
    configure_file("${GUFO_NPU_DIR}/${file}" "${bfp_context}/src/platform/npu/${file}" COPYONLY)
  endforeach()
  set(context_patch "${CMAKE_CURRENT_SOURCE_DIR}/patches/gufo-v0.45.0-bfp-context.patch")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${context_patch}")
  execute_process(COMMAND patch --batch -p1 -i "${context_patch}"
                  WORKING_DIRECTORY "${bfp_context}" COMMAND_ERROR_IS_FATAL ANY)
  add_executable(encoder_context encoder_context.cpp "${bfp_context}/src/platform/npu/bfp_gemm.cpp")
  target_include_directories(encoder_context BEFORE PRIVATE "${bfp_context}" "${CMAKE_CURRENT_LIST_DIR}/../src")
  target_compile_options(encoder_context PRIVATE -march=native -Wall -Wextra -Wpedantic)
  target_link_libraries(encoder_context PRIVATE gufo_bfpgemm)
  add_executable(encoder_block_warm encoder_block.cpp "${bfp_context}/src/platform/npu/bfp_gemm.cpp")
  target_include_directories(encoder_block_warm BEFORE PRIVATE "${bfp_context}" "${CMAKE_CURRENT_LIST_DIR}/../src")
  target_compile_options(encoder_block_warm PRIVATE -march=native -Wall -Wextra -Wpedantic)
  target_compile_definitions(encoder_block_warm PRIVATE WHISPER_BENCH_WARM_CASCADE)
  target_link_libraries(encoder_block_warm PRIVATE gufo_bfpgemm)
  set(bfp_roofline "${CMAKE_CURRENT_BINARY_DIR}/bfp_roofline")
  file(MAKE_DIRECTORY "${bfp_roofline}/src/platform/npu")
  foreach(file IN ITEMS bfp_gemm.cpp bfp_gemm.hpp)
    configure_file("${bfp_context}/src/platform/npu/${file}" "${bfp_roofline}/src/platform/npu/${file}" COPYONLY)
  endforeach()
  set(roofline_patch "${CMAKE_CURRENT_SOURCE_DIR}/xdna2_gemm_diagnostics.patch")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${roofline_patch}")
  execute_process(COMMAND patch --batch -p1 -i "${roofline_patch}"
                  WORKING_DIRECTORY "${bfp_roofline}" COMMAND_ERROR_IS_FATAL ANY)
  add_executable(xdna2_gemm_roofline xdna2_gemm_roofline.cpp "${bfp_roofline}/src/platform/npu/bfp_gemm.cpp")
  target_include_directories(xdna2_gemm_roofline BEFORE PRIVATE "${bfp_roofline}" "${CMAKE_CURRENT_LIST_DIR}/../src")
  target_compile_options(xdna2_gemm_roofline PRIVATE -march=native -Wall -Wextra -Wpedantic)
  target_link_libraries(xdna2_gemm_roofline PRIVATE gufo_bfpgemm ${CMAKE_DL_LIBS})
  add_executable(xdna2_switch_matrix xdna2_switch_matrix.cpp "${bfp_roofline}/src/platform/npu/bfp_gemm.cpp")
  target_include_directories(xdna2_switch_matrix BEFORE PRIVATE "${bfp_roofline}" "${CMAKE_CURRENT_LIST_DIR}/../src")
  target_compile_options(xdna2_switch_matrix PRIVATE -march=native -Wall -Wextra -Wpedantic)
  target_link_libraries(xdna2_switch_matrix PRIVATE gufo_bfpgemm ${CMAKE_DL_LIBS})
  add_executable(xdna2_switch_stack encoder_block.cpp "${bfp_roofline}/src/platform/npu/bfp_gemm.cpp")
  target_include_directories(xdna2_switch_stack BEFORE PRIVATE "${bfp_roofline}" "${CMAKE_CURRENT_LIST_DIR}/../src")
  target_compile_options(xdna2_switch_stack PRIVATE -march=native -Wall -Wextra -Wpedantic)
  target_compile_definitions(xdna2_switch_stack PRIVATE WHISPER_BENCH_XDNA2_SWITCH_STACK)
  target_link_libraries(xdna2_switch_stack PRIVATE gufo_bfpgemm ${CMAKE_DL_LIBS})
endif()

option(WHISPER_BENCH_HIP "Build the gfx1151 ROCm/HIP decoder probes" OFF)
if(WHISPER_BENCH_HIP)
  enable_language(HIP)
  find_package(hip CONFIG REQUIRED)
  add_executable(hip_projection hip_projection.cpp hip_projection.hip)
  add_executable(hip_decoder_fixture hip_decoder_fixture.hip)
  foreach(probe IN ITEMS hip_projection hip_decoder_fixture)
    # The single HIP translation unit embeds its device image. Link through the
    # host C++ compiler, as for the other standalone Gufo probes.
    set_target_properties(${probe} PROPERTIES LINKER_LANGUAGE CXX
      HIP_STANDARD 20 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES gfx1151)
    target_include_directories(${probe} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
    target_link_libraries(${probe} PRIVATE gufo_bfpgemm hip::host)
  endforeach()
endif()

# Optional experiment with AMD's pinned prebuilt fused kernel. Neither the
# default Gufo benches nor the extension link FastFlowLM's inference engine.
set(AMD_FLM_SOURCE_DIR "" CACHE PATH "FastFlowLM v1.0.16 source tree (fused experiment only)")
set(XRT_INCLUDE_DIR "" CACHE PATH "XRT headers matching the portable Gufo release")
set(XRT_COREUTIL_LIBRARY "" CACHE FILEPATH "libxrt_coreutil.so.2 from the portable Gufo release")
if(AMD_FLM_SOURCE_DIR)
  set(FLM_DLL_HEADERS "${AMD_FLM_SOURCE_DIR}/flm-dev-kit/FLM_DLL/include")
  set(AIEBU_LIBRARY "${AMD_FLM_SOURCE_DIR}/src/lib/xrt/libaiebu.a")
  find_path(UUID_INCLUDE_DIR uuid/uuid.h REQUIRED)
  if(NOT EXISTS "${XRT_INCLUDE_DIR}/xrt/experimental/xrt_elf.h" OR
     NOT EXISTS "${XRT_COREUTIL_LIBRARY}" OR NOT EXISTS "${AIEBU_LIBRARY}")
    message(FATAL_ERROR "Fused attention requires matching XRT headers/coreutil and the v1.0.16 AMD aiebu archive")
  endif()
  add_library(whisper_fused_kernel STATIC fused_attention_sequence.cpp)
  target_compile_features(whisper_fused_kernel PUBLIC cxx_std_23)
  target_include_directories(whisper_fused_kernel SYSTEM PUBLIC "${XRT_INCLUDE_DIR}" "${UUID_INCLUDE_DIR}")
  target_include_directories(whisper_fused_kernel SYSTEM PRIVATE "${FLM_DLL_HEADERS}")
  target_link_libraries(whisper_fused_kernel PUBLIC gufo_bfpgemm "${XRT_COREUTIL_LIBRARY}" PRIVATE "${AIEBU_LIBRARY}")

  add_executable(fused_attention fused_attention.cpp)
  add_executable(encoder_block_fused encoder_block.cpp)
  add_executable(context_probe context_probe.cpp)
  find_library(UUID_LIBRARY NAMES uuid libuuid.so.1 REQUIRED)
  target_link_libraries(context_probe PRIVATE "${UUID_LIBRARY}")
  target_compile_definitions(encoder_block_fused PRIVATE WHISPER_BENCH_FUSED)
  foreach(bench IN ITEMS fused_attention encoder_block_fused context_probe)
    target_compile_options(${bench} PRIVATE -march=native -Wall -Wextra -Wpedantic)
    target_include_directories(${bench} PRIVATE "${CMAKE_CURRENT_LIST_DIR}/../src")
    target_link_libraries(${bench} PRIVATE whisper_fused_kernel)
  endforeach()
endif()
