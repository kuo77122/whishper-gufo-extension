# Reuse the host's XRT when built into Gufo. The external SDK does not expose
# the XRT headers, so an SDK build gets them from the matching XRT installation.
if(NOT TARGET XRT::xrt_coreutil)
  find_path(_whisper_xrt_headers xrt/xrt_bo.h HINTS "$ENV{XILINX_XRT}/include" /opt/xilinx/xrt/include REQUIRED)
  find_library(_whisper_xrt_core xrt_coreutil HINTS "$ENV{XILINX_XRT}/lib" /opt/xilinx/xrt/lib REQUIRED)
  add_library(XRT::xrt_coreutil UNKNOWN IMPORTED)
  set_target_properties(XRT::xrt_coreutil PROPERTIES
    IMPORTED_LOCATION "${_whisper_xrt_core}"
    INTERFACE_INCLUDE_DIRECTORIES "${_whisper_xrt_headers}")
endif()

set(_whisper_hip_source)
set(_whisper_hip_link)
if(TARGET gufo_ext_hip)
  set(_whisper_hip_source src/whisper_hip_decoder.hip)
  set(_whisper_hip_link gufo_ext_hip roc::hipblaslt)
endif()

gufo_extension_target(
  NAME gufo_whisper_turbo
  SOURCES
    src/whisper_audio.cpp
    src/whisper_decode_policy.cpp
    src/whisper_decoder.cpp
    src/whisper_encoder.cpp
    src/whisper_provider.cpp
    src/whisper_text.cpp
    src/whisper_weights.cpp
    ${_whisper_hip_source}
  LINK_LIBRARIES gufo_ext_runtime XRT::xrt_coreutil Threads::Threads ${_whisper_hip_link})

if(TARGET gufo_whisper_turbo)
  target_compile_features(gufo_whisper_turbo PRIVATE cxx_std_23)
  target_compile_options(gufo_whisper_turbo PRIVATE -O3)
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/whisper_turbo)
