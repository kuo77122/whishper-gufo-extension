#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace whisper_turbo {
class Weights;
#ifdef ENGINE_ENABLE_HIP
class HipDecoder;
#endif

class Decoder {
 public:
  static constexpr int kVocab = 51866;
  static constexpr int kPositions = 448;

  // The checkpoint must outlive this decoder (token embedding rows are read
  // on demand). The design directory contains the generated decoder xclbin
  // and its self/cross instruction streams.
  Decoder(gufo::npu::Device& device, Weights& weights,
          const std::filesystem::path& attention_design, bool cpu_attention = false,
          bool cpu_projection = false, bool hip_decoder = false);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  // Project and cache cross K/V for the next transcription window. Resets
  // the causal self cache position. Input is the normalized encoder output.
  void Prepare(std::span<const float> encoder);
  // Append one token and return its FP32 logits, valid until the next call.
  std::span<const float> Step(std::uint32_t token);
  [[nodiscard]] bool UsesSharedContext() const;
  [[nodiscard]] bool UsesCpuAttention() const;
  [[nodiscard]] bool UsesCpuProjection() const;
  [[nodiscard]] bool UsesHip() const;
  [[nodiscard]] const std::string& HipDeviceName() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
#ifdef ENGINE_ENABLE_HIP
  std::unique_ptr<HipDecoder> hip_;
#endif
};
}  // namespace whisper_turbo
