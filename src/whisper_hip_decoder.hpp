#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace whisper_turbo {
class Weights;

class HipDecoder {
 public:
  HipDecoder(gufo::npu::Device& device, Weights& weights);
  HipDecoder(Weights& weights, int mel_bins, int decoder_layers, int vocab_size);
  ~HipDecoder();
  void Prepare(std::span<const float> encoder);
  void Encode(std::span<const float> window);
  void PrepareResident();
  std::span<const float> Step(std::uint32_t token);
  const std::string& DeviceName() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace whisper_turbo
