#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <functional>
#include <memory>
#include <span>

namespace whisper_turbo {
class Weights;

class Encoder {
 public:
  static constexpr int kWidth = 1280;
  static constexpr int kFrames = 3000;
  static constexpr int kRows = 1500;
  static constexpr int kMelBins = 128;
  // Required XDNA attention dispatch. Input has [1500, Q|K|V] and output
  // [1500,1280] FP32. The caller owns the compiled attention design.
  using Attention = std::function<void(const float*, float*)>;

  Encoder(gufo::npu::Device& device, Weights& weights, Attention attention);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // A post-STFT window, padded to [3000,128]. The returned [1500,1280]
  // normalized state remains valid until the following Encode call.
  std::span<const float> Encode(std::span<const float> window);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace whisper_turbo
