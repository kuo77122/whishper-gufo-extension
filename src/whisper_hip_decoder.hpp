#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace whisper_turbo {
class Weights;
enum class DraftModel;

class HipDecoder {
 public:
  HipDecoder(gufo::npu::Device& device, Weights& weights);
  HipDecoder(Weights& weights, int mel_bins, int decoder_layers, int vocab_size);
  ~HipDecoder();
  void Prepare(std::span<const float> encoder);
  void Encode(std::span<const float> window);
  void PrepareResident();
  void EnableSpeculation(DraftModel model, const std::filesystem::path& draft_file, std::size_t block);
  void PrepareDraft(std::span<const float> window);
  std::span<const float> DraftStep(std::uint32_t token);
  std::span<const float> Verify(std::span<const std::uint32_t> tokens);
  void Rewind(std::size_t position);
  std::span<const float> Step(std::uint32_t token);
  const std::string& DeviceName() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace whisper_turbo
