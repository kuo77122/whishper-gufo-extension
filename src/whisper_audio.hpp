#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace whisper_turbo {

struct LogMel {
  std::size_t frames;
  std::vector<float> values;  // [frames, mel_bins], time-major
};

// Mono 16 kHz PCM. Normalizes with the appended silence, but returns content only.
LogMel ComputeLogMel(std::span<const float> pcm16k, std::size_t mel_bins);

}  // namespace whisper_turbo
