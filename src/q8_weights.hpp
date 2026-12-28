#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace whisper_bench {
inline constexpr int kQ8Block = 32;

template<class Gemm>
inline int UploadQ8(Gemm& gemm, int outputs, int inputs,
                    std::span<const float> weights) {
  std::vector<std::int8_t> codes(weights.size());
  std::vector<float> scales(weights.size() / kQ8Block);
  for (std::size_t b = 0; b < scales.size(); ++b) {
    const float* src = weights.data() + b * kQ8Block;
    float max_abs = 0;
    for (int i = 0; i < kQ8Block; ++i) max_abs = std::max(max_abs, std::abs(src[i]));
    scales[b] = max_abs / 127.0f;
    if (scales[b] == 0) continue;
    auto* dst = codes.data() + b * kQ8Block;
    for (int i = 0; i < kQ8Block; ++i)
      dst[i] = static_cast<std::int8_t>(std::clamp(std::lround(src[i] / scales[b]), -127L, 127L));
  }
  return gemm.Upload(outputs, inputs, codes, scales);
}
}  // namespace whisper_bench
