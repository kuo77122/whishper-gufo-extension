#pragma once

#include <gufo/ext/experimental/npu.hpp>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace whisper_turbo {

// Single-token Q8 matrix products. Encoder and batched cross-K/V prefill
// have different shapes and continue to use Gufo's NPU projections.
class CpuProjection {
  static constexpr int kBlock = 32, kMaxInputs = 5120;
  struct Matrix {
    int outputs, inputs;
    std::vector<std::int8_t> codes;
    std::vector<float> scale, correction;
  };
  std::vector<Matrix> matrices_;

  // VNNI takes unsigned activations and signed weights. Remove the 128
  // activation offset using the precomputed sum of the block's weights.
  [[gnu::target("avx512vnni,avx512vl,avx2,fma")]]
  static void Multiply(const Matrix& m, const std::uint8_t* x, const float* xs,
                       float* out, std::size_t start, std::size_t end) {
    const int blocks = m.inputs / kBlock;
    for (auto row = start; row < end; ++row) {
      const auto* w = m.codes.data() + row * m.inputs;
      const auto* s = m.scale.data() + row * blocks;
      const auto* c = m.correction.data() + row * blocks;
      auto sum = _mm256_setzero_ps();
      float correction = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const auto xx = _mm256_load_si256(reinterpret_cast<const __m256i*>(x + b * kBlock));
        const auto ww = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + b * kBlock));
        const auto dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xx, ww);
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(s[b] * xs[b]), sum);
        correction += c[b] * xs[b];
      }
      alignas(32) float lanes[8];
      _mm256_store_ps(lanes, sum);
      out[row] = std::accumulate(lanes, lanes + 8, correction);
    }
  }

 public:
  CpuProjection() {
    if (!__builtin_cpu_supports("avx512vnni") || !__builtin_cpu_supports("avx512vl"))
      throw std::runtime_error("Whisper CPU decoder requires AVX-512 VNNI and VL");
  }

  int Upload(int outputs, int inputs, std::span<const std::int8_t> codes, std::span<const float> scale) {
    if (inputs <= 0 || inputs > kMaxInputs || inputs % kBlock || outputs <= 0 ||
        codes.size() != std::size_t(outputs) * inputs || scale.size() != codes.size() / kBlock)
      throw std::invalid_argument("invalid Whisper CPU projection shape");
    Matrix m{outputs, inputs, {codes.begin(), codes.end()}, {scale.begin(), scale.end()},
             std::vector<float>(scale.size())};
    for (std::size_t i = 0; i < scale.size(); ++i) {
      const auto* p = m.codes.data() + i * kBlock;
      m.correction[i] = -128.0f * std::accumulate(p, p + kBlock, 0) * m.scale[i];
    }
    matrices_.push_back(std::move(m));
    return static_cast<int>(matrices_.size() - 1);
  }

  void Run(int id, const float* in, int rows, float* out) const {
    if (rows != 1) throw std::invalid_argument("Whisper CPU projection expects one input row");
    const auto& m = matrices_.at(id);
    alignas(32) std::array<std::uint8_t, kMaxInputs> x;
    std::array<float, kMaxInputs / kBlock> xs;
    for (int b = 0; b < m.inputs / kBlock; ++b) {
      const auto* block = in + b * kBlock;
      float top = 0.0f;
      for (int i = 0; i < kBlock; ++i) top = std::max(top, std::abs(block[i]));
      xs[b] = top / 127.0f;
      const float inv = top > 0.0f ? 127.0f / top : 0.0f;
      for (int i = 0; i < kBlock; ++i)
        x[b * kBlock + i] = static_cast<std::uint8_t>(128 + std::lrint(block[i] * inv));
    }
    gufo::npu::host::ParallelFor(m.outputs, 128, [&](std::size_t begin, std::size_t end) {
      Multiply(m, x.data(), xs.data(), out, begin, end);
    });
  }
};
}  // namespace whisper_turbo
