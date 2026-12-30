#include "whisper_audio.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>

#include "gufo/ext/experimental/npu.hpp"

namespace whisper_turbo {
namespace {

constexpr std::size_t kWindow = 400;
constexpr std::size_t kHalf = kWindow / 2;
constexpr std::size_t kHop = 160;
constexpr std::size_t kBins = kHalf + 1;
constexpr std::size_t kMaxBands = 128;
constexpr float kLogFloor = -10.0f;
constexpr std::size_t kFrameGrain = 32;
constexpr std::array<std::size_t, 6> kRadices{2, 2, 2, 2, 5, 5};

using Complex = std::complex<double>;
using Spectrum = std::array<Complex, kWindow>;

struct MelBand {
  std::size_t first_bin = 0;
  std::size_t size = 0;
};

struct Tables {
  std::array<float, kWindow> hann;
  Spectrum roots;
  std::array<std::size_t, kWindow> permutation;
  std::array<MelBand, kMaxBands> bands{};
  std::size_t band_count;
  // A frequency bin contributes to at most two adjacent triangular filters.
  std::array<float, 2 * kBins> weights;

  explicit Tables(std::size_t mel_bins) : band_count(mel_bins) {
    for (std::size_t i = 0; i < kWindow; ++i) {
      const double angle = 2.0 * std::numbers::pi * i / kWindow;
      hann[i] = static_cast<float>(0.5 - 0.5 * std::cos(angle));
      roots[i] = {std::cos(angle), -std::sin(angle)};
      auto digits = i;
      std::size_t index = 0;
      for (const auto radix : kRadices) {
        index = index * radix + digits % radix;
        digits /= radix;
      }
      permutation[i] = index;
    }

    // Slaney (linear below 1 kHz, logarithmic above), with area normalization.
    constexpr double kLinear = 200.0 / 3.0;
    constexpr double kMinLogHz = 1000.0;
    constexpr double kMinLogMel = kMinLogHz / kLinear;
    const double log_step = std::log(6.4) / 27.0;
    const double mel_step = (kMinLogMel + std::log(8.0) / log_step) / (mel_bins + 1);
    std::array<double, kMaxBands + 2> edges;
    for (std::size_t i = 0; i < mel_bins + 2; ++i) {
      const double mel = i * mel_step;
      edges[i] = mel < kMinLogMel ? kLinear * mel
                                 : kMinLogHz * std::exp(log_step * (mel - kMinLogMel));
    }
    edges[mel_bins + 1] = 8000.0;

    std::size_t weight = 0;
    for (std::size_t m = 0; m < mel_bins; ++m) {
      const double low = edges[m];
      const double mid = edges[m + 1];
      const double high = edges[m + 2];
      const auto scale = static_cast<float>(2.0 / (high - low));
      auto& band = bands[m];
      for (std::size_t bin = 0; bin < kBins; ++bin) {
        const double hz = bin * 40.0;
        if (hz <= low || hz >= high)
          continue;
        if (band.size++ == 0)
          band.first_bin = bin;
        const auto triangle = static_cast<float>(std::min((hz - low) / (mid - low),
                                                          (high - hz) / (high - mid)));
        weights[weight++] = triangle * scale;
      }
    }
  }
};

// Iterative Cooley–Tukey DIT, with four radix-2 and two radix-5 stages.
void Transform(Spectrum& x, const Spectrum& roots) {
  for (std::size_t stride = 1; stride < 16; stride *= 2) {
    const auto step = kWindow / (2 * stride);
    for (std::size_t offset = 0; offset < kWindow; offset += 2 * stride) {
      auto* block = x.data() + offset;
      for (std::size_t i = 0; i < stride; ++i) {
        const auto odd = block[i + stride] * roots[i * step];
        block[i + stride] = block[i] - odd;
        block[i] += odd;
      }
    }
  }
  for (const std::size_t stride : {16, 80}) {
    const auto step = kWindow / (5 * stride);
    for (std::size_t offset = 0; offset < kWindow; offset += 5 * stride) {
      auto* block = x.data() + offset;
      for (std::size_t i = 0; i < stride; ++i) {
        std::array<Complex, 5> z;
        z[0] = block[i];
        for (std::size_t j = 1; j < z.size(); ++j)
          z[j] = block[i + j * stride] * roots[i * j * step];
        for (std::size_t k = 0; k < z.size(); ++k) {
          auto sum = z[0];
          for (std::size_t j = 1; j < z.size(); ++j)
            sum += z[j] * roots[(j * k % 5) * (kWindow / 5)];
          block[i + k * stride] = sum;
        }
      }
    }
  }
}

float FrameLogMel(std::span<const float> audio, std::size_t frame, const Tables& tables,
                  float* output) {
  const auto left = static_cast<std::ptrdiff_t>(frame * kHop) - static_cast<std::ptrdiff_t>(kHalf);
  Spectrum x;
  if (left >= 0 && static_cast<std::size_t>(left) + kWindow <= audio.size()) {
    const auto* window = audio.data() + left;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto j = tables.permutation[i];
      x[i] = window[j] * tables.hann[j];
    }
  } else {
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto j = tables.permutation[i];
      // Reflect around sample zero, after conceptually adding the trailing 30 s.
      const auto index = left + static_cast<std::ptrdiff_t>(j);
      const auto reflected = static_cast<std::size_t>(index < 0 ? -index : index);
      x[i] = reflected < audio.size() ? audio[reflected] * tables.hann[j] : 0.0f;
    }
  }
  Transform(x, tables.roots);

  std::array<double, kBins> power;
  for (std::size_t i = 0; i < kBins; ++i)
    power[i] = std::norm(x[i]);
  float peak = kLogFloor;
  const auto* weight = tables.weights.data();
  for (const auto& band : std::span(tables.bands).first(tables.band_count)) {
    double mel = 0.0;
    for (std::size_t i = 0; i < band.size; ++i)
      mel += power[band.first_bin + i] * *weight++;
    const float log_mel = static_cast<float>(std::log10(std::max(mel, 1e-10)));
    if (output != nullptr)
      *output++ = log_mel;
    peak = std::max(peak, log_mel);
  }
  return peak;
}

}  // namespace

LogMel ComputeLogMel(std::span<const float> pcm16k, std::size_t mel_bins) {
  if (mel_bins != 80 && mel_bins != 128)
    throw std::invalid_argument("Whisper log-Mel requires 80 or 128 bands");
  if (std::any_of(pcm16k.begin(), pcm16k.end(), [](float sample) { return !std::isfinite(sample); }))
    throw std::invalid_argument("Whisper PCM must contain only finite samples");

  LogMel result{pcm16k.size() / kHop, {}};
  if (result.frames == 0)
    return result;
  if (result.frames > result.values.max_size() / mel_bins)
    throw std::length_error("Whisper log-Mel exceeds the maximum output size");
  result.values.resize(result.frames * mel_bins);

  static const Tables tables80(80);
  static const Tables tables128(128);
  const auto& tables = mel_bins == 80 ? tables80 : tables128;
  std::atomic<float> peak{kLogFloor};
  gufo::npu::host::ParallelFor(result.frames, kFrameGrain, [&](std::size_t begin, std::size_t end) {
    float local_peak = kLogFloor;
    for (auto frame = begin; frame < end; ++frame) {
      const auto frame_peak = FrameLogMel(pcm16k, frame, tables, result.values.data() + frame * mel_bins);
      local_peak = std::max(local_peak, frame_peak);
    }
    auto old_peak = peak.load(std::memory_order_relaxed);
    while (old_peak < local_peak &&
           !peak.compare_exchange_weak(old_peak, local_peak, std::memory_order_relaxed)) {}
  });

  // The 30 s of appended silence can affect the peak only where the STFT
  // window still overlaps the content. All later windows contribute -10.
  const auto remainder = pcm16k.size() % kHop;
  const auto overlapping_tail = (remainder + kHalf + kHop - 1) / kHop;
  float global_peak = peak.load(std::memory_order_relaxed);
  for (std::size_t i = 0; i < overlapping_tail; ++i)
    global_peak = std::max(global_peak, FrameLogMel(pcm16k, result.frames + i, tables, nullptr));

  const float floor = global_peak - 8.0f;
  for (auto& value : result.values)
    value = (std::max(value, floor) + 4.0f) * 0.25f;
  return result;
}

}  // namespace whisper_turbo
