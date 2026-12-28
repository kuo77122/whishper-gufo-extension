#include "npu_encoder_attention.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Attention = whisper_turbo::NpuEncoderAttention;
namespace host = gufo::npu::host;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
constexpr int Width = Attention::Width, Elements = Width * Attention::Rows;

void Verify(const std::vector<float>& expected, const std::vector<float>& actual) {
  double signal = 0, error = 0, worst = 0;
  for (int i = 0; i < Elements; ++i) {
    const double ref = expected[i], value = actual[i];
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite attention output at " + std::to_string(i));
    signal += ref * ref;
    error += (ref - value) * (ref - value);
    worst = std::max(worst, std::abs(ref - value));
  }
  const double l2 = std::sqrt(error / signal);
  std::cout << "relative_l2=" << l2 << " max_abs=" << worst << '\n';
  if (!(l2 < .01)) throw std::runtime_error("attention output exceeds 1% relative L2 error");
}

void Report(std::string_view name, std::vector<double>& samples) {
  std::ranges::sort(samples);
  const auto at = [&](double p) { return samples[static_cast<std::size_t>(std::ceil(p * samples.size())) - 1]; };
  std::cout << name << " p50=" << at(.50) << " p95=" << at(.95) << " ms\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::runtime_error("usage: npu_encoder_attention QKV_F32 DESIGN_DIR ITERATIONS");
    int count = 0;
    const std::string_view iterations = argv[3];
    const auto [end, err] = std::from_chars(iterations.begin(), iterations.end(), count);
    if (err != std::errc{} || end != iterations.end() || count < 1)
      throw std::runtime_error("iterations must be positive");
    std::vector<float> qkv(3 * Elements), expected(Elements), actual(Elements);
    std::ifstream fixture(argv[1], std::ios::binary | std::ios::ate);
    const auto bytes = static_cast<std::streamsize>(qkv.size() * sizeof(float));
    if (fixture.tellg() != bytes || !fixture.seekg(0) || !fixture.read(reinterpret_cast<char*>(qkv.data()), bytes))
      throw std::runtime_error("expected float32 [1500,3840] QKV fixture");
    auto device = gufo::npu::Device::Open();
    Attention attention(device, argv[2]);
    const host::AttentionArgs args{qkv.data(), 3 * Width, qkv.data() + Width, 3 * Width,
        qkv.data() + 2 * Width, 3 * Width, expected.data(), Width, Attention::Rows,
        Attention::Heads, Attention::Heads, Attention::HeadWidth, Attention::HeadWidth, .125f};
    const auto cpu = [&] {
      const auto start = Clock::now();
      host::Attention(args, [](std::size_t, std::size_t* lo, std::size_t* hi) { *lo = 0; *hi = Attention::Rows; });
      return Ms(Clock::now() - start).count();
    };
    (void)cpu();
    attention.Run(qkv.data(), actual.data());
    Verify(expected, actual);
    std::array<std::vector<double>, 5> samples;
    for (int i = 0; i < count; ++i) {
      if (i % 2 == 0) samples[0].push_back(cpu());
      const auto start = Clock::now();
      const auto timing = attention.Run(qkv.data(), actual.data());
      samples[1].push_back(Ms(Clock::now() - start).count());
      samples[2].push_back(timing.pack_to_ms);
      samples[3].push_back(timing.run_ms);
      samples[4].push_back(timing.from_unpack_ms);
      if (i % 2) samples[0].push_back(cpu());
    }
    Verify(expected, actual);
    constexpr std::array labels{"cpu", "npu", "pack", "dispatch", "unpack"};
    for (std::size_t i = 0; i < labels.size(); ++i) Report(labels[i], samples[i]);
  } catch (const std::exception& error) {
    std::cerr << "npu_encoder_attention: " << error.what() << '\n';
    return 1;
  }
}
