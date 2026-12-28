#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace npu = gufo::npu;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
constexpr int Rows = 1536, FixtureRows = 1500, Heads = 20, Dim = 64, Width = Heads * Dim;
constexpr int Stride = 3 * Width;

int Parse(std::string_view text) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.begin(), text.end(), value);
  if (error != std::errc{} || end != text.end() || value <= 0)
    throw std::invalid_argument("expected a positive integer");
  return value;
}

std::uint16_t Bf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

void Report(std::string_view name, std::vector<double>& samples) {
  std::ranges::sort(samples);
  const auto at = [&](double p) { return samples[static_cast<std::size_t>(std::ceil(p * samples.size())) - 1]; };
  std::cout << name << " p50=" << at(.5) << " p95=" << at(.95) << " ms\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5) throw std::invalid_argument("usage: encoder_cascade QKV_F32 DESIGN_DIR {1500|1536} ITERATIONS");
    const int valid = Parse(argv[3]), count = Parse(argv[4]);
    if (valid != Rows && valid != FixtureRows) throw std::invalid_argument("valid keys must be 1500 or 1536");
    std::vector<float> qkv(Rows * Stride), expected(Rows * Width);
    std::ifstream fixture(argv[1], std::ios::binary | std::ios::ate);
    constexpr auto bytes = static_cast<std::streamsize>(FixtureRows * Stride * sizeof(float));
    if (fixture.tellg() != bytes || !fixture.seekg(0) || !fixture.read(reinterpret_cast<char*>(qkv.data()), bytes))
      throw std::runtime_error("expected FP32 [1500,3840] QKV fixture");
    if (valid == Rows) std::copy_n(qkv.data(), (Rows - FixtureRows) * Stride, qkv.data() + FixtureRows * Stride);

    const std::filesystem::path designs(argv[2]);
    auto device = npu::Device::Open();
    auto program = npu::Program::Load(device, designs / "cascade.xclbin");
    const auto instructions = program.LoadInstructions(designs / "cascade.insts");
    constexpr auto buffer_bytes = Rows * Width * sizeof(std::uint16_t);
    auto q = program.Allocate(buffer_bytes, 3), k = program.Allocate(buffer_bytes, 4);
    auto v = program.Allocate(buffer_bytes, 5), out = program.Allocate(buffer_bytes, 6);
    const auto query = q.as<std::uint16_t>(), key = k.as<std::uint16_t>(), value = v.as<std::uint16_t>();
    const auto output = out.as<std::uint16_t>();
    const auto pack = [&] {
      npu::host::ParallelFor(Rows, 32, [&](std::size_t first, std::size_t last) {
        for (auto row = first; row < last; ++row) for (int col = 0; col < Width; ++col) {
          const auto dst = row * Width + col, src = row * Stride + col;
          query[dst] = Bf16(qkv[src]);
          key[dst] = Bf16(qkv[src + Width]);
          value[dst] = Bf16(qkv[src + 2 * Width]);
        }
      });
      q.ToDevice(); k.ToDevice(); v.ToDevice();
    };
    const auto dispatch = [&] { program.Start(instructions, {&q, &k, &v, &out}).Wait(); };
    if (valid == FixtureRows) {
      // Q=K=0, V=0 for valid keys, V=32 for padding: every unmasked pad
      // would contribute uniformly. This tests the device mask, not zero padding.
      std::ranges::fill(query, 0);
      std::ranges::fill(key, 0);
      std::ranges::fill(value.first(FixtureRows * Width), 0);
      std::ranges::fill(value.subspan(FixtureRows * Width), Bf16(32.0f));
      q.ToDevice(); k.ToDevice(); v.ToDevice();
      dispatch(); out.FromDevice();
      if (!std::ranges::all_of(output.first(FixtureRows * Width), [](auto bits) { return (bits & 0x7fffu) == 0; }))
        throw std::runtime_error("the masked cascade included padded values");
      std::cout << "mask_poison_test=passed\n";
    }

    const npu::host::AttentionArgs args{qkv.data(), Stride, qkv.data() + Width, Stride,
        qkv.data() + 2 * Width, Stride, expected.data(), Width, Rows, Heads, Heads, Dim, Dim, .125f};
    const auto cpu = [&] {
      const auto start = Clock::now();
      npu::host::Attention(args, [valid](std::size_t, std::size_t* lo, std::size_t* hi) { *lo = 0; *hi = valid; });
      return Ms(Clock::now() - start).count();
    };
    std::vector<float> actual(valid * Width);
    const auto run = [&] {
      const auto start = Clock::now();
      pack();
      const auto ready = Clock::now();
      dispatch();
      const auto complete = Clock::now();
      out.FromDevice();
      npu::host::ParallelFor(actual.size(), 16 * Width, [&](std::size_t first, std::size_t last) {
        for (auto i = first; i < last; ++i)
          actual[i] = std::bit_cast<float>(static_cast<std::uint32_t>(output[i]) << 16);
      });
      return std::array{Ms(Clock::now() - start).count(), Ms(complete - ready).count()};
    };
    (void)cpu();
    (void)run();
    std::array<std::vector<double>, 3> samples;
    for (int i = 0; i < count; ++i) {
      if (!(i % 2)) samples[0].push_back(cpu());
      const auto [total, kernel] = run();
      samples[1].push_back(total);
      samples[2].push_back(kernel);
      if (i % 2) samples[0].push_back(cpu());
    }
    double err = 0, signal = 0;
    for (int i = 0; i < valid * Width; ++i) {
      const double result = actual[i];
      if (!std::isfinite(result)) throw std::runtime_error("cascade returned nonfinite values");
      const double ref = expected[i], delta = result - ref;
      err += delta * delta;
      signal += ref * ref;
    }
    const double l2 = std::sqrt(err / signal);
    std::cout << "relative_l2=" << l2 << '\n';
    Report("cpu", samples[0]);
    Report("npu_total", samples[1]);
    Report("dispatch", samples[2]);
    if (!(l2 < .01)) throw std::runtime_error("cascade attention output exceeds 1% relative L2 error");
  } catch (const std::exception& error) {
    std::cerr << "encoder_cascade: " << error.what() << '\n';
    return 1;
  }
}
