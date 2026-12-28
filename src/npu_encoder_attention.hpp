#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>

namespace whisper_turbo {

// Q/K/V are float32 [1500, 3, 20, 64] from the merged Whisper QKV projection.
// Only the output tensor returns to the host; score blocks are tile-local.
class NpuEncoderAttention {
 public:
  static constexpr int Rows = 1500, Heads = 20, HeadWidth = 64;
  static constexpr int Width = Heads * HeadWidth;
  static constexpr char Image[] = "encoder_attention_v2.xclbin";
  static constexpr char Schedule[] = "encoder_attention_v2.insts";
  struct Timing { double pack_to_ms, run_ms, from_unpack_ms; };

  NpuEncoderAttention(gufo::npu::Device& device, const std::filesystem::path& path)
      : program_(gufo::npu::Program::Load(device, path / Image)),
        instructions_(program_.LoadInstructions(path / Schedule)),
        query_(program_.Allocate(Heads * QueryHead * sizeof(std::uint16_t), 3)),
        key_value_(program_.Allocate(Heads * KvHead * sizeof(std::uint16_t), 4)),
        output_(program_.Allocate(Heads * QueryHead * sizeof(float), 5)) {}

  Timing Run(const float* qkv, float* output) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
    auto* queries = query_.as<std::uint16_t>().data();
    auto* keys = key_value_.as<std::uint16_t>().data();
    gufo::npu::host::ParallelFor(Heads, 1, [&](std::size_t first, std::size_t last) {
      for (auto h = first; h < last; ++h) Pack(qkv + h * HeadWidth, queries + h * QueryHead, keys + h * KvHead);
    });
    query_.ToDevice();
    key_value_.ToDevice();
    const auto ready = Clock::now();
    program_.Start(instructions_, {&query_, &key_value_, &output_}).Wait();
    const auto completed = Clock::now();
    output_.FromDevice();
    const auto* values = output_.as<float>().data();
    gufo::npu::host::ParallelFor(Rows, 32, [&](std::size_t first, std::size_t last) {
      for (auto r = first; r < last; ++r)
        for (int h = 0; h < Heads; ++h)
          std::copy_n(values + h * QueryHead + r * HeadWidth, HeadWidth,
                      output + r * Width + h * HeadWidth);
    });
    return {Ms(ready - start).count(), Ms(completed - ready).count(), Ms(Clock::now() - completed).count()};
  }

 private:
  static constexpr int Micro = 8, Keys = 128, Workers = 4;
  static constexpr int Chunks = (Rows + Keys - 1) / Keys;
  static constexpr int GroupRows = Workers * Micro;
  static constexpr int QueryHead = ((Rows + GroupRows - 1) / GroupRows) * GroupRows * HeadWidth;
  static constexpr int KvHead = Chunks * 2 * Keys * HeadWidth;

  static std::uint16_t Bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  }

  static void Pack(const float* input, std::uint16_t* query, std::uint16_t* kv) {
    for (int row = 0; row < QueryHead / HeadWidth; row += Micro) {
      for (int f = 0; f < HeadWidth; f += Micro) {
        auto* tile = query + row * HeadWidth + f * Micro;
        for (int i = 0; i < Micro; ++i)
          for (int j = 0; j < Micro; ++j)
            tile[i * Micro + j] = row + i < Rows ? Bf16(input[(row + i) * (3 * Width) + f + j]) : 0;
      }
    }
    for (int chunk = 0; chunk < Chunks; ++chunk) {
      auto* k = kv + chunk * 2 * Keys * HeadWidth;
      auto* v = k + Keys * HeadWidth;
      for (int row = 0; row < Keys; row += Micro) {
        for (int f = 0; f < HeadWidth; f += Micro) {
          auto* kt = k + row * HeadWidth + f * Micro;
          auto* vt = v + f * Keys + row * Micro;
          for (int i = 0; i < Micro; ++i) {
            const int r = chunk * Keys + row + i;
            const auto* src = input + (r < Rows ? r : 0) * (3 * Width) + f;
            for (int j = 0; j < Micro; ++j) {
              kt[j * Micro + i] = r < Rows ? Bf16(src[Width + j]) : 0;
              vt[i * Micro + j] = r < Rows ? Bf16(src[2 * Width + j]) : 0;
            }
          }
        }
      }
    }
  }

  gufo::npu::Program program_;
  gufo::npu::Instructions instructions_;
  gufo::npu::Buffer query_, key_value_, output_;
};

}  // namespace whisper_turbo
