#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <utility>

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
      : NpuEncoderAttention(gufo::npu::Program::Load(device, path / Image), nullptr, path) {}
  // The caller keeps the shared Program alive and serializes access.
  NpuEncoderAttention(gufo::npu::Program& shared, const std::filesystem::path& path)
      : NpuEncoderAttention(std::nullopt, &shared, path) {}
  NpuEncoderAttention(NpuEncoderAttention&&) = delete;
  NpuEncoderAttention& operator=(NpuEncoderAttention&&) = delete;

 private:
  NpuEncoderAttention(std::optional<gufo::npu::Program> own, gufo::npu::Program* shared,
                      const std::filesystem::path& path)
      : own_(std::move(own)), program_(own_ ? *own_ : *shared),
        instructions_(program_.LoadInstructions(path / Schedule)),
        query_(program_.Allocate(Heads * QueryHead * sizeof(std::uint16_t), 3)),
        key_value_(program_.Allocate(Heads * KvHead * sizeof(std::uint16_t), 4)),
        output_(program_.Allocate(Heads * QueryHead * sizeof(float), 5)) {}

 public:
  Timing Run(const float* qkv, float* output) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
    auto* queries = query_.as<std::uint16_t>().data();
    auto* keys = key_value_.as<std::uint16_t>().data();
    gufo::npu::host::ParallelFor(Heads, 1, [&](std::size_t first, std::size_t last) {
      for (auto h = first; h < last; ++h) Pack(qkv + h * HeadWidth, queries + h * QueryHead, keys + h * KvHead);
    });
    const auto packed = Clock::now();
    auto timing = RunPacked(output);
    timing.pack_to_ms += Ms(packed - start).count();
    return timing;
  }

  // Gufo's QKV epilogue delivers 128-column BF16 tiles. Each column group
  // belongs to one Q/K/V plane and contains exactly two complete heads.
  // The bias must live through the synchronous BfpGemm call.
  gufo::npu::BfpGemm::Epilogue ProjectionEpilogue(std::span<const float> bias) {
    auto* query = query_.as<std::uint16_t>().data();
    auto* kv = key_value_.as<std::uint16_t>().data();
    for (int h = 0; h < Heads; ++h) {
      for (int row = Rows; row < QueryHead / HeadWidth; ++row)
        for (int f = 0; f < HeadWidth; ++f)
          query[h * QueryHead + QueryIndex(row, f)] = 0;
      for (int row = Rows; row < Chunks * Keys; ++row)
        for (int f = 0; f < HeadWidth; ++f) {
          kv[h * KvHead + KeyIndex(row, f)] = 0;
          kv[h * KvHead + ValueIndex(row, f)] = 0;
        }
    }
    return [query, kv, bias](int first, int rows, int col, int width, const std::uint16_t* tile) {
      const int plane = col / Width, head = (col % Width) / HeadWidth;
      if (plane == 0) WriteProjection<QueryIndex, QueryHead>(query + head * QueryHead, bias.data() + col,
                                                            tile, first, rows, width);
      else if (plane == 1) WriteProjection<KeyIndex, KvHead>(kv + head * KvHead, bias.data() + col,
                                                            tile, first, rows, width);
      else WriteProjection<ValueIndex, KvHead>(kv + head * KvHead, bias.data() + col,
                                               tile, first, rows, width);
    };
  }

  Timing RunPacked(float* output) {
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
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

  static int QueryIndex(int row, int f) {
    return row / Micro * Micro * HeadWidth + f / Micro * Micro * Micro + row % Micro * Micro + f % Micro;
  }
  static int KeyIndex(int row, int f) {
    return row / Keys * 2 * Keys * HeadWidth + row % Keys / Micro * Micro * HeadWidth +
           f / Micro * Micro * Micro + f % Micro * Micro + row % Micro;
  }
  static int ValueIndex(int row, int f) {
    return row / Keys * 2 * Keys * HeadWidth + Keys * HeadWidth +
           f / Micro * Micro * Keys + row % Keys / Micro * Micro * Micro + row % Micro * Micro + f % Micro;
  }

  template <auto Index, int Stride>
  static void WriteProjection(std::uint16_t* base, const float* bias, const std::uint16_t* tile,
                              int first, int rows, int width) {
    for (int h = 0; h < width / HeadWidth; ++h)
      for (int r = 0; r < rows; ++r)
        for (int f = 0; f < HeadWidth; ++f) {
          const auto lane = h * HeadWidth + f;
          const auto bits = static_cast<std::uint32_t>(tile[r * 128 + lane]) << 16;
          base[h * Stride + Index(first + r, f)] = Bf16(std::bit_cast<float>(bits) + bias[lane]);
        }
  }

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

  std::optional<gufo::npu::Program> own_;
  gufo::npu::Program& program_;
  gufo::npu::Instructions instructions_;
  gufo::npu::Buffer query_, key_value_, output_;
};

}  // namespace whisper_turbo
