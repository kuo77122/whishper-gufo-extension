#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace whisper_turbo {

// MLIR-AIR seq-first ABI: four BF16 [PhysicalRows,1280] operands.
// Only the first Rows queries are returned; the image must mask the remaining keys.
template <int Rows, int PhysicalRows>
class CascadeAttention {
  static_assert((Rows == 1500 && PhysicalRows == 1536) ||
                (Rows == 750 && PhysicalRows == 768));
 public:
  static constexpr char Image[] = "cascade.xclbin";
  static constexpr char Schedule[] = "cascade.insts";
  static constexpr char RowManifest[] = "cascade.rows";

  CascadeAttention(gufo::npu::Device& device, const std::filesystem::path& designs)
      : CascadeAttention(LoadProgram(device, designs), nullptr, designs) {}
  // The caller holds the program and selects the cascade configuration
  // before constructing or using this adapter.
  CascadeAttention(gufo::npu::Program& program, const std::filesystem::path& designs)
      requires (Rows == 1500)
      : CascadeAttention(std::nullopt, &program, designs) {}
  CascadeAttention(CascadeAttention&&) = delete;
  CascadeAttention& operator=(CascadeAttention&&) = delete;

 private:
  static gufo::npu::Program LoadProgram(gufo::npu::Device& device,
                                        const std::filesystem::path& designs) {
    if constexpr (Rows == 750) {
      // The wider image can issue DMA beyond these shorter buffers. Check the
      // on-disk ABI marker before loading the program or dispatching a probe.
      const auto manifest = designs / RowManifest;
      std::ifstream input(manifest);
      std::string rows;
      if (!std::getline(input, rows) || rows != "750" ||
          input.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("short cascade attention requires 750-row design: " + manifest.string());
    }
    return gufo::npu::Program::Load(device, designs / Image);
  }

  CascadeAttention(std::optional<gufo::npu::Program> own, gufo::npu::Program* shared,
                   const std::filesystem::path& designs)
      : own_(std::move(own)), program_(own_ ? *own_ : *shared),
        instructions_(program_.LoadInstructions(designs / Schedule)),
        q_(program_.Allocate(Bytes, 3)), k_(program_.Allocate(Bytes, 4)),
        v_(program_.Allocate(Bytes, 5)), out_(program_.Allocate(Bytes, 6)) {
    // With uniform scores, nonzero padded V must contribute nothing.
    for (gufo::npu::Buffer* buffer : {&q_, &k_, &v_})
      std::ranges::fill(buffer->as<std::uint16_t>(), 0);
    auto pad = v_.as<std::uint16_t>().subspan(Elements);
    std::ranges::fill(pad, Bf16(32.0f));
    std::ranges::fill(out_.as<std::uint16_t>().first(Elements), 0x7fc0);
    out_.ToDevice();
    Dispatch();
    if (!std::ranges::all_of(out_.as<std::uint16_t>().first(Elements),
                             [](auto bits) { return (bits & 0x7fffu) == 0; }))
      throw std::runtime_error("cascade attention design must mask keys at index " +
                               std::to_string(Rows) + " and above");
    std::ranges::fill(pad, 0);
    if constexpr (Rows == 750) {
      // Catch a mask that also drops the last real key. BF16 represents 768
      // exactly; uniform attention should output 768/750 in every lane.
      auto last = v_.as<std::uint16_t>().subspan(Elements - Width, Width);
      std::ranges::fill(last, Bf16(768.0f));
      Dispatch();
      if (!std::ranges::all_of(out_.as<std::uint16_t>().first(Elements), [](auto bits) {
            const auto value = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
            return value >= 1.0f && value <= 1.05f;
          }))
        throw std::runtime_error("short cascade attention design must include key 749");
      std::ranges::fill(last, 0);
    }
  }

 public:
  struct Timing { double pack_ms, sync_to_ms, dispatch_ms, sync_from_ms, unpack_ms; };
  void Run(const float* qkv, float* output) { RunImpl<false>(qkv, output); }
  Timing RunProfiled(const float* qkv, float* output) { return RunImpl<true>(qkv, output); }

 private:
  template <bool Profile>
  Timing RunImpl(const float* qkv, float* output) {
    using Clock = std::chrono::steady_clock;
    Clock::time_point previous;
    if constexpr (Profile) previous = Clock::now();
    const auto mark = [&] {
      if constexpr (Profile) {
        const auto now = Clock::now();
        const auto elapsed = std::chrono::duration<double, std::milli>(now - previous).count();
        previous = now;
        return elapsed;
      }
      return 0.0;
    };
    const auto q = q_.as<std::uint16_t>(), k = k_.as<std::uint16_t>(), v = v_.as<std::uint16_t>();
    gufo::npu::host::ParallelFor(Rows, 32, [&](std::size_t first, std::size_t last) {
      for (auto row = first; row < last; ++row) {
        const auto* src = qkv + row * 3 * Width;
        const auto dst = row * Width;
        for (int col = 0; col < Width; ++col) {
          q[dst + col] = Bf16(src[col]);
          k[dst + col] = Bf16(src[col + Width]);
          v[dst + col] = Bf16(src[col + 2 * Width]);
        }
      }
    });
    const auto pack = mark();
    Send();
    const auto sync_to = mark();
    Launch();
    const auto dispatch = mark();
    out_.FromDevice();
    const auto sync_from = mark();
    const auto values = out_.as<std::uint16_t>();
    gufo::npu::host::ParallelFor(Elements, 16 * Width, [&](std::size_t first, std::size_t last) {
      for (auto i = first; i < last; ++i)
        output[i] = std::bit_cast<float>(static_cast<std::uint32_t>(values[i]) << 16);
    });
    return {pack, sync_to, dispatch, sync_from, mark()};
  }

  static constexpr int Width = 1280;
  static constexpr auto Elements = std::size_t{Rows} * Width;
  static constexpr auto Bytes = std::size_t{PhysicalRows} * Width * sizeof(std::uint16_t);

  void Send() {
    q_.ToDevice();
    k_.ToDevice();
    v_.ToDevice();
  }

  void Launch() { program_.Start(instructions_, {&q_, &k_, &v_, &out_}).Wait(); }

  void Dispatch() {
    Send();
    Launch();
    out_.FromDevice();
  }

  static std::uint16_t Bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
  }

  std::optional<gufo::npu::Program> own_;
  gufo::npu::Program& program_;
  gufo::npu::Instructions instructions_;
  gufo::npu::Buffer q_, k_, v_, out_;
};

using CascadeEncoderAttention = CascadeAttention<1500, 1536>;
using ShortCascadeEncoderAttention = CascadeAttention<750, 768>;

}  // namespace whisper_turbo
