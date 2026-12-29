#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <utility>

namespace whisper_turbo {

// MLIR-AIR seq-first ABI: BF16 [1536,1280] per operand; keys 1500..1535
// must be masked by the compiled image. The model sees only the first 1500 rows.
class CascadeEncoderAttention {
 public:
  static constexpr char Image[] = "cascade.xclbin";
  static constexpr char Schedule[] = "cascade.insts";

  CascadeEncoderAttention(gufo::npu::Device& device, const std::filesystem::path& designs)
      : CascadeEncoderAttention(gufo::npu::Program::Load(device, designs / Image), nullptr, designs) {}
  // The caller holds the program and selects the cascade configuration
  // before constructing or using this adapter.
  CascadeEncoderAttention(gufo::npu::Program& program, const std::filesystem::path& designs)
      : CascadeEncoderAttention(std::nullopt, &program, designs) {}
  CascadeEncoderAttention(CascadeEncoderAttention&&) = delete;
  CascadeEncoderAttention& operator=(CascadeEncoderAttention&&) = delete;

 private:
  CascadeEncoderAttention(std::optional<gufo::npu::Program> own, gufo::npu::Program* shared,
                          const std::filesystem::path& designs)
      : own_(std::move(own)), program_(own_ ? *own_ : *shared),
        instructions_(program_.LoadInstructions(designs / Schedule)),
        q_(program_.Allocate(Bytes, 3)), k_(program_.Allocate(Bytes, 4)),
        v_(program_.Allocate(Bytes, 5)), out_(program_.Allocate(Bytes, 6)) {
    // A 1536-key benchmark image has the same ABI. Reject it before loading
    // weights: with uniform scores a nonzero padded V must not contribute.
    for (auto* buffer : {&q_, &k_, &v_})
      std::ranges::fill(buffer->as<std::uint16_t>(), 0);
    auto pad = v_.as<std::uint16_t>().subspan(Elements);
    std::ranges::fill(pad, Bf16(32.0f));
    std::ranges::fill(out_.as<std::uint16_t>().first(Elements), 0x7fc0);
    out_.ToDevice();
    Dispatch();
    if (!std::ranges::all_of(out_.as<std::uint16_t>().first(Elements),
                             [](auto bits) { return (bits & 0x7fffu) == 0; }))
      throw std::runtime_error("cascade attention design must mask keys at index 1500 and above");
    std::ranges::fill(pad, 0);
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

  static constexpr int Rows = 1500, Width = 1280;
  static constexpr auto Elements = std::size_t{Rows} * Width;
  static constexpr auto Bytes = std::size_t{1536} * Width * sizeof(std::uint16_t);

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

}  // namespace whisper_turbo
