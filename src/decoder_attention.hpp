#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace whisper_bench {

inline void CpuDecoderAttention(const float* q, const float* cache, std::size_t rows, float* out) {
  constexpr int heads = 20, dim = 64, width = heads * dim, stride = 2 * width;
  namespace host = gufo::npu::host;
  const host::AttentionArgs args{q, width, cache, stride, cache + width, stride,
                                 out, width, 1, heads, heads, dim, dim, 0.125f};
  host::Attention(args, [rows](std::size_t, std::size_t* begin, std::size_t* end) {
    *begin = 0;
    *end = rows;
  });
}

// One query and 20 heads. The compiled schedules cover 1–448 causal self
// keys and one 1500-row cross-attention window.
class DecoderAttention {
 public:
  struct Timing { double sync_in, dispatch_wait, sync_out; };

  DecoderAttention(gufo::npu::Device& device, const std::filesystem::path& dir, int self_rows,
                   gufo::npu::Program* shared = nullptr)
      : layout_(shared ? Layout::kHeader : StandaloneLayout(dir)),
        own_program_(shared ? std::nullopt
                            : std::optional(gufo::npu::Program::Load(device, dir / Image(layout_)))),
        program_(shared ? *shared : *own_program_),
        path_(dir),
        cross_(program_.LoadInstructions(dir / "cross_attention.insts")),
        q_(program_.Allocate(kHeads * kQueryStride * sizeof(float), 3)),
        out_(program_.Allocate(kWidth * sizeof(float), 5)), self_rows_(self_rows) {
    (void)SelfStream(self_rows);
  }

  void AddCrossCache(std::span<const float> cache) {
    SetCrossCache(cross_kv_.size(), cache);
  }

  void SetCrossCache(std::size_t layer, std::span<const float> cache) {
    if (layer == cross_kv_.size())
      cross_kv_.push_back(program_.Allocate(kHeads * HeadStride() * sizeof(float), 4));
    auto& packed = cross_kv_.at(layer);
    Pack(packed.as<float>(), cache, kSourceRows);
    packed.ToDevice();
  }

  Timing Self(const float* query, std::span<const float> cache, float* out) {
    if (!self_kv_) self_kv_ = program_.Allocate(SelfCacheBytes(self_rows_), 4);
    const auto start = Clock::now();
    Pack(self_kv_.as<float>(), cache, self_rows_);
    self_kv_.ToDevice();
    return Run(SelfStream(self_rows_), self_kv_, query, self_rows_, out, start);
  }

  // One device buffer per layer for sequential autoregressive decoding. Only
  // the newly appended K/V pair of each head is flushed at each position.
  void AddSelfCache() {
    sequence_kv_.push_back(program_.Allocate(SelfCacheBytes(self_rows_), 4));
  }

  Timing SelfStep(std::size_t layer, const float* query, const float* row_kv,
                  int position, float* out) {
    if (position < 0 || position >= self_rows_)
      throw std::runtime_error("decoder position exceeds reserved self cache");
    const auto& inst = SelfStream(position + 1);
    const auto start = Clock::now();
    auto& cache = sequence_kv_[layer];
    const auto memory = cache.as<float>();
    for (int head = 0; head < kHeads; ++head) {
      const auto offset = head * HeadStride() + HeaderWords() + position * (2 * kHeadDim);
      auto* target = memory.data() + offset;
      const auto* src = row_kv + head * kHeadDim;
      PackRow(target, src);
      PackRow(target + kHeadDim, src + kWidth);
      cache.ToDevice(offset * sizeof(float), 2 * kHeadDim * sizeof(float));
    }
    return Run(inst, cache, query, position + 1, out, start);
  }

  Timing Cross(std::size_t layer, const float* query, float* out) {
    return Run(cross_, cross_kv_[layer], query, kSourceRows, out, Clock::now());
  }

 private:
  enum class Layout { kFloat, kBf16Pair, kHeader };

  static const char* Image(Layout layout) {
    if (layout == Layout::kHeader) return "decoder_attention_header.xclbin";
    if (layout == Layout::kBf16Pair) return "decoder_attention_bf16x2.xclbin";
    return "decoder_attention.xclbin";
  }

  static Layout StandaloneLayout(const std::filesystem::path& dir) {
    const bool header = std::filesystem::is_regular_file(dir / Image(Layout::kHeader));
    const bool bf16 = std::filesystem::is_regular_file(dir / Image(Layout::kBf16Pair));
    if (header && bf16) throw std::runtime_error("choose one decoder attention xclbin layout");
    return header ? Layout::kHeader : bf16 ? Layout::kBf16Pair : Layout::kFloat;
  }

  using Clock = std::chrono::steady_clock;
  using Ms = std::chrono::duration<double, std::milli>;
  static constexpr int kHeads = 20, kHeadDim = 64, kWidth = kHeads * kHeadDim;
  static constexpr int kQueryStride = 68, kChunkRows = 16;
  static constexpr int kSourceRows = 1500;
  static constexpr int kChunk = kChunkRows * 2 * kHeadDim;
  static constexpr int kHeadStride = (kSourceRows + kChunkRows - 1) / kChunkRows * kChunk;

  static int SelfChunks(int rows) {
    if (rows < 1 || rows > 448)
      throw std::runtime_error("decoder attention requires 1–448 self keys");
    return (rows + kChunkRows - 1) / kChunkRows;
  }

  const gufo::npu::Instructions& SelfStream(int rows) {
    const int chunks = SelfChunks(rows);
    auto& stream = self_[chunks - 1];
    if (!stream) {
      const auto name = chunks == 1 ? "self_attention.insts"
                                   : "self_attention_" + std::to_string(chunks) + ".insts";
      stream.emplace(program_.LoadInstructions(path_ / name));
    }
    return *stream;
  }

  [[nodiscard]] int HeaderWords() const { return layout_ == Layout::kHeader ? kChunk : 0; }
  [[nodiscard]] int HeadStride() const { return kHeadStride + HeaderWords(); }
  [[nodiscard]] std::size_t SelfCacheBytes(int rows) const {
    return ((kHeads - 1) * HeadStride() + HeaderWords() + SelfChunks(rows) * kChunk) * sizeof(float);
  }

  static std::uint16_t Bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
  }

  void PackRow(float* dst, const float* src) const {
    if (layout_ != Layout::kBf16Pair) {
      std::copy_n(src, kHeadDim, dst);
      return;
    }
    // Keep the same DMA footprint. Each 16-feature vector is followed by
    // its BF16 rounding residual, so the tile can use native BF16 MACs.
    constexpr int lanes = 16;
    for (int base = 0; base < kHeadDim; base += lanes) {
      std::array<std::uint16_t, 2 * lanes> split;
      for (int i = 0; i < lanes; ++i) {
        const float v = src[base + i];
        const auto hi = Bf16(v);
        split[i] = hi;
        split[lanes + i] = Bf16(v - std::bit_cast<float>(std::uint32_t(hi) << 16));
      }
      std::memcpy(dst + base, split.data(), sizeof(split));
    }
  }

  void Pack(std::span<float> dst, std::span<const float> src, int rows) const {
    if (src.size() != static_cast<std::size_t>(rows * 2 * kWidth))
      throw std::runtime_error("decoder attention requires interleaved K/V rows");
    const int padded = (rows + kChunkRows - 1) / kChunkRows * kChunkRows;
    gufo::npu::host::ParallelFor(kHeads, 1, [&](std::size_t first, std::size_t last) {
      for (auto head = first; head < last; ++head) {
        auto* target = dst.data() + head * HeadStride() + HeaderWords();
        for (int row = 0; row < rows; ++row) {
          const auto* item = src.data() + row * 2 * kWidth + head * kHeadDim;
          PackRow(target, item);
          PackRow(target + kHeadDim, item + kWidth);
          target += 2 * kHeadDim;
        }
        std::fill_n(target, (padded - rows) * 2 * kHeadDim, 0.0f);
      }
    });
  }

  Timing Run(const gufo::npu::Instructions& inst, gufo::npu::Buffer& cache,
             const float* query, int rows, float* result, Clock::time_point start) {
    const bool header = layout_ == Layout::kHeader;
    auto memory = header ? cache.as<float>() : q_.as<float>();
    const int stride = header ? HeadStride() : kQueryStride;
    for (int head = 0; head < kHeads; ++head) {
      auto* target = memory.data() + head * stride;
      std::copy_n(query + head * kHeadDim, kHeadDim, target);
      target[kHeadDim] = static_cast<float>(rows);
      if (header)
        cache.ToDevice(head * stride * sizeof(float), kQueryStride * sizeof(float));
    }
    if (!header) q_.ToDevice();
    const auto dispatched = Clock::now();
    program_.Start(inst, {&q_, &cache, &out_}).Wait();
    const auto complete = Clock::now();
    out_.FromDevice();
    std::copy_n(out_.as<float>().data(), kWidth, result);
    return {Ms(dispatched - start).count(), Ms(complete - dispatched).count(),
            Ms(Clock::now() - complete).count()};
  }

  const Layout layout_;
  std::optional<gufo::npu::Program> own_program_;
  gufo::npu::Program& program_;
  const std::filesystem::path path_;
  std::array<std::optional<gufo::npu::Instructions>, 28> self_;
  gufo::npu::Instructions cross_;
  gufo::npu::Buffer q_, self_kv_, out_;
  const int self_rows_;
  std::vector<gufo::npu::Buffer> cross_kv_, sequence_kv_;
};
}  // namespace whisper_bench
