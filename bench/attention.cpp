#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace host = gufo::npu::host;
using Gemm = gufo::npu::BfpGemm;
using Clock = std::chrono::steady_clock;
constexpr int kRows = 1500, kHeads = 20, kHeadDim = 64;
constexpr int kWidth = kHeads * kHeadDim, kStride = 3 * kWidth;
constexpr float kScale = 1.0f / 8.0f;
constexpr std::size_t kElements = std::size_t(kRows) * kWidth;
constexpr std::size_t kQuery = std::size_t(kRows) * kHeadDim;
constexpr std::size_t kScores = std::size_t(kRows) * kRows;
constexpr std::size_t kScratch = std::size_t(64) << 20;

std::vector<float> Read(const std::filesystem::path& file, std::size_t count) {
  std::ifstream input(file, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
  if (!input || input.tellg() != bytes)
    throw std::runtime_error("missing or wrong-sized fixture: " + file.string());
  std::vector<float> out(count);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(out.data()), bytes))
    throw std::runtime_error("failed reading fixture: " + file.string());
  return out;
}

int Positive(std::string_view arg, const char* name) {
  int n;
  const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), n);
  if (parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || n < 1)
    throw std::runtime_error(std::string(name) + " must be a positive integer");
  return n;
}

double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double Percentile(std::vector<double>& samples, double p) {
  std::sort(samples.begin(), samples.end());
  return samples[std::size_t(std::ceil(p * samples.size())) - 1];
}

struct Timing {
  double prepare = 0, qk = 0, softmax = 0, pv = 0, wall = 0, qk_busy = 0, pv_busy = 0;
};

// EmbeddingGemma 2's native Gufo split: BfpGemm QK and PV, CPU bf16
// softmax, then tile epilogues return interleaved float32 context.
class AttentionBenchmark {
public:
  AttentionBenchmark(Gemm& gemm, int group, const float* qkv, float* output)
      : gemm_(gemm), scratch_(gemm.NewScratch(kScratch)), group_(group), qkv_(qkv),
        output_(output), queries_(group * kQuery), scores_(group * kScores) {}

  Timing Run() {
    Timing timing;
    const auto begin = Clock::now();
    for (int h0 = 0; h0 < kHeads; h0 += group_) {
      auto mark = Clock::now();
      const int heads = std::min(group_, kHeads - h0);
      scratch_.Reset();
      for (int h = 0; h < heads; ++h) {
        const auto* q = qkv_ + (h0 + h) * kHeadDim;
        operands_[h] = {kRows, kHeadDim, q + kWidth, kStride, 1};
        operands_[heads + h] = {kHeadDim, kRows, q + 2 * kWidth, 1, kStride};
      }
      const auto ids = scratch_.UploadMany(std::span(operands_.data(), 2 * heads));
      host::ParallelFor(std::size_t(heads) * kRows, 32,
                        [&](std::size_t first, std::size_t last) {
        for (auto i = first; i < last; ++i) {
          const auto* row = qkv_ + (i % kRows) * kStride +
                            (h0 + i / kRows) * kHeadDim;
          float scaled[kHeadDim];
          for (int j = 0; j < kHeadDim; ++j) scaled[j] = row[j] * kScale;
          host::FloatToBf16(scaled, queries_.data() + i * kHeadDim, kHeadDim);
        }
      });
      for (int h = 0; h < heads; ++h) {
        auto* scores = scores_.data() + h * kScores;
        tiles_[h] = [scores](int r0, int rows, int n0, int width,
                             const std::uint16_t* tile) {
          for (int r = 0; r < rows; ++r)
            std::memcpy(scores + std::size_t(r0 + r) * kRows + n0,
                        tile + r * 128, width * sizeof(*tile));
        };
        calls_[h] = {ids[h], nullptr, kRows, nullptr,
                     queries_.data() + h * kQuery, &tiles_[h]};
      }
      timing.prepare += Elapsed(mark);
      const auto calls = std::span(calls_.data(), heads);
      mark = Clock::now();
      gemm_.Run(calls);
      timing.qk += Elapsed(mark);
      timing.qk_busy += gemm_.TakeBusyMs();

      mark = Clock::now();
      host::ParallelFor(std::size_t(heads) * kRows, 16,
                        [&](std::size_t first, std::size_t last) {
        std::array<float, kRows> row;
        for (auto i = first; i < last; ++i)
          host::SoftmaxRowBf16(scores_.data() + i * kRows, kRows, 0, kRows, row.data());
      });
      timing.softmax += Elapsed(mark);

      mark = Clock::now();
      for (int h = 0; h < heads; ++h) {
        auto* ctx = output_ + (h0 + h) * kHeadDim;
        tiles_[h] = [ctx](int r0, int rows, int n0, int width,
                          const std::uint16_t* tile) {
          for (int r = 0; r < rows; ++r)
            host::Bf16ToFloat(tile + r * 128,
                              ctx + std::size_t(r0 + r) * kWidth + n0, width);
        };
        calls_[h] = {ids[heads + h], nullptr, kRows, nullptr,
                     scores_.data() + h * kScores, &tiles_[h]};
      }
      gemm_.Run(calls);
      timing.pv += Elapsed(mark);
      timing.pv_busy += gemm_.TakeBusyMs();
    }
    timing.wall = Elapsed(begin);
    return timing;
  }

private:
  Gemm& gemm_;
  Gemm::Scratch scratch_;
  int group_;
  const float* qkv_;
  float* output_;
  std::vector<std::uint16_t> queries_, scores_;
  std::array<Gemm::Scratch::Spec, 2 * kHeads> operands_;
  std::array<Gemm::Epilogue, kHeads> tiles_;
  std::array<Gemm::Call, kHeads> calls_;
};

void Verify(std::span<const float> cpu, std::span<const float> npu) {
  double difference = 0, a2 = 0, b2 = 0, dot = 0;
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    const double a = cpu[i], b = npu[i];
    difference += (a - b) * (a - b);
    a2 += a * a;
    b2 += b * b;
    dot += a * b;
  }
  const double l2 = std::sqrt(difference / a2), cosine = dot / std::sqrt(a2 * b2);
  std::cout << std::setprecision(8) << "relative_l2=" << l2 << " cosine=" << cosine << '\n';
  if (!(l2 < 0.06 && cosine > 0.995))
    throw std::runtime_error("NPU attention failed the CPU reference error bounds");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2 || argc > 5)
      throw std::runtime_error("usage: attention FIXTURE_DIR [ITERATIONS [HEAD_GROUP [QKV_F32]]]");
    const int iterations = argc > 2 ? Positive(argv[2], "iterations") : 20;
    const int group = argc > 3 ? Positive(argv[3], "head group") : 10;
    if (group > kHeads) throw std::runtime_error("head group cannot exceed 20");
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
                  std::endian::native == std::endian::little);
    const bool fixed_qkv = argc > 4;
    std::vector<float> qkv = fixed_qkv ? Read(argv[4], kElements * 3) :
                                        std::vector<float>(kElements * 3);
    if (setenv("GUFO_NPU_PROFILE", "1", 1) != 0)
      throw std::runtime_error("could not enable GUFO_NPU_PROFILE");
    auto device = gufo::npu::Device::Open();
    auto gemm = Gemm::Open(device, gufo::npu::FindDesign("bfpgemm"),
                           kScratch + (fixed_qkv ? 0 : std::size_t(8) << 20));
    if (!fixed_qkv) {
      const std::filesystem::path dir(argv[1]);
      const auto x = Read(dir / "x.f32", kElements);
      const auto scale = Read(dir / "ln1_w.f32", kWidth);
      const auto bias = Read(dir / "ln1_b.f32", kWidth);
      const auto qkv_bias = Read(dir / "qkv_b.f32", kStride);
      const auto weights = Read(dir / "qkv_w.f32", std::size_t(kStride) * kWidth);
      const int projection = gemm.Upload(kStride, kWidth, weights);
      std::vector<float> normalized(kElements);
      host::LayerNormRows(x.data(), normalized.data(), kRows, kWidth,
                          scale.data(), bias.data(), 1e-5f);
      gemm.Run(projection, normalized.data(), kRows, qkv.data());
      if (!(gemm.TakeBusyMs() > 0.0)) throw std::runtime_error("QKV projection did not run on NPU");
      host::ParallelFor(kRows, 32, [&](std::size_t first, std::size_t last) {
        for (auto r = first; r < last; ++r)
          for (int j = 0; j < kStride; ++j) qkv[r * kStride + j] += qkv_bias[j];
      });
    }

    std::vector<float> cpu(kElements), npu(kElements);
    const host::AttentionArgs args{qkv.data(), kStride, qkv.data() + kWidth, kStride,
        qkv.data() + 2 * kWidth, kStride, cpu.data(), kWidth, kRows, kHeads, kHeads,
        kHeadDim, kHeadDim, kScale};
    const host::KeyRange all = [](std::size_t, std::size_t* lo, std::size_t* hi) {
      *lo = 0; *hi = kRows;
    };
    AttentionBenchmark bench(gemm, group, qkv.data(), npu.data());
    host::Attention(args, all);
    bench.Run();
    Verify(cpu, npu);
    std::vector<double> cpu_wall, npu_wall;
    cpu_wall.reserve(iterations);
    npu_wall.reserve(iterations);
    Timing sums;
    for (int i = 0; i < iterations; ++i) {
      const auto run_cpu = [&] {
        const auto start = Clock::now();
        host::Attention(args, all);
        cpu_wall.push_back(Elapsed(start));
      };
      if (i % 2 == 0) run_cpu();
      const auto t = bench.Run();
      if (!(t.qk_busy > 0.0 && t.pv_busy > 0.0))
        throw std::runtime_error("missing NPU dispatch evidence for QK or PV");
      npu_wall.push_back(t.wall);
      sums.prepare += t.prepare;
      sums.qk += t.qk;
      sums.softmax += t.softmax;
      sums.pv += t.pv;
      sums.qk_busy += t.qk_busy;
      sums.pv_busy += t.pv_busy;
      if (i % 2 != 0) run_cpu();
    }
    Verify(cpu, npu);
    std::cout << std::fixed << std::setprecision(3)
              << "device=" << device.name() << " host_threads=" << host::Threads()
              << " head_group=" << group << " iterations=" << iterations << '\n'
              << "cpu_p50_ms=" << Percentile(cpu_wall, .50)
              << " cpu_p95_ms=" << Percentile(cpu_wall, .95) << '\n'
              << "npu_path_p50_ms=" << Percentile(npu_wall, .50)
              << " npu_path_p95_ms=" << Percentile(npu_wall, .95) << '\n'
              << "prepare_mean_ms=" << sums.prepare / iterations
              << " qk_mean_ms=" << sums.qk / iterations
              << " host_softmax_mean_ms=" << sums.softmax / iterations
              << " pv_mean_ms=" << sums.pv / iterations
              << " qk_busy_mean_ms=" << sums.qk_busy / iterations
              << " pv_busy_mean_ms=" << sums.pv_busy / iterations << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "attention: " << e.what() << '\n';
    return 1;
  }
}
