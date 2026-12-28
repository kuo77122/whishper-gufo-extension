#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>

namespace {

namespace npu = gufo::npu;
constexpr std::size_t kSide = 8;
constexpr std::size_t kElements = kSide * kSide;
constexpr std::size_t kBytes = kElements * sizeof(float);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
using Reference = std::array<double, kElements>;

// Use exact binary fractions and keep Q and K in [-0.5, 0.5].
void FillInput(npu::Buffer& buffer, std::uint32_t& seed) {
  for (float& element : buffer.as<float>().first(kElements)) {
    seed = seed * 1664525u + 1013904223u;
    element = (static_cast<int>(seed >> 27) - 16) / 32.0f;
  }
  buffer.ToDevice(0, kBytes);
}

Reference Gemm(std::span<const float> a, std::span<const float> w) {
  Reference result{};
  for (std::size_t row = 0; row < kSide; ++row) {
    for (std::size_t col = 0; col < kSide; ++col) {
      double sum = 0;
      for (std::size_t d = 0; d < kSide; ++d)
        sum += static_cast<double>(a[row * kSide + d]) * w[d * kSide + col];
      result[row * kSide + col] = sum;
    }
  }
  return result;
}

Reference Attention(std::span<const float> q, std::span<const float> k,
                    std::span<const float> v) {
  Reference result{};
  const double scale = 1.0 / std::sqrt(static_cast<double>(kSide));
  for (std::size_t row = 0; row < kSide; ++row) {
    std::array<double, kSide> scores{};
    for (std::size_t key = 0; key < kSide; ++key) {
      double dot = 0;
      for (std::size_t d = 0; d < kSide; ++d)
        dot += static_cast<double>(q[row * kSide + d]) * k[key * kSide + d];
      scores[key] = dot * scale;
    }
    const double maximum = *std::max_element(scores.begin(), scores.end());
    double denominator = 0;
    for (double& score : scores) {
      score = std::exp(score - maximum);
      denominator += score;
    }
    for (std::size_t col = 0; col < kSide; ++col) {
      double weighted = 0;
      for (std::size_t key = 0; key < kSide; ++key)
        weighted += scores[key] * v[key * kSide + col];
      result[row * kSide + col] = weighted / denominator;
    }
  }
  return result;
}

struct Stats {
  std::size_t dispatches = 0;
  double min_error = std::numeric_limits<double>::infinity();
  double max_error = 0;
};

void DispatchAndCheck(const npu::Program& program,
                      const npu::Instructions& instructions,
                      const npu::Buffer& a, const npu::Buffer& b,
                      const npu::Buffer& c, npu::Buffer& out,
                      const Reference& reference, double tolerance,
                      std::string_view operation, Stats& stats) {
  auto values = out.as<float>().first(kElements);
  std::ranges::fill(values, std::numeric_limits<float>::quiet_NaN());
  out.ToDevice(0, kBytes);
  program.Start(instructions, {&a, &b, &c, &out}).Wait();
  out.FromDevice(0, kBytes);
  ++stats.dispatches;
  for (std::size_t i = 0; i < kElements; ++i) {
    const double error = std::abs(values[i] - reference[i]);
    if (!std::isfinite(values[i]) || error > tolerance) {
      std::cerr << std::setprecision(10) << operation << " dispatch "
                << stats.dispatches << " row " << i / kSide << " col "
                << i % kSide << ": got " << values[i] << ", expected "
                << reference[i] << ", abs error " << error << ", tolerance "
                << tolerance << '\n';
      throw std::runtime_error("output verification failed");
    }
    stats.min_error = std::min(stats.min_error, error);
    stats.max_error = std::max(stats.max_error, error);
  }
}

void Report(std::string_view name, const Stats& stats, double tolerance) {
  std::cout << name << ": dispatches=" << stats.dispatches
            << " min_abs_error=" << stats.min_error
            << " max_abs_error=" << stats.max_error
            << " abs_tolerance=" << tolerance << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5) {
    std::cerr << "Usage: joint_context XCLBIN GEMM_INSTS ATTN_INSTS [PAIRS]\n";
    return 2;
  }
  std::size_t pairs = 10;
  if (argc == 5) {
    const std::string_view arg(argv[4]);
    const auto end = arg.data() + arg.size();
    const auto [ptr, error] = std::from_chars(arg.data(), end, pairs);
    if (error != std::errc{} || ptr != end || pairs == 0) {
      std::cerr << "PAIRS must be a positive integer\n";
      return 2;
    }
  }

  try {
    auto device = npu::Device::Open();
    const auto program = npu::Program::Load(device, argv[1]);
    const auto gemm = program.LoadInstructions(argv[2]);
    const auto attention = program.LoadInstructions(argv[3]);
    auto a_or_q = program.Allocate(kBytes, 3);
    auto w = program.Allocate(kBytes, 4);
    auto k = program.Allocate(kBytes, 4);
    // GEMM does not read arg5, so it can share the V buffer.
    auto v = program.Allocate(kBytes, 5);
    auto out = program.Allocate(kBytes, 6);
    std::uint32_t seed = 0x73b50a41u;
    FillInput(w, seed);  // The only write and upload of W for the whole run.
    const auto weights = std::span<const float>(w.as<float>()).first(kElements);

    constexpr double kGemmTolerance = 1e-6;
    constexpr double kAttentionTolerance = 2e-5;
    Stats gemm_stats, attention_stats;
    for (std::size_t i = 0; i < pairs; ++i) {
      FillInput(v, seed);
      FillInput(a_or_q, seed);
      DispatchAndCheck(program, gemm, a_or_q, w, v, out,
                       Gemm(a_or_q.as<float>(), weights), kGemmTolerance,
                       "GEMM", gemm_stats);

      FillInput(a_or_q, seed);
      FillInput(k, seed);
      DispatchAndCheck(
          program, attention, a_or_q, k, v, out,
          Attention(a_or_q.as<float>(), k.as<float>(), v.as<float>()),
          kAttentionTolerance, "attention", attention_stats);
    }
    std::cout << "kernel=" << program.kernel_name()
              << " pairs=" << pairs << " weight_uploads=1\n";
    Report("GEMM", gemm_stats, kGemmTolerance);
    Report("attention", attention_stats, kAttentionTolerance);
  } catch (const std::exception& error) {
    std::cerr << "joint_context: " << error.what() << '\n';
    return 1;
  }
}
