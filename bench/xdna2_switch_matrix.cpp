#include <gufo/ext/experimental/npu.hpp>

#include "cascade_encoder_attention.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace npu = gufo::npu;
using Clock = std::chrono::steady_clock;
using Cascade = whisper_turbo::CascadeEncoderAttention;
constexpr int kRows = 1500, kWidth = 1280;
constexpr std::size_t kElements = std::size_t{kRows} * kWidth;

std::vector<float> Read(const fs::path& path, std::size_t count) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input || input.tellg() != static_cast<std::streamoff>(count * sizeof(float)))
    throw std::runtime_error("missing or wrong-sized fixture: " + path.string());
  std::vector<float> out(count);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(out.data()),
                  static_cast<std::streamsize>(count * sizeof(float))))
    throw std::runtime_error("failed reading: " + path.string());
  return out;
}

unsigned Number(std::string_view text) {
  unsigned value{};
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size())
    throw std::invalid_argument("not an unsigned integer: " + std::string(text));
  return value;
}

double Us(Clock::duration d) {
  return std::chrono::duration<double, std::micro>(d).count();
}

bool Equal(std::span<const float> actual, std::span<const float> expected) {
  return std::equal(actual.begin(), actual.end(), expected.begin(), expected.end(),
                    [](float a, float b) {
                      return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
                    });
}

struct Scenario {
  const char* id;
  const char* arm;
  std::string_view order;
  unsigned delay_us = 0;
};
constexpr Scenario kScenarios[] = {
    {"S01", "steady", "BBBB"},
    {"S02", "steady", "AAAA"},
    {"S03", "A_first", "ABAB"},
    {"S03", "B_first", "BABA"},
    {"S04", "recovery", "ABBB"},
    {"S05", "recovery", "BAAA"},
    {"S06", "delay", "AB", 0},
    {"S06", "delay", "AB", 250},
    {"S06", "delay", "AB", 1000},
    {"S06", "delay", "AB", 3000},
    {"S06", "delay", "AB", 10000},
    {"S06", "delay", "AB", 50000},
    {"S08", "reuse_A_BO", "ABAB"},
    {"S08", "alternate_A_BO", "ABaB"},
};

struct Input {
  std::vector<float> qkv;
  std::vector<float> a_ref, b_ref;
};

struct Sample {
  Clock::time_point start, stop;
  Cascade::Timing cascade{};
  double sequence_gap_us{};
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::runtime_error("usage: xdna2_switch_matrix FIXTURE CASCADE_DIR ROUNDS SEED");
    if (std::endian::native != std::endian::little || !std::numeric_limits<float>::is_iec559)
      throw std::runtime_error("fixture requires little-endian IEEE float");
    const auto rounds = Number(argv[3]);
    const auto seed = Number(argv[4]);
    if (!rounds) throw std::invalid_argument("ROUNDS must be positive");
    std::mt19937 rng(seed);
    // stdout is CSV; stderr holds native dispatch details keyed by seq.
    if (setenv("GUFO_NPU_PROFILE", "1", 1) != 0)
      throw std::runtime_error("could not enable GUFO_NPU_PROFILE");
    npu::host::SharePool pool(0, 1);
    const fs::path fixture(argv[1]), designs(argv[2]);
    std::fprintf(stderr, "switch_setup rows=%d width=%d seed=%u rounds=%u host_threads=%u\n",
                 kRows, kWidth, seed, rounds, static_cast<unsigned>(npu::host::Threads()));
    std::fprintf(stderr, "S07=unsupported no vetted configuration-only pair for the exact native images\n"
                         "S08=control cascade_BO_reuse_vs_separate_in_same_A_context; cross_operator_BO_sharing=unsupported\n"
                         "S09=use encoder_block_warm historical fixed_QKV controls, not this timing matrix\n");
    auto device = npu::Device::Open();
    auto gemm = npu::BfpGemm::Open(device, npu::FindDesign("bfpgemm"), std::size_t{64} << 20);
    const auto upload = [&](const char* name, int n) {
      return gemm.Upload(n, kWidth, Read(fixture / name, std::size_t(n) * kWidth));
    };
    const int qkv_id = upload("qkv_w.f32", 3 * kWidth), out_id = upload("out_w.f32", kWidth);
    const auto x = Read(fixture / "x.f32", kElements);
    const auto norm_w = Read(fixture / "ln1_w.f32", kWidth);
    const auto norm_b = Read(fixture / "ln1_b.f32", kWidth);
    const auto qkv_b = Read(fixture / "qkv_b.f32", 3 * kWidth);
    auto a_program = npu::Program::Load(device, designs / Cascade::Image);
    Cascade a(a_program, designs), alternate_a(a_program, designs);
    std::vector<float> input(kElements), norm(kElements);
    std::array<Input, 3> inputs;
    for (std::size_t id = 0; id < inputs.size(); ++id) {
      auto& in = inputs[id];
      in.qkv.resize(3 * kElements);
      in.a_ref.resize(kElements);
      in.b_ref.resize(kElements);
      if (id != 0) {
        // Jointly permuting full fixture rows keeps Q/K/V on their real scale.
        std::array<int, kRows> indexes;
        for (int i = 0; i < kRows; ++i) indexes[i] = i;
        std::shuffle(indexes.begin(), indexes.end(), rng);
        for (int i = 0; i < kRows; ++i)
          std::copy_n(x.data() + indexes[i] * kWidth, kWidth, input.data() + i * kWidth);
      }
      npu::host::LayerNormRows(id ? input.data() : x.data(), norm.data(), kRows, kWidth,
                              norm_w.data(), norm_b.data(), 1e-5f);
      gemm.Run(qkv_id, norm.data(), kRows, in.qkv.data());
      npu::host::ParallelFor(kRows, 32, [&](std::size_t first, std::size_t last) {
        for (auto row = first; row < last; ++row)
          for (int col = 0; col < 3 * kWidth; ++col)
            in.qkv[row * (3 * kWidth) + col] += qkv_b[col];
      });
      a.Run(in.qkv.data(), in.a_ref.data());
      a.Run(in.qkv.data(), input.data());
      if (!Equal(input, in.a_ref) || !std::ranges::all_of(in.a_ref, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("A isolated reference not repeatable and finite");
      gemm.Run(out_id, in.a_ref.data(), kRows, in.b_ref.data());
      gemm.Run(out_id, in.a_ref.data(), kRows, input.data());
      if (!Equal(input, in.b_ref) || !std::ranges::all_of(in.b_ref, [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("B isolated reference not repeatable and finite");
    }

    std::array<std::vector<float>, 4> output;
    for (auto& slot : output) slot.resize(kElements);
    const auto epoch = Clock::now();
    std::uint64_t seq = 0;
    auto last_stop = epoch;
    char previous = '-';
    bool identical = true;
    auto case_order = std::to_array(kScenarios);
    std::puts("seq,round,scenario,arm,position,op,previous,input,requested_delay_us,"
              "sequence_gap_us,begin_us,end_us,wall_us,a_pack_us,a_to_us,a_start_wait_us,"
              "a_from_us,a_unpack_us,bitwise_equal");
    for (unsigned round = 0; round < rounds; ++round) {
      std::shuffle(case_order.begin(), case_order.end(), rng);
      const auto input_id = round % inputs.size();
      const auto& in = inputs[input_id];
      for (const auto& scenario : case_order) {
        std::array<Sample, 4> samples;
        const auto before = previous;
        for (std::size_t i = 0; i < scenario.order.size(); ++i) {
          const auto op = scenario.order[i];
          if (i == 1 && scenario.delay_us)
            std::this_thread::sleep_for(std::chrono::microseconds(scenario.delay_us));
          auto& s = samples[i];
          std::fprintf(stderr, "switch_begin seq=%llu op=%c\n",
                       static_cast<unsigned long long>(seq + i), op);
          s.start = Clock::now();
          s.sequence_gap_us = Us(s.start - last_stop);
          if (op == 'B') gemm.Run(out_id, in.a_ref.data(), kRows, output[i].data());
          else s.cascade = (op == 'A' ? a : alternate_a).RunProfiled(in.qkv.data(), output[i].data());
          s.stop = last_stop = Clock::now();
          previous = op;
        }
        // Validate outside the sequence so an intervening full tensor scan is
        // not accidentally measured as a zero-delay handoff.
        for (std::size_t i = 0; i < scenario.order.size(); ++i) {
          const auto op = scenario.order[i];
          const auto& s = samples[i];
          const auto& t = s.cascade;
          const bool same = Equal(output[i], op == 'B' ? in.b_ref : in.a_ref);
          identical &= same;
          std::printf("%llu,%u,%s,%s,%zu,%c,%c,%zu,%u,%.3f,%.3f,%.3f,%.3f,",
                      static_cast<unsigned long long>(seq++), round, scenario.id, scenario.arm,
                      i + 1, op, i ? scenario.order[i - 1] : before, input_id,
                      i == 1 ? scenario.delay_us : 0, s.sequence_gap_us,
                      Us(s.start - epoch), Us(s.stop - epoch), Us(s.stop - s.start));
          if (op == 'B') std::printf(",,,,,%d\n", same ? 1 : 0);
          else std::printf("%.3f,%.3f,%.3f,%.3f,%.3f,%d\n", t.pack_ms * 1000,
                           t.sync_to_ms * 1000, t.dispatch_ms * 1000, t.sync_from_ms * 1000,
                           t.unpack_ms * 1000, same ? 1 : 0);
        }
      }
    }
    return identical ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "xdna2_switch_matrix: %s\n", error.what());
    return 1;
  }
}
