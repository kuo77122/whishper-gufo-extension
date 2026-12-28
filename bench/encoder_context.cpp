#include "npu_encoder_attention.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace npu = gufo::npu;
using Attention = whisper_turbo::NpuEncoderAttention;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
constexpr int Width = Attention::Width, Rows = Attention::Rows;
constexpr std::size_t Elements = std::size_t(Width) * Rows;

std::vector<float> Read(const std::filesystem::path& path, std::size_t count) {
  const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
  std::vector<float> data(count);
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (file.tellg() != bytes || !file.seekg(0) || !file.read(reinterpret_cast<char*>(data.data()), bytes))
    throw std::runtime_error("missing or incorrectly sized fixture: " + path.string());
  return data;
}

struct Samples {
  std::array<std::vector<double>, 6> phases;
  void Add(std::array<double, 6> sample) {
    for (std::size_t i = 0; i < phases.size(); ++i) phases[i].push_back(sample[i]);
  }
  void Report(std::string_view mode) {
    constexpr std::array names{"qkv", "attention_with_switches", "output_projection", "total", "to_attn", "to_mm"};
    for (std::size_t i = 0; i < phases.size(); ++i) {
      auto& s = phases[i];
      std::ranges::sort(s);
      if (i >= 4 && s.back() == 0) continue;
      const auto at = [&](double p) { return s[static_cast<std::size_t>(std::ceil(p * s.size())) - 1]; };
      std::cout << mode << ' ' << names[i] << " p50=" << at(.5) << " p95=" << at(.95) << " ms\n";
    }
  }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 5 || argc > 7)
      throw std::invalid_argument("usage: encoder_context FIXTURE_DIR BFP_DESIGNS FULL_ATTENTION_DIR ITERATIONS [WARM_SWITCH_DIR [QKV_DUMP]]");
    const bool warm = argc >= 6;
    const std::filesystem::path fixture(argv[1]), design(argv[2]), attention_design(argv[3]);
    const std::string_view arg(argv[4]);
    int iterations = 0;
    const auto [end, ec] = std::from_chars(arg.begin(), arg.end(), iterations);
    if (ec != std::errc{} || end != arg.end() || iterations < 1)
      throw std::invalid_argument("iterations must be a positive integer");
    if (std::filesystem::exists(design / "bfpgemm_s.xclbin"))
      throw std::invalid_argument("probe requires all GEMMs to use the same image; omit bfpgemm_s.xclbin");
    npu::host::SharePool pool(0, 1);
    const auto x = Read(fixture / "x.f32", Elements);
    const auto scale = Read(fixture / "ln1_w.f32", Width);
    const auto shift = Read(fixture / "ln1_b.f32", Width);
    const auto qb = Read(fixture / "qkv_b.f32", 3 * Width);
    std::vector<float> norm(Elements), qkv(3 * Elements), attended(Elements), actual(Elements);
    npu::host::LayerNormRows(x.data(), norm.data(), Rows, Width, scale.data(), shift.data(), 1e-5f);
    auto dev = npu::Device::Open();
    auto bfp = npu::BfpGemm::Open(dev, design, std::size_t{32} << 20);
    auto stock = npu::BfpGemm::Open(dev, npu::FindDesign("bfpgemm"), std::size_t{32} << 20);
    const auto qw = Read(fixture / "qkv_w.f32", 3 * Width * Width);
    const auto ow = Read(fixture / "out_w.f32", Width * Width);
    const auto iq = bfp.Upload(3 * Width, Width, qw), io = bfp.Upload(Width, Width, ow);
    const auto sq = stock.Upload(3 * Width, Width, qw), so = stock.Upload(Width, Width, ow);
    const auto& tested_attention = warm ? attention_design : design;
    Attention shared(bfp.program(), tested_attention);
    auto standalone = npu::Program::Load(dev, warm ? attention_design / Attention::Image : design / "bfpgemm.xclbin");
    Attention split(standalone, tested_attention);
    std::optional<Attention> full;
    if (!warm) full.emplace(dev, attention_design);
    npu::Instructions to_attn, to_mm;
    if (warm) {
      const std::filesystem::path switches(argv[5]);
      to_attn = bfp.program().LoadInstructions(switches / "to_attn.txn");
      to_mm = bfp.program().LoadInstructions(switches / "to_mm.txn");
    }
    const auto epilogue = shared.ProjectionEpilogue(qb);
    const auto add_bias = [&] {
      npu::host::ParallelFor(Rows, 32, [&](std::size_t first, std::size_t last) {
        for (auto r = first; r < last; ++r)
          for (std::size_t c = 0; c < qb.size(); ++c) qkv[r * qb.size() + c] += qb[c];
      });
    };
    const auto run = [&](Attention* attention, bool direct = false, bool full_width = false) {
      auto& gemm = full_width ? stock : bfp;
      const int q_id = full_width ? sq : iq, o_id = full_width ? so : io;
      // The previous arm must not determine the first measured context.
      gemm.Run(o_id, norm.data(), Rows, actual.data());
      const auto start = Clock::now();
      if (direct) {
        gemm.Run({q_id, norm.data(), Rows, nullptr, nullptr, &epilogue});
      } else {
        gemm.Run(q_id, norm.data(), Rows, qkv.data());
        add_bias();
      }
      const auto q = Clock::now();
      const bool switch_now = warm && attention == &shared;
      if (switch_now) bfp.program().Start(to_attn, std::span<const npu::Buffer* const>{}).Wait();
      const auto switched = switch_now ? Clock::now() : q;
      if (direct) {
        attention->RunPacked(attended.data());
      } else if (attention) {
        attention->Run(qkv.data(), attended.data());
      } else {
        const float* data = qkv.data();
        npu::host::Attention(
            {data, 3 * Width, data + Width, 3 * Width, data + 2 * Width, 3 * Width,
             attended.data(), Width, Rows, Attention::Heads, Attention::Heads,
             Attention::HeadWidth, Attention::HeadWidth, 0.125f},
            [](std::size_t, std::size_t* lo, std::size_t* hi) { *lo = 0; *hi = Rows; });
      }
      const auto begin_back = switch_now ? Clock::now() : q;
      if (switch_now) bfp.program().Start(to_mm, std::span<const npu::Buffer* const>{}).Wait();
      const auto a = Clock::now();
      gemm.Run(o_id, attended.data(), Rows, actual.data());
      const auto o = Clock::now();
      return std::array{Ms(q - start).count(), Ms(a - q).count(), Ms(o - a).count(), Ms(o - start).count(),
                        Ms(switched - q).count(), switch_now ? Ms(a - begin_back).count() : 0.0};
    };
    run(&split);
    const auto expected_qkv = qkv, expected_attended = attended, expected_output = actual;
    if (argc == 7) {
      std::ofstream dump(argv[6], std::ios::binary);
      if (!dump.write(reinterpret_cast<const char*>(expected_qkv.data()),
                      static_cast<std::streamsize>(expected_qkv.size() * sizeof(float))))
        throw std::runtime_error("could not write QKV fixture");
    }
    if (!std::ranges::all_of(expected_output, [](float f) { return std::isfinite(f); }) ||
        std::ranges::none_of(expected_output, [](float f) { return f != 0.0f; }))
      throw std::runtime_error("invalid reference output");
    stock.Run(sq, norm.data(), Rows, qkv.data());
    add_bias();
    stock.Run(so, attended.data(), Rows, actual.data());
    if (qkv != expected_qkv || actual != expected_output)
      throw std::runtime_error("four-column projection differs from stock Gufo on the same inputs");
    const auto check = [&](bool direct = false) {
      if ((!direct && qkv != expected_qkv) || attended != expected_attended || actual != expected_output)
        throw std::runtime_error("projection or attention tensor changed between dispatches");
    };
    run(&shared);
    check();
    run(&shared, true);
    check(true);
    if (full) {
      run(&*full, false, true);
      check();
    }
    std::array<Samples, 4> samples;
    const std::array<Attention*, 4> modes{&shared, &split, &shared, full ? &*full : nullptr};
    if (warm) {
      run(nullptr);
      double difference = 0, signal = 0;
      for (std::size_t i = 0; i < Elements; ++i) {
        const double delta = attended[i] - expected_attended[i];
        difference += delta * delta;
        signal += double{attended[i]} * attended[i];
      }
      const auto error = std::sqrt(difference / signal);
      std::cout << "cpu_reference_relative_l2=" << error << '\n';
      if (!(error < .01))
        throw std::runtime_error("both NPU attention paths agree, but their output differs from the CPU reference by 1% or more");
    }
    for (int i = 0; i < iterations; ++i) {
      for (int shift = 0; shift < 4; ++shift) {
        const int mode = (i + shift) % 4;
        samples[mode].Add(run(modes[mode], mode == 2, !warm && mode == 3));
        if (!warm || mode != 3) check(mode == 2);
      }
    }
    samples[0].Report(warm ? "warm" : "shared");
    samples[1].Report("split");
    samples[2].Report(warm ? "warm_direct" : "shared_direct");
    samples[3].Report(warm ? "cpu_attention" : "full_width_split");
    std::cout << "all compared NPU tensors identical\n";
  } catch (const std::exception& e) {
    std::cerr << "encoder_context: " << e.what() << '\n';
    return 1;
  }
}
