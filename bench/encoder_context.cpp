#include "npu_encoder_attention.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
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
  std::array<std::vector<double>, 4> phases;
  void Add(std::array<double, 4> sample) {
    for (std::size_t i = 0; i < phases.size(); ++i) phases[i].push_back(sample[i]);
  }
  void Report(std::string_view mode) {
    constexpr std::array names{"qkv", "attention", "output_projection", "total"};
    for (std::size_t i = 0; i < phases.size(); ++i) {
      auto& s = phases[i];
      std::ranges::sort(s);
      const auto at = [&](double p) { return s[static_cast<std::size_t>(std::ceil(p * s.size())) - 1]; };
      std::cout << mode << ' ' << names[i] << " p50=" << at(.5) << " p95=" << at(.95) << " ms\n";
    }
  }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::invalid_argument("usage: encoder_context FIXTURE_DIR SHARED_DESIGNS FULL_ATTENTION_DIR ITERATIONS");
    const std::filesystem::path fixture(argv[1]), design(argv[2]);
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
    Attention shared(bfp.program(), design);
    auto standalone = npu::Program::Load(dev, design / "bfpgemm.xclbin");
    Attention split(standalone, design);
    Attention full(dev, argv[3]);
    const auto epilogue = shared.ProjectionEpilogue(qb);
    const auto add_bias = [&] {
      npu::host::ParallelFor(Rows, 32, [&](std::size_t first, std::size_t last) {
        for (auto r = first; r < last; ++r)
          for (std::size_t c = 0; c < qb.size(); ++c) qkv[r * qb.size() + c] += qb[c];
      });
    };
    const auto run = [&](Attention& attention, bool direct = false, bool full_width = false) {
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
      if (direct) attention.RunPacked(attended.data());
      else attention.Run(qkv.data(), attended.data());
      const auto a = Clock::now();
      gemm.Run(o_id, attended.data(), Rows, actual.data());
      const auto o = Clock::now();
      return std::array{Ms(q - start).count(), Ms(a - q).count(), Ms(o - a).count(), Ms(o - start).count()};
    };
    run(shared);
    const auto expected_qkv = qkv, expected_attended = attended, expected_output = actual;
    if (!std::ranges::all_of(expected_output, [](float f) { return std::isfinite(f); }) ||
        std::ranges::none_of(expected_output, [](float f) { return f != 0.0f; }))
      throw std::runtime_error("invalid shared output");
    stock.Run(sq, norm.data(), Rows, qkv.data());
    add_bias();
    stock.Run(so, attended.data(), Rows, actual.data());
    if (qkv != expected_qkv || actual != expected_output)
      throw std::runtime_error("four-column projection differs from stock Gufo on the same inputs");
    const auto check = [&](bool direct = false) {
      if ((!direct && qkv != expected_qkv) || attended != expected_attended || actual != expected_output)
        throw std::runtime_error("projection or attention tensor changed between dispatches");
    };
    run(split);
    check();
    run(shared, true);
    check(true);
    run(full, false, true);
    check();
    std::array<Samples, 4> samples;
    const std::array<Attention*, 4> modes{&shared, &split, &shared, &full};
    for (int i = 0; i < iterations; ++i) {
      for (int shift = 0; shift < 4; ++shift) {
        const int mode = (i + shift) % 4;
        samples[mode].Add(run(*modes[mode], mode == 2, mode == 3));
        check(mode == 2);
      }
    }
    samples[0].Report("shared");
    samples[1].Report("split");
    samples[2].Report("shared_direct");
    samples[3].Report("full_width_split");
    std::cout << "stock GEMM, split, shared, direct packing and full width: all compared tensors identical\n";
  } catch (const std::exception& e) {
    std::cerr << "encoder_context: " << e.what() << '\n';
    return 1;
  }
}
