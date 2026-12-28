#include "fused_attention_kernel.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
using namespace whisper_bench;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

std::vector<float> ReadQkv(const std::string& path) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
                std::endian::native == std::endian::little);
  constexpr auto bytes = static_cast<std::streamsize>(3 * kElements * sizeof(float));
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("cannot open QKV fixture: " + path);
  if (input.tellg() != bytes)
    throw std::runtime_error("QKV fixture must contain exactly " + std::to_string(bytes) +
                             " bytes (headerless float32 [1500,3840]): " + path);
  std::vector<float> qkv(3 * kElements);
  input.seekg(0);
  if (!input.read(reinterpret_cast<char*>(qkv.data()), bytes))
    throw std::runtime_error("cannot read QKV fixture: " + path);
  if (!std::all_of(qkv.begin(), qkv.end(), [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("QKV fixture contains non-finite values: " + path);
  return qkv;
}

int ParseIterations(std::string_view arg) {
  int n;
  const auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), n);
  if (error != std::errc{} || end != arg.data() + arg.size() || n < 1)
    throw std::runtime_error("iterations must be a positive integer or --check");
  return n;
}

void Verify(std::span<const float> cpu, std::span<const float> npu) {
  double reference = 0, actual = 0, difference = 0, dot = 0;
  for (std::size_t i = 0; i < cpu.size(); ++i) {
    const double a = cpu[i], b = npu[i];
    if (!std::isfinite(a) || !std::isfinite(b))
      throw std::runtime_error("non-finite attention output at element " + std::to_string(i));
    reference += a * a;
    actual += b * b;
    difference += (a - b) * (a - b);
    dot += a * b;
  }
  if (!(reference > 0 && actual > 0))
    throw std::runtime_error("attention output has zero norm; relative L2 and cosine are undefined");
  const double l2 = std::sqrt(difference / reference), cosine = dot / std::sqrt(reference * actual);
  std::cout << std::setprecision(8) << "relative_l2=" << l2 << " cosine=" << cosine << '\n';
  if (!(l2 < 0.06 && cosine > 0.995))
    throw std::runtime_error("fused NPU attention failed the CPU reference error bounds");
}

void PrintPercentiles(std::string_view name, std::vector<double>& samples) {
  std::sort(samples.begin(), samples.end());
  const auto at = [&](double p) { return samples[std::size_t(std::ceil(p * samples.size())) - 1]; };
  std::cout << name << "_p50_ms=" << at(.50) << ' ' << name << "_p95_ms=" << at(.95) << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 4 && std::string_view(argv[1]) == "--export-elf") {
      const FusedAttentionPlan plan(argv[2]);
      std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
      if (!out.write(plan.elf_data.data(), static_cast<std::streamsize>(plan.elf_data.size())))
        throw std::runtime_error("cannot write fused attention ELF");
      return 0;
    }
    if (argc < 3 || argc > 4)
      throw std::runtime_error("usage: fused_attention QKV_F32 XCLBIN [ITERATIONS|--check]\n"
                               "       fused_attention --export-elf XCLBIN OUTPUT");
    const bool check = argc == 4 && std::string_view(argv[3]) == "--check";
    const int iterations = argc == 4 && !check ? ParseIterations(argv[3]) : 20;
    const auto qkv = ReadQkv(argv[1]);
    const FusedAttentionPlan plan(argv[2]);

    std::vector<float> cpu(kElements);
    const host::AttentionArgs args{qkv.data(), kStride, qkv.data() + kWidth, kStride,
        qkv.data() + 2 * kWidth, kStride, cpu.data(), kWidth, kRows, kHeads, kHeads,
        kHeadDim, kHeadDim, kScale};
    const host::KeyRange all = [](std::size_t, std::size_t* lo, std::size_t* hi) {
      *lo = 0;
      *hi = kRows;
    };
    host::Attention(args, all);
    if (check) {
      if (!std::all_of(cpu.begin(), cpu.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("CPU reference contains non-finite output");
      std::cout << "check=ok kernel=" << plan.name << " elf_bytes=" << plan.elf_data.size() << '\n';
      return 0;
    }

    std::vector<float> npu(kElements);
    FusedAttention fused(plan);
    fused.PoisonOutput();
    fused.Run(qkv.data(), npu.data());
    fused.VerifyWrites();
    Verify(cpu, npu);

    std::vector<double> cpu_ms, pack_ms, run_ms, unpack_ms, total_ms;
    for (auto* samples : {&cpu_ms, &pack_ms, &run_ms, &unpack_ms, &total_ms})
      samples->reserve(iterations);
    const auto run_cpu = [&] {
      const auto start = Clock::now();
      host::Attention(args, all);
      cpu_ms.push_back(Milliseconds(Clock::now() - start).count());
    };
    for (int i = 0; i < iterations; ++i) {
      if (i % 2 == 0) run_cpu();
      const auto t = fused.Run(qkv.data(), npu.data());
      pack_ms.push_back(t.pack_to_ms);
      run_ms.push_back(t.run_ms);
      unpack_ms.push_back(t.from_unpack_ms);
      total_ms.push_back(t.total_ms);
      if (i % 2 != 0) run_cpu();
    }
    Verify(cpu, npu);
    std::cout << "kernel=" << plan.name << " host_threads=" << host::Threads()
              << " iterations=" << iterations << '\n' << std::fixed << std::setprecision(3);
    PrintPercentiles("cpu", cpu_ms);
    PrintPercentiles("fused_pack_to_device", pack_ms);
    PrintPercentiles("fused_run", run_ms);
    PrintPercentiles("fused_from_device_unpack", unpack_ms);
    PrintPercentiles("fused_total", total_ms);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "fused_attention: " << e.what() << '\n';
    return 1;
  }
}
