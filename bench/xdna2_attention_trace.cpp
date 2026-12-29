#include <gufo/ext/experimental/npu.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace npu = gufo::npu;
constexpr std::size_t kRows = 1500, kPadded = 1536, kWidth = 1280;
constexpr std::size_t kElements = kRows * kWidth, kStride = 3 * kWidth;
constexpr std::size_t kDataBytes = kPadded * kWidth * sizeof(std::uint16_t);
constexpr std::size_t kTraceBytes = 8 << 20;

std::vector<float> Read(const fs::path& path, std::size_t count) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
  if (!in || in.tellg() != bytes || !in.seekg(0))
    throw std::runtime_error("missing or wrong-sized fixture: " + path.string());
  std::vector<float> data(count);
  if (!in.read(reinterpret_cast<char*>(data.data()), bytes))
    throw std::runtime_error("failed reading: " + path.string());
  return data;
}

std::uint16_t Bf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

struct BfpPredecessor {
  npu::BfpGemm gemm;
  std::vector<float> input;
  std::vector<float> output;
  int weight;

  BfpPredecessor(npu::Device& device, const fs::path& fixture)
      : gemm(npu::BfpGemm::Open(device, npu::FindDesign("bfpgemm"), std::size_t{64} << 20)),
        input(kElements), output(kElements * 3),
        weight(gemm.Upload(kStride, kWidth, Read(fixture / "qkv_w.f32", kStride * kWidth))) {
    npu::host::LayerNormRows(Read(fixture / "x.f32", kElements).data(), input.data(), kRows, kWidth,
                           Read(fixture / "ln1_w.f32", kWidth).data(),
                           Read(fixture / "ln1_b.f32", kWidth).data(), 1e-5f);
  }
  void Run() { gemm.Run(weight, input.data(), kRows, output.data()); }
};

std::vector<std::uint16_t> Capture(npu::Device& device, const fs::path& design,
                                  std::span<const float> qkv, const fs::path& trace_file,
                                  BfpPredecessor* bfp) {
  auto program = npu::Program::Load(device, design / "cascade.xclbin");
  auto instructions = program.LoadInstructions(design / "cascade.insts");
  auto q = program.Allocate(kDataBytes, 3), k = program.Allocate(kDataBytes, 4);
  auto v = program.Allocate(kDataBytes, 5), o = program.Allocate(kDataBytes, 6);
  const std::span<std::uint16_t> tensors[]{q.as<std::uint16_t>(), k.as<std::uint16_t>(), v.as<std::uint16_t>()};
  const auto packed = [&](std::size_t tensor, std::size_t i) -> std::uint16_t {
    return i >= kElements ? 0 : Bf16(qkv[(i / kWidth) * kStride + tensor * kWidth + i % kWidth]);
  };
  for (std::size_t t = 0; t < 3; ++t)
    for (std::size_t i = 0; i < tensors[t].size(); ++i) tensors[t][i] = packed(t, i);
  q.ToDevice(); k.ToDevice(); v.ToDevice();
  auto output = o.as<std::uint16_t>();
  std::ranges::fill(output, 0x7fc1);  // Detect unwritten rows with a NaN sentinel.
  o.ToDevice();
  std::optional<npu::Buffer> trace;
  if (!trace_file.empty()) {
    trace.emplace(program.Allocate(kTraceBytes, 7));
    std::ranges::fill(trace->as<std::uint32_t>(), 0);
    trace->ToDevice();
  }
  if (bfp) bfp->Run();
  const auto start = std::chrono::steady_clock::now();
  if (trace) program.Start(instructions, {&q, &k, &v, &o, &*trace}).Wait();
  else program.Start(instructions, {&q, &k, &v, &o}).Wait();
  std::cout << (trace ? "traced" : "baseline") << " host_start_wait_ms="
            << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()
            << std::endl;
  o.FromDevice();
  if (!std::ranges::all_of(output.first(kElements), [](auto bits) { return (bits & 0x7f80) != 0x7f80; }))
    throw std::runtime_error("nonfinite or unwritten valid output");
  q.FromDevice(); k.FromDevice(); v.FromDevice();
  for (std::size_t t = 0; t < 3; ++t)
    for (std::size_t i = 0; i < tensors[t].size(); ++i)
      if (tensors[t][i] != packed(t, i)) throw std::runtime_error("packed input changed");
  if (trace) {
    trace->FromDevice();
    const auto words = trace->as<std::uint32_t>();
    const auto last = std::find_if(words.rbegin(), words.rend(), [](auto w) { return w != 0; });
    const auto written = static_cast<std::size_t>(last.base() - words.begin());
    if (!written || written == words.size()) throw std::runtime_error("trace buffer empty or full");
    std::ofstream raw(trace_file, std::ios::binary);
    if (!raw.write(reinterpret_cast<const char*>(words.data()), words.size_bytes()))
      throw std::runtime_error("failed writing trace");
    std::cout << "trace_extent_bytes=" << written * sizeof(std::uint32_t)
              << " trace_capacity_bytes=" << words.size_bytes() << '\n';
  }
  return {output.begin(), output.begin() + kElements};
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5 && argc != 6)
      throw std::invalid_argument("usage: xdna2_attention_trace QKV_F32 BASELINE_DIR TRACE_DIR TRACE_BIN [BFP_FIXTURE_DIR]");
    if (std::endian::native != std::endian::little) throw std::runtime_error("requires little-endian host");
    const auto qkv = Read(argv[1], kRows * kStride);
    auto device = npu::Device::Open();
    std::optional<BfpPredecessor> bfp;
    if (argc == 6) bfp.emplace(device, argv[5]);
    const auto baseline = Capture(device, argv[2], qkv, {}, bfp ? &*bfp : nullptr);
    const auto traced = Capture(device, argv[3], qkv, argv[4], bfp ? &*bfp : nullptr);
    if (baseline != traced) throw std::runtime_error("tracing changed valid output bits");
    std::cout << "equal_valid_bf16_elements=" << baseline.size()
              << " padded_input_rows=" << kPadded << " bfp_predecessor=" << bfp.has_value() << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
