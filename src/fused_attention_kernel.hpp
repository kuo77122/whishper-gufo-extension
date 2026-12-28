#pragma once

#include <gufo/ext/experimental/npu.hpp>

#include <xrt/experimental/xrt_elf.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/experimental/xrt_module.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

std::vector<char> BuildFusedAttentionElf();

namespace whisper_bench {
namespace host = gufo::npu::host;
inline constexpr int kRows = 1500, kPaddedRows = 1536, kHeads = 20, kHeadDim = 64;
inline constexpr int kWidth = kHeads * kHeadDim, kStride = 3 * kWidth;
inline constexpr float kScale = 1.0f / 8.0f;
inline constexpr std::size_t kElements = std::size_t{kRows} * kWidth;

class FusedAttentionPlan {
public:
  explicit FusedAttentionPlan(const std::string& path)
      : xclbin(path), name(FindKernel(xclbin)), elf_data(BuildFusedAttentionElf()),
        elf(elf_data.data(), elf_data.size()) {}

  FusedAttentionPlan(const std::string& path, const std::filesystem::path& instructions)
      : xclbin(path), name(FindKernel(xclbin)), elf_data(ReadInstructions(instructions)),
        elf(elf_data.data(), elf_data.size()) {}

  const xrt::xclbin xclbin;
  const std::string name;
  const std::vector<char> elf_data;
  const xrt::elf elf;

private:
  static std::vector<char> ReadInstructions(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot read attention ELF: " + path.string());
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
  }

  static std::string FindKernel(const xrt::xclbin& xclbin) {
    for (const auto& kernel : xclbin.get_kernels()) {
      auto name = kernel.get_name();
      if (name.starts_with("MLIR_AIE")) return name;
    }
    throw std::runtime_error("xclbin has no MLIR_AIE kernel");
  }
};

class FusedAttention {
public:
  struct Timing { double pack_to_ms, run_ms, from_unpack_ms, total_ms; };

  explicit FusedAttention(const FusedAttentionPlan& plan)
      : context_(Register(device_, plan.xclbin)), module_(plan.elf),
        kernel_(context_, module_, plan.name),
        output_(device_, PaddedBoBytes(kTensorBytes)), query_(device_, PaddedBoBytes(kTensorBytes)),
        kv_(device_, PaddedBoBytes(2 * kTensorBytes)), run_(kernel_) {
    run_.set_arg(0, 3);
    run_.set_arg(1, 0);
    run_.set_arg(2, 0);
    run_.set_arg(3, static_cast<const xrt::bo&>(output_));
    run_.set_arg(4, static_cast<const xrt::bo&>(query_));
    run_.set_arg(5, static_cast<const xrt::bo&>(kv_));
  }

  void PoisonOutput() {
    std::fill_n(out_, kPaddedElements, kPoison);
    output_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  }

  // Input is interleaved FP32 [1500, Q|K|V]; output is FP32 [1500,1280].
  Timing Run(const float* qkv, float* output) {
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
    // The core scales Q itself and masks keys 1500 through 1535.
    host::ParallelFor(kRows, 32, [&](std::size_t first, std::size_t last) {
      for (auto row = first; row < last; ++row) {
        const auto* src = qkv + row * kStride;
        const auto offset = row * kWidth;
        host::FloatToBf16(src, q_ + offset, kWidth);
        host::FloatToBf16(src + kWidth, k_ + offset, kWidth);
        host::FloatToBf16(src + 2 * kWidth, v_ + offset, kWidth);
      }
    });
    std::fill(q_ + kElements, q_ + kPaddedElements, 0);
    std::fill(k_ + kElements, k_ + kPaddedElements, 0);
    std::fill(v_ + kElements, v_ + kPaddedElements, 0);
    query_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    kv_.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    const auto dispatched = Clock::now();
    run_.start();
    if (run_.wait2(std::chrono::seconds(10)) == std::cv_status::timeout) {
      run_.abort();
      throw std::runtime_error("fused NPU dispatch timed out after 10 seconds");
    }
    const auto completed = Clock::now();
    output_.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    host::ParallelFor(kRows, 32, [&](std::size_t first, std::size_t last) {
      host::Bf16ToFloat(out_ + first * kWidth, output + first * kWidth, (last - first) * kWidth);
    });
    const auto end = Clock::now();
    return {Milliseconds(dispatched - start).count(), Milliseconds(completed - dispatched).count(),
            Milliseconds(end - completed).count(), Milliseconds(end - start).count()};
  }

  void VerifyWrites() const {
    if (std::find(out_, out_ + kPaddedElements, kPoison) != out_ + kPaddedElements)
      throw std::runtime_error("fused NPU dispatch left poisoned output elements unwritten");
  }

private:
  static constexpr std::size_t kPaddedElements = std::size_t{kPaddedRows} * kWidth;
  static constexpr std::size_t kTensorBytes = kPaddedElements * sizeof(std::uint16_t);
  static constexpr std::uint16_t kPoison = 0x7fc1;  // BF16 quiet NaN

  static std::size_t PaddedBoBytes(std::size_t bytes) {
    constexpr std::size_t alignment = 1 << 20;
    return (bytes + alignment - 1) / alignment * alignment;
  }

  static xrt::hw_context Register(xrt::device& device, const xrt::xclbin& xclbin) {
    device.register_xclbin(xclbin);
    return xrt::hw_context(device, xclbin.get_uuid());
  }

  xrt::device device_{0};
  xrt::hw_context context_;
  xrt::module module_;
  xrt::ext::kernel kernel_;
  xrt::ext::bo output_, query_, kv_;
  xrt::run run_;
  std::uint16_t* out_ = output_.map<std::uint16_t*>();
  std::uint16_t* q_ = query_.map<std::uint16_t*>();
  std::uint16_t* k_ = kv_.map<std::uint16_t*>();
  std::uint16_t* v_ = k_ + kPaddedElements;
};
}  // namespace whisper_bench
