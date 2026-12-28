#include "fused_attention_kernel.hpp"

#include <xrt/detail/xclbin.h>
#include <xrt/experimental/xrt_xclbin.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Bytes = std::span<const std::byte>;

Bytes Slice(Bytes bytes, std::size_t offset, std::size_t count) {
  if (offset > bytes.size() || count > bytes.size() - offset)
    throw std::runtime_error("invalid AIE_PARTITION bounds");
  return bytes.subspan(offset, count);
}

template <typename T>
T Read(Bytes bytes, std::size_t offset) {
  T value;
  std::memcpy(&value, Slice(bytes, offset, sizeof(value)).data(), sizeof(value));
  return value;
}

struct Partition {
  unsigned columns;
  std::vector<Bytes> images;
};

Partition Describe(std::string_view label, const xrt::xclbin& design) {
  const auto* top = design.get_axlf();
  const auto* section = xclbin::get_axlf_section(top, AIE_PARTITION);
  if (!section) throw std::runtime_error("xclbin has no AIE_PARTITION");
  const auto bytes = Slice(Bytes(reinterpret_cast<const std::byte*>(top), top->m_header.m_length),
                           section->m_sectionOffset, section->m_sectionSize);
  const auto part = Read<aie_partition>(bytes, 0);
  Partition result{part.info.column_width, {}};
  const auto pdis = Slice(bytes, part.aie_pdi.offset, std::size_t{part.aie_pdi.size} * sizeof(aie_pdi));
  for (std::size_t offset = 0; offset < pdis.size(); offset += sizeof(aie_pdi)) {
    const auto pdi = Read<aie_pdi>(pdis, offset);
    result.images.push_back(Slice(bytes, pdi.pdi_image.offset, pdi.pdi_image.size));
  }
  if (result.images.empty()) throw std::runtime_error("xclbin has no PDI images");
  std::cout << label << " uuid=" << design.get_uuid().to_string()
            << " columns=" << result.columns << " pdi_count=" << result.images.size();
  for (const auto& image : result.images) std::cout << " pdi_bytes=" << image.size();
  std::cout << '\n';
  for (const auto& kernel : design.get_kernels()) {
    std::cout << label << " kernel=" << kernel.get_name() << " args=" << kernel.get_args().size() << '\n';
  }
  return result;
}

void CheckAddConfig(std::string_view label, xrt::hw_context& context, const xrt::elf& elf) {
  try {
    context.add_config(elf);
    std::cout << label << " add_attention_config=accepted (no dispatch)\n";
  } catch (const std::exception& e) {
    std::cout << label << " add_attention_config=rejected: " << e.what() << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3) throw std::runtime_error("usage: context_probe ATTENTION_XCLBIN GEMM_XCLBIN...");
    const whisper_bench::FusedAttentionPlan attention(argv[1]);
    const auto attn_partition = Describe("attention", attention.xclbin);
    std::cout << std::boolalpha << "attention_control_elf_full=" << attention.elf.is_full_elf() << '\n';
    xrt::device device(0);
    for (int i = 2; i < argc; ++i) {
      const xrt::xclbin gemm{std::string(argv[i])};
      const auto partition = Describe(argv[i], gemm);
      const bool same_pdi = std::ranges::equal(partition.images, attn_partition.images,
          [](Bytes left, Bytes right) { return std::ranges::equal(left, right); });
      device.register_xclbin(gemm);
      xrt::hw_context context(device, gemm.get_uuid());
      // Registration is device-wide. It should not replace an existing context's design.
      device.register_xclbin(attention.xclbin);
      if (context.get_xclbin_uuid() != gemm.get_uuid())
        throw std::runtime_error("GEMM context no longer matches its original xclbin");
      std::cout << argv[i] << " pdi_matches_attention=" << same_pdi
                << " context_uuid_after_registration=" << context.get_xclbin_uuid().to_string() << '\n';
      CheckAddConfig(argv[i], context, attention.elf);
    }

    // Positive control: the same instruction ELF binds to its own design via xrt::module.
    xrt::hw_context own_context(device, attention.xclbin.get_uuid());
    const xrt::module module(attention.elf);
    const xrt::ext::kernel kernel(own_context, module, attention.name);
    std::cout << "attention_native_context_kernel_open=ok\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "context_probe: " << e.what() << '\n';
    return 1;
  }
}
