#include "whisper_weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace whisper_turbo {
namespace {
using gufo::safetensors::Dtype;

std::size_t ElementBytes(Dtype dtype) {
  return dtype == Dtype::kF32 ? sizeof(float) : sizeof(std::uint16_t);
}

float FromHalf(std::uint16_t bits) noexcept {
  const auto wide = static_cast<std::uint32_t>(bits);
  const auto sign = (wide & 0x8000u) << 16;
  const auto signless = wide & 0x7fffu;
  if (signless < 0x400u) {
    const float value = std::ldexp(static_cast<float>(signless), -24);
    return std::bit_cast<float>(std::bit_cast<std::uint32_t>(value) | sign);
  }
  if (signless >= 0x7c00u)
    return std::bit_cast<float>(sign | 0x7f800000u | ((signless & 0x3ffu) << 13));
  return std::bit_cast<float>(sign | ((signless << 13) + 0x38000000u));
}
}  // namespace

Weights::Weights(const std::filesystem::path& path)
    : file_(path, std::ios::binary | std::ios::ate) {
  static_assert(std::endian::native == std::endian::little);
  const auto size = file_.tellg();
  if (!file_ || size < 0) throw std::runtime_error("cannot read checkpoint " + path.string());
  std::array<std::byte, gufo::safetensors::kLengthBytes> prefix;
  file_.seekg(0);
  if (!file_.read(reinterpret_cast<char*>(prefix.data()), prefix.size()))
    throw std::runtime_error("truncated checkpoint " + path.string());
  const auto length = gufo::safetensors::HeaderLength(prefix, size);
  std::vector<std::byte> header(length);
  if (!file_.read(reinterpret_cast<char*>(header.data()), header.size()))
    throw std::runtime_error("truncated checkpoint header " + path.string());
  header_ = gufo::safetensors::ParseHeader(header, size);
}

const gufo::safetensors::Tensor& Weights::Find(
    std::string_view name, std::initializer_list<std::uint64_t> shape) const {
  const auto tensor = std::ranges::find(header_.tensors, name, &gufo::safetensors::Tensor::name);
  if (tensor == header_.tensors.end() || (tensor->dtype != Dtype::kF16 && tensor->dtype != Dtype::kF32) ||
      !std::ranges::equal(tensor->shape, shape))
    throw std::runtime_error("missing FP16/FP32 tensor or incompatible Whisper shape: " + std::string(name));
  return *tensor;
}

std::vector<float> Weights::Read(std::string_view name,
                                 std::initializer_list<std::uint64_t> shape) {
  const auto& tensor = Find(name, shape);
  std::vector<float> values((tensor.end - tensor.begin) / ElementBytes(tensor.dtype));
  ReadAt(tensor.dtype, tensor.begin, values);
  return values;
}

void Weights::ReadRow(std::string_view name, std::uint64_t rows, std::uint64_t index,
                      std::span<float> out) {
  const auto& tensor = Find(name, {rows, out.size()});
  if (index >= rows) throw std::out_of_range("Whisper embedding index outside checkpoint");
  ReadAt(tensor.dtype, tensor.begin + index * out.size() * ElementBytes(tensor.dtype), out);
}

void Weights::ReadAt(Dtype dtype, std::uint64_t offset, std::span<float> values) {
  auto bytes = std::as_writable_bytes(values);
  file_.seekg(static_cast<std::streamoff>(header_.payload_offset + offset));
  if (!file_.read(reinterpret_cast<char*>(bytes.data()), values.size() * ElementBytes(dtype)))
    throw std::runtime_error("truncated Whisper tensor payload");
  if (dtype == Dtype::kF32) return;
  // Expand in place from the end: the FP32 write cannot touch an unread half.
  for (std::size_t i = values.size(); i-- > 0;) {
    std::uint16_t bits;
    std::memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
    values[i] = FromHalf(bits);
  }
}
}  // namespace whisper_turbo
