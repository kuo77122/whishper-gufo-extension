#include "whisper_weights.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace whisper_turbo {
namespace {
namespace fs = std::filesystem;
using gufo::safetensors::Dtype;

bool IsShardName(std::string_view name) {
  constexpr std::string_view kSuffix = ".safetensors";
  return name.size() > kSuffix.size() && name.ends_with(kSuffix) &&
         name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                                "0123456789._-") == std::string_view::npos;
}

gufo::json::Value ReadIndex(const fs::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  if (size < 0) throw std::runtime_error("cannot open checkpoint index " + path.string());
  std::string content(static_cast<std::size_t>(size), '\0');
  if (!file.seekg(0) || !file.read(content.data(), size))
    throw std::runtime_error("cannot read checkpoint index " + path.string());
  return gufo::json::parse(content);
}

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

Weights::Weights(const fs::path& path) {
  static_assert(std::endian::native == std::endian::little);
  if (path.filename() != "model.safetensors.index.json") {
    auto tensors = OpenShard(path);
    tensors_.reserve(tensors.size());
    for (auto& tensor : tensors) tensors_.push_back({0, std::move(tensor)});
  } else {
    const auto index = ReadIndex(path);
    const auto* weight_map = index.find("weight_map");
    if (!weight_map || !weight_map->is_object() || weight_map->empty())
      throw std::runtime_error("checkpoint index lacks a nonempty weight_map: " + path.string());

    // The JSON parser rejects duplicate keys, including escaped spellings.
    std::unordered_map<std::string_view, std::string_view> expected;
    expected.reserve(weight_map->size());
    std::set<std::string_view> names;
    for (const auto& [tensor, shard] : weight_map->members()) {
      if (tensor.empty() || !IsShardName(shard.str()))
        throw std::runtime_error("invalid shard mapping for checkpoint tensor " + tensor);
      names.insert(shard.str());
      expected.emplace(tensor, shard.str());
    }

    const auto dir = fs::canonical(path.has_parent_path() ? path.parent_path() : fs::path("."));
    shards_.reserve(names.size());
    tensors_.reserve(expected.size());
    for (const auto name : names) {
      const auto shard_path = fs::canonical(dir / fs::path(name));
      if (shard_path.parent_path() != dir || !fs::is_regular_file(shard_path))
        throw std::runtime_error("checkpoint shard is not a regular file in the index directory: " +
                                 std::string(name));

      const auto shard = shards_.size();
      for (auto& tensor : OpenShard(shard_path)) {
        const auto entry = expected.find(tensor.name);
        if (entry == expected.end() || entry->second != name)
          throw std::runtime_error("checkpoint tensor is not mapped to its shard: " + tensor.name);
        expected.erase(entry);
        tensors_.push_back({shard, std::move(tensor)});
      }
    }
    if (!expected.empty())
      throw std::runtime_error("checkpoint shard lacks indexed tensor " +
                               std::string(expected.begin()->first));
  }
  std::ranges::sort(tensors_, {}, &TensorLocation::Name);
}

std::vector<gufo::safetensors::Tensor> Weights::OpenShard(const fs::path& path) {
  std::ifstream file;
  // Read only the header at open, and only the requested bytes during row reads.
  file.rdbuf()->pubsetbuf(nullptr, 0);
  file.open(path, std::ios::binary | std::ios::ate);
  const auto size = file.tellg();
  if (size < 0) throw std::runtime_error("cannot read checkpoint " + path.string());
  std::array<std::byte, gufo::safetensors::kLengthBytes> prefix;
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(prefix.data()), prefix.size()))
    throw std::runtime_error("truncated checkpoint " + path.string());
  const auto length = gufo::safetensors::HeaderLength(prefix, size);
  std::vector<std::byte> header(length);
  if (!file.read(reinterpret_cast<char*>(header.data()), header.size()))
    throw std::runtime_error("truncated checkpoint header " + path.string());
  auto parsed = gufo::safetensors::ParseHeader(header, size);
  shards_.push_back({std::move(file), parsed.payload_offset});
  return std::move(parsed.tensors);
}

const Weights::TensorLocation& Weights::Find(
    std::string_view name, std::initializer_list<std::uint64_t> shape) const {
  const auto location = std::ranges::lower_bound(tensors_, name, {}, &TensorLocation::Name);
  if (location == tensors_.end() || location->Name() != name ||
      (location->tensor.dtype != Dtype::kF16 && location->tensor.dtype != Dtype::kBF16 &&
       location->tensor.dtype != Dtype::kF32) ||
      !std::ranges::equal(location->tensor.shape, shape))
    throw std::runtime_error("missing FP16/BF16/FP32 tensor or incompatible Whisper shape: " +
                             std::string(name));
  return *location;
}

std::vector<float> Weights::Read(std::string_view name,
                                 std::initializer_list<std::uint64_t> shape) {
  const auto& location = Find(name, shape);
  const auto& tensor = location.tensor;
  std::vector<float> values((tensor.end - tensor.begin) / ElementBytes(tensor.dtype));
  ReadAt(location, 0, values);
  return values;
}

void Weights::ReadRow(std::string_view name, std::uint64_t rows, std::uint64_t index,
                      std::span<float> out) {
  const auto& location = Find(name, {rows, out.size()});
  if (index >= rows) throw std::out_of_range("Whisper embedding index outside checkpoint");
  ReadAt(location, index * out.size() * ElementBytes(location.tensor.dtype), out);
}

void Weights::ReadAt(const TensorLocation& location, std::uint64_t offset, std::span<float> values) {
  auto& shard = shards_[location.shard];
  const auto& tensor = location.tensor;
  auto bytes = std::as_writable_bytes(values);
  shard.file.seekg(static_cast<std::streamoff>(shard.payload_offset + tensor.begin + offset));
  if (!shard.file.read(reinterpret_cast<char*>(bytes.data()),
                       values.size() * ElementBytes(tensor.dtype)))
    throw std::runtime_error("truncated Whisper tensor payload");
  if (tensor.dtype == Dtype::kF32) return;
  // Expand in place from the end: the FP32 write cannot touch an unread half.
  for (std::size_t i = values.size(); i-- > 0;) {
    std::uint16_t bits;
    std::memcpy(&bits, bytes.data() + i * sizeof(bits), sizeof(bits));
    values[i] = tensor.dtype == Dtype::kBF16
        ? std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16)
        : FromHalf(bits);
  }
}
}  // namespace whisper_turbo
