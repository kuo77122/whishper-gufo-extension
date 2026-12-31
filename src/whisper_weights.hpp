#pragma once

#include <gufo/ext/safetensors.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <span>
#include <string_view>
#include <vector>

namespace whisper_turbo {

// Read only the tensor or embedding row the model needs, with dimensions
// and offsets checked by Gufo's safetensors reader. Not thread-safe.
class Weights {
 public:
  explicit Weights(const std::filesystem::path& path);

  std::vector<float> Read(std::string_view name, std::initializer_list<std::uint64_t> shape);
  void ReadRow(std::string_view name, std::uint64_t rows, std::uint64_t index,
               std::span<float> out);

 private:
  struct Shard {
    std::ifstream file;
    std::uint64_t payload_offset;
  };

  struct TensorLocation {
    std::size_t shard;
    gufo::safetensors::Tensor tensor;

    std::string_view Name() const { return tensor.name; }
  };

  std::vector<gufo::safetensors::Tensor> OpenShard(const std::filesystem::path& path);
  const TensorLocation& Find(std::string_view name,
                             std::initializer_list<std::uint64_t> shape) const;
  void ReadAt(const TensorLocation& location, std::uint64_t offset, std::span<float> values);

  std::vector<Shard> shards_;
  std::vector<TensorLocation> tensors_;
};
}  // namespace whisper_turbo
