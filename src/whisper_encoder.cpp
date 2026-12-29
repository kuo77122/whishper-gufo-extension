#include "whisper_encoder.hpp"

#include "whisper_weights.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace whisper_turbo {
namespace {
namespace host = gufo::npu::host;
using Gemm = gufo::npu::BfpGemm;
constexpr int kWidth = Encoder::kWidth, kFrames = Encoder::kFrames;
constexpr int kRows = Encoder::kRows, kMel = Encoder::kMelBins;
constexpr int kHidden = 5120, kLayers = 32;
constexpr std::size_t kElements = std::size_t(kRows) * kWidth;

struct Norm {
  Norm(Weights& w, const std::string& name)
      : scale(w.Read(name + ".weight", {kWidth})), bias(w.Read(name + ".bias", {kWidth})) {}
  void Run(const float* input, float* output, int rows) const {
    host::LayerNormRows(input, output, rows, kWidth, scale.data(), bias.data(), 1e-5f);
  }
  std::vector<float> scale, bias;
};

int Matrix(Gemm& gemm, Weights& w, const std::string& name, int outputs, int inputs) {
  return gemm.Upload(outputs, inputs,
                     w.Read(name + ".weight", {static_cast<unsigned>(outputs), static_cast<unsigned>(inputs)}));
}

struct Conv {
  Conv(Gemm& gemm, Weights& w, const std::string& name, unsigned channels)
      : id(Upload(gemm, w, name, channels)), bias(w.Read(name + ".bias", {kWidth})) {}

  static int Upload(Gemm& gemm, Weights& w, const std::string& name, unsigned channels) {
    auto weights = w.Read(name + ".weight", {kWidth, channels, 3});
    // Checkpoint uses [outputs, channels, tap]; im2col holds three adjacent
    // channel vectors, so transpose just the fixed 3×channels weight rows.
    std::vector<float> row(channels * 3);
    for (int o = 0; o < kWidth; ++o) {
      auto* first = weights.data() + o * row.size();
      for (unsigned c = 0; c < channels; ++c)
        for (unsigned tap = 0; tap < 3; ++tap) row[tap * channels + c] = first[c * 3 + tap];
      std::copy(row.begin(), row.end(), first);
    }
    return gemm.Upload(kWidth, 3 * channels, weights);
  }

  void Run(Gemm& gemm, const float* input, int input_rows, int channels, int stride,
           float* columns, float* output) const {
    const int rows = (input_rows + stride - 1) / stride;
    host::ParallelFor(rows, 32, [&](std::size_t first, std::size_t last) {
      for (auto r = first; r < last; ++r) {
        auto* col = columns + r * 3 * channels;
        const int center = static_cast<int>(r) * stride;
        for (int tap = 0; tap < 3; ++tap) {
          const int source = center + tap - 1;
          if (source < 0 || source >= input_rows)
            std::fill_n(col + tap * channels, channels, 0.0f);
          else
            std::copy_n(input + source * channels, channels, col + tap * channels);
        }
      }
    });
    gemm.Run(id, columns, rows, output);
    host::ActivateRows(output, rows, kWidth, bias.data(), host::Activation::kGeluErf);
  }

  int id;
  std::vector<float> bias;
};

struct Layer {
  Layer(Gemm& gemm, Weights& w, const std::string& prefix)
      : norm1(w, prefix + "self_attn_layer_norm"), norm2(w, prefix + "final_layer_norm"),
        out(Matrix(gemm, w, prefix + "self_attn.out_proj", kWidth, kWidth)),
        up(Matrix(gemm, w, prefix + "fc1", kHidden, kWidth)),
        down(Matrix(gemm, w, prefix + "fc2", kWidth, kHidden)),
        qkv_bias(3 * kWidth), out_bias(w.Read(prefix + "self_attn.out_proj.bias", {kWidth})),
        up_bias(w.Read(prefix + "fc1.bias", {kHidden})), down_bias(w.Read(prefix + "fc2.bias", {kWidth})) {
    auto q_bias = w.Read(prefix + "self_attn.q_proj.bias", {kWidth});
    auto v_bias = w.Read(prefix + "self_attn.v_proj.bias", {kWidth});
    std::copy(q_bias.begin(), q_bias.end(), qkv_bias.begin());
    std::copy(v_bias.begin(), v_bias.end(), qkv_bias.begin() + 2 * kWidth);
    std::vector<float> weights;
    weights.reserve(3 * kWidth * kWidth);
    for (char name : {'q', 'k', 'v'}) {
      auto piece = w.Read(prefix + "self_attn." + name + "_proj.weight", {kWidth, kWidth});
      weights.insert(weights.end(), piece.begin(), piece.end());
    }
    qkv = gemm.Upload(3 * kWidth, kWidth, weights);
  }

  Norm norm1, norm2;
  int qkv, out, up, down;
  std::vector<float> qkv_bias, out_bias, up_bias, down_bias;
};

void AddRows(float* output, const float* residual, std::span<const float> bias, int rows) {
  const auto width = bias.size();
  host::ParallelFor(rows, 32, [&](std::size_t first, std::size_t last) {
    for (auto r = first; r < last; ++r) {
      auto* row = output + r * width;
      const auto* skip = residual ? residual + r * width : nullptr;
      for (std::size_t i = 0; i < width; ++i)
        row[i] += bias[i] + (skip ? skip[i] : 0.0f);
    }
  });
}
}  // namespace

struct Encoder::Impl {
  Impl(gufo::npu::Device& device, Weights& w, Attention attention)
      : attend(std::move(attention)),
        gemm(Gemm::Open(device, gufo::npu::FindDesign("bfpgemm"))),
        conv1(gemm, w, "model.encoder.conv1", kMel), conv2(gemm, w, "model.encoder.conv2", kWidth),
        final_norm(w, "model.encoder.layer_norm"),
        positions(w.Read("model.encoder.embed_positions.weight", {kRows, kWidth})) {
    layers.reserve(kLayers);
    for (int layer = 0; layer < kLayers; ++layer)
      layers.emplace_back(gemm, w, "model.encoder.layers." + std::to_string(layer) + ".");
  }

  Attention attend;
  Gemm gemm;
  Conv conv1, conv2;
  Norm final_norm;
  std::vector<float> positions;
  std::vector<Layer> layers;
  // Conv2 columns are larger than conv1's; the storage is also reused for QKV.
  std::vector<float> columns = std::vector<float>(3 * kElements);
  std::vector<float> conv = std::vector<float>(kFrames * kWidth);
  std::vector<float> x = std::vector<float>(kElements);
  std::vector<float> norm = std::vector<float>(kElements);
  std::vector<float> state = std::vector<float>(kElements);
  std::vector<float> hidden = std::vector<float>(std::size_t(kRows) * kHidden);
};

Encoder::Encoder(gufo::npu::Device& device, Weights& weights, Attention attention) {
  if (!attention) throw std::invalid_argument("Whisper encoder requires an NPU attention design");
  impl_ = std::make_unique<Impl>(device, weights, std::move(attention));
}
Encoder::~Encoder() = default;

std::span<const float> Encoder::Encode(std::span<const float> window) {
  if (window.size() != std::size_t(kFrames) * kMel && window.size() != std::size_t(kShortFrames) * kMel)
    throw std::invalid_argument("Whisper encoder needs a 3000- or 1500-frame log-mel window");
  const int frames = static_cast<int>(window.size() / kMel);
  const int rows = frames / 2;
  auto& e = *impl_;
  e.conv1.Run(e.gemm, window.data(), frames, kMel, 1, e.columns.data(), e.conv.data());
  e.conv2.Run(e.gemm, e.conv.data(), frames, kWidth, 2, e.columns.data(), e.x.data());
  host::ParallelFor(rows, 32, [&](std::size_t first, std::size_t last) {
    for (auto i = first * kWidth; i < last * kWidth; ++i) e.x[i] += e.positions[i];
  });
  for (const auto& layer : e.layers) {
    layer.norm1.Run(e.x.data(), e.norm.data(), rows);
    e.gemm.Run(layer.qkv, e.norm.data(), rows, e.columns.data());
    AddRows(e.columns.data(), nullptr, layer.qkv_bias, rows);
    e.attend(e.columns.data(), e.norm.data(), rows);
    e.gemm.Run(layer.out, e.norm.data(), rows, e.state.data());
    AddRows(e.state.data(), e.x.data(), layer.out_bias, rows);
    layer.norm2.Run(e.state.data(), e.norm.data(), rows);
    e.gemm.Run(layer.up, e.norm.data(), rows, e.hidden.data());
    host::ActivateRows(e.hidden.data(), rows, kHidden, layer.up_bias.data(), host::Activation::kGeluErf);
    e.gemm.Run(layer.down, e.hidden.data(), rows, e.x.data());
    AddRows(e.x.data(), e.state.data(), layer.down_bias, rows);
  }
  e.final_norm.Run(e.x.data(), e.norm.data(), rows);
  return {e.norm.data(), std::size_t(rows) * kWidth};
}
}  // namespace whisper_turbo
