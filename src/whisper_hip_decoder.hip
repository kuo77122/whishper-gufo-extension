#include "whisper_hip_decoder.hpp"

#include "hip_decode_core.hpp"
#include "whisper_weights.hpp"

#include <algorithm>
#include <array>
#include <string_view>

namespace whisper_turbo {
namespace {
using namespace hip_decode;
constexpr auto kEmbedding = "model.decoder.embed_tokens.weight";
constexpr int kCrossWidth = 2 * W;

std::vector<float> Join(Weights& weights, const std::string& prefix, std::string_view names) {
  std::vector<float> result;
  result.reserve(names.size() * W * W);
  for (const char name : names) {
    const auto part = weights.Read(prefix + name + "_proj.weight", {W, W});
    result.insert(result.end(), part.begin(), part.end());
  }
  return result;
}

struct WeightsSource {
  Weights& weights;
  std::string prefix;
  std::vector<float> operator()(std::string_view key, int rows, int cols) const {
    if (key == "token_w") return weights.Read(kEmbedding, {VOCAB, W});
    if (key == "self_qkv_w") return Join(weights, prefix + "self_attn.", "qkv");
    if (key == "self_qkv_b") {
      std::vector<float> bias(3 * W);
      auto q = weights.Read(prefix + "self_attn.q_proj.bias", {W});
      auto v = weights.Read(prefix + "self_attn.v_proj.bias", {W});
      std::ranges::copy(q, bias.begin());
      std::ranges::copy(v, bias.begin() + 2 * W);
      return bias;
    }
    constexpr std::pair<std::string_view, std::string_view> fields[] = {
        {"final_norm", "layer_norm"}, {"self_norm", "self_attn_layer_norm"},
        {"cross_norm", "encoder_attn_layer_norm"}, {"ffn_norm", "final_layer_norm"},
        {"self_out", "self_attn.out_proj"}, {"cross_q", "encoder_attn.q_proj"},
        {"cross_out", "encoder_attn.out_proj"}, {"up", "fc1"}, {"down", "fc2"}};
    const auto field = std::ranges::find(fields, key.substr(0, key.size() - 2), &std::pair<std::string_view, std::string_view>::first);
    if (field == std::end(fields)) throw std::logic_error("unknown HIP decoder tensor");
    auto name = prefix + std::string(field->second) + (key.ends_with("_w") ? ".weight" : ".bias");
    if (cols) return weights.Read(name, {std::uint64_t(rows), std::uint64_t(cols)});
    return weights.Read(name, {std::uint64_t(rows)});
  }
};
}  // namespace

struct HipDecoder::Impl {
  Impl(gufo::npu::Device& npu, Weights& model)
      : weights(model), gpu(WeightsSource{weights, "model.decoder."}),
        prefill(gufo::npu::BfpGemm::Open(npu, gufo::npu::FindDesign("bfpgemm"), std::size_t{32} << 20)),
        positions(weights.Read("model.decoder.embed_positions.weight", {MAX_POS, W})),
        cross(std::make_unique_for_overwrite<float[]>(CROSS * kCrossWidth)), logits(VOCAB) {
    hipDeviceProp_t props{};
    int ordinal;
    check(hipGetDevice(&ordinal));
    check(hipGetDeviceProperties(&props, ordinal));
    device = props.name;
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
      const auto prefix = "model.decoder.layers." + std::to_string(i) + ".";
      gpu.LoadLayer(i, WeightsSource{weights, prefix});
      ids[i] = prefill.Upload(kCrossWidth, W, Join(weights, prefix + "encoder_attn.", "kv"));
      value_bias[i] = weights.Read(prefix + "encoder_attn.v_proj.bias", {W});
    }
  }

  Weights& weights;
  ResidentDecoder gpu;
  gufo::npu::BfpGemm prefill;
  std::vector<float> positions;
  std::unique_ptr<float[]> cross;
  std::vector<float> logits;
  std::array<int, 4> ids;
  std::array<std::vector<float>, 4> value_bias;
  std::array<float, W> input;
  std::string device;
  int position = MAX_POS;
};

HipDecoder::HipDecoder(gufo::npu::Device& device, Weights& weights)
    : impl_(std::make_unique<Impl>(device, weights)) {}
HipDecoder::~HipDecoder() = default;

void HipDecoder::Prepare(std::span<const float> encoder) {
  auto& d = *impl_;
  d.position = MAX_POS;
  if (encoder.size() != CROSS * W)
    throw std::invalid_argument("Whisper decoder requires normalized [1500,1280] encoder output");
  for (int layer = 0; layer < static_cast<int>(d.ids.size()); ++layer) {
    d.prefill.Run(d.ids[layer], encoder.data(), CROSS, d.cross.get());
    gufo::npu::host::ParallelFor(CROSS, 32, [&](std::size_t first, std::size_t last) {
      for (auto row = first; row < last; ++row) {
        auto* value = d.cross.get() + row * kCrossWidth + W;
        for (int i = 0; i < W; ++i) value[i] += d.value_bias[layer][i];
      }
    });
    d.gpu.SetCross(layer, {d.cross.get(), CROSS * kCrossWidth});
  }
  d.position = 0;
}

std::span<const float> HipDecoder::Step(std::uint32_t token) {
  auto& d = *impl_;
  if (d.position >= MAX_POS)
    throw std::runtime_error("Whisper decoder requires a prepared window and a free token position");
  d.weights.ReadRow(kEmbedding, VOCAB, token, d.input);
  const auto* pos = d.positions.data() + d.position * W;
  for (int i = 0; i < W; ++i) d.input[i] += pos[i];
  try {
    d.gpu.Step(d.input.data(), hipMemcpyHostToDevice, d.position, d.logits.data());
  } catch (...) {
    d.position = MAX_POS;
    throw;
  }
  ++d.position;
  return d.logits;
}

const std::string& HipDecoder::DeviceName() const { return impl_->device; }
}  // namespace whisper_turbo
