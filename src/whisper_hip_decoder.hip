#include "whisper_hip_decoder.hpp"

#include "hip_encoder_core.hpp"
#include "whisper_weights.hpp"

#include <algorithm>
#include <array>
#include <optional>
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
    if (key == "token_w") return weights.Read(kEmbedding, {std::uint64_t(rows), W});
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

struct GpuPrefill {
  explicit GpuPrefill(Weights& w, int mel_bins, int layer_count)
      : encoder(w, mel_bins), weights(layer_count), bias(layer_count) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
      const auto prefix = "model.decoder.layers." + std::to_string(i) + ".encoder_attn.";
      weights[i] = std::make_unique<Device<std::uint16_t>>(kCrossWidth * W);
      upload(*weights[i], Join(w, prefix, "kv"));
      bias[i] = std::make_unique<Device<float>>(W);
      bias[i]->load(w.Read(prefix + "v_proj.bias", {W}).data(), W);
    }
  }
  void Encode(std::span<const float> window, hipStream_t stream) {
    encoder.Encode(window, gemm, stream);
    check(hipStreamSynchronize(stream));
  }
  void Prepare(ResidentDecoder& decoder) {
    const auto stream = decoder.queue.stream;
    as_bf16<<<grid(R*W),256,0,stream>>>(encoder.Output(), input.ptr, R*W);
    for (std::size_t i = 0; i < weights.size(); ++i) {
      gemm.Run(weights[i]->ptr, input.ptr, cross.ptr, R, kCrossWidth, W, stream);
      pack_cross<<<grid(R*W),256,0,stream>>>(cross.ptr, bias[i]->ptr, decoder.layers[i]->cross.ptr);
    }
    check(hipGetLastError());
    check(hipStreamSynchronize(stream));
  }

  ResidentEncoder encoder;
  Bf16Gemm gemm;
  std::vector<std::unique_ptr<Device<std::uint16_t>>> weights;
  std::vector<std::unique_ptr<Device<float>>> bias;
  Device<std::uint16_t> input{R*W};
  Device<float> cross{R*kCrossWidth};
};

struct HipDecoder::Impl {
  Impl(gufo::npu::Device* npu, Weights& model, int mel_bins, int decoder_layers, int vocab_size)
      : weights(model), gpu(WeightsSource{weights, "model.decoder."}, decoder_layers, vocab_size),
        positions(weights.Read("model.decoder.embed_positions.weight", {MAX_POS, W})), logits(vocab_size),
        ids(decoder_layers), value_bias(decoder_layers) {
    if (npu) {
      prefill.emplace(gufo::npu::BfpGemm::Open(*npu, gufo::npu::FindDesign("bfpgemm"), std::size_t{32} << 20));
      cross = std::make_unique_for_overwrite<float[]>(CROSS * kCrossWidth);
    } else {
      resident = std::make_unique<GpuPrefill>(weights, mel_bins, decoder_layers);
    }
    hipDeviceProp_t props{};
    int ordinal;
    check(hipGetDevice(&ordinal));
    check(hipGetDeviceProperties(&props, ordinal));
    device = props.name;
    for (int i = 0; i < static_cast<int>(ids.size()); ++i) {
      const auto prefix = "model.decoder.layers." + std::to_string(i) + ".";
      gpu.LoadLayer(i, WeightsSource{weights, prefix});
      if (prefill) {
        ids[i] = prefill->Upload(kCrossWidth, W, Join(weights, prefix + "encoder_attn.", "kv"));
        value_bias[i] = weights.Read(prefix + "encoder_attn.v_proj.bias", {W});
      }
    }
    if (resident) gpu.CaptureGraph();
  }

  Weights& weights;
  ResidentDecoder gpu;
  std::optional<gufo::npu::BfpGemm> prefill;
  std::unique_ptr<GpuPrefill> resident;
  std::vector<float> positions;
  std::unique_ptr<float[]> cross;
  std::vector<float> logits;
  std::vector<int> ids;
  std::vector<std::vector<float>> value_bias;
  TokenInput input;
  std::string device;
  int position = MAX_POS;
};

HipDecoder::HipDecoder(gufo::npu::Device& device, Weights& weights)
    : impl_(std::make_unique<Impl>(&device, weights, 128, 4, VOCAB)) {}
HipDecoder::HipDecoder(Weights& weights, int mel_bins, int decoder_layers, int vocab_size)
    : impl_(std::make_unique<Impl>(nullptr, weights, mel_bins, decoder_layers, vocab_size)) {}
HipDecoder::~HipDecoder() = default;

void HipDecoder::Prepare(std::span<const float> encoder) {
  auto& d = *impl_;
  d.position = MAX_POS;
  if (!d.prefill) throw std::logic_error("Whisper HIP encoder output is GPU-resident");
  if (encoder.size() != CROSS * W)
    throw std::invalid_argument("Whisper decoder requires normalized [1500,1280] encoder output");
  for (int layer = 0; layer < static_cast<int>(d.ids.size()); ++layer) {
    d.prefill->Run(d.ids[layer], encoder.data(), CROSS, d.cross.get());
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

void HipDecoder::Encode(std::span<const float> window) {
  auto& d = *impl_;
  d.position = MAX_POS;
  if (!d.resident) throw std::logic_error("Whisper HIP encoder was not selected");
  d.resident->Encode(window, d.gpu.queue.stream);
}

void HipDecoder::PrepareResident() {
  auto& d = *impl_;
  if (!d.resident) throw std::logic_error("Whisper HIP encoder was not selected");
  d.resident->Prepare(d.gpu);
  d.position = 0;
}

std::span<const float> HipDecoder::Step(std::uint32_t token) {
  auto& d = *impl_;
  if (d.position >= MAX_POS)
    throw std::runtime_error("Whisper decoder requires a prepared window and a free token position");
  d.weights.ReadRow(kEmbedding, d.logits.size(), token, d.input.hidden);
  const auto* pos = d.positions.data() + d.position * W;
  for (int i = 0; i < W; ++i) d.input.hidden[i] += pos[i];
  d.input.position = d.position;
  try {
    d.gpu.Step(d.input, d.logits.data());
  } catch (...) {
    d.position = MAX_POS;
    throw;
  }
  ++d.position;
  return d.logits;
}

const std::string& HipDecoder::DeviceName() const { return impl_->device; }
}  // namespace whisper_turbo
