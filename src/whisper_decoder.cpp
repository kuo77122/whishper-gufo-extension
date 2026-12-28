#include "whisper_decoder.hpp"

#include "decoder_attention.hpp"
#include "q8_weights.hpp"
#include "whisper_encoder.hpp"
#include "whisper_weights.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace whisper_turbo {
namespace {
namespace host = gufo::npu::host;
using Bfp = gufo::npu::BfpGemm;
using Q8 = gufo::npu::Q8Gemm;
constexpr int kWidth = Encoder::kWidth, kRows = Encoder::kRows;
constexpr int kHidden = 5120, kLayers = 4;
constexpr auto kEmbedding = "model.decoder.embed_tokens.weight";
constexpr auto kSharedDesign = "decoder_shared.xclbin";
constexpr auto kSharedDispatch = "decoder_shared_dispatch.so";
constexpr std::size_t kDecoderArena = std::size_t(208) << 20;

template<class Gemm>
Gemm OpenProjection(gufo::npu::Device& device, const std::filesystem::path& design, bool shared) {
  if (!shared) return Gemm::Open(device, gufo::npu::FindDesign("q8gemm"), kDecoderArena);
  if constexpr (requires { Gemm::OpenDesign(device, design / kSharedDesign, design / kSharedDispatch, 4, kDecoderArena); }) {
    return Gemm::OpenDesign(device, design / kSharedDesign, design / kSharedDispatch, 4, kDecoderArena);
  } else {
    throw std::runtime_error("shared Whisper decoder requires Gufo's Q8Gemm OpenDesign interface");
  }
}

template<class Gemm>
gufo::npu::Program* BorrowProgram(Gemm& gemm, bool shared) {
  if (!shared) return nullptr;
  if constexpr (requires { gemm.program(); }) {
    return &gemm.program();
  } else {
    throw std::runtime_error("shared Whisper decoder requires Gufo's Q8Gemm Program interface");
  }
}

struct Norm {
  Norm(Weights& source, const std::string& name)
      : scale(source.Read(name + ".weight", {kWidth})), bias(source.Read(name + ".bias", {kWidth})) {}
  void Run(const float* in, float* out) const {
    host::LayerNormRows(in, out, 1, kWidth, scale.data(), bias.data(), 1e-5f);
  }
  std::vector<float> scale, bias;
};

struct Matrix {
  Matrix(Q8& gemm, Weights& w, const std::string& name, unsigned outputs, unsigned inputs)
      : bias(w.Read(name + ".bias", {outputs})),
        id(whisper_bench::UploadQ8(gemm, outputs, inputs, w.Read(name + ".weight", {outputs, inputs}))) {}
  void Run(Q8& gemm, const float* input, float* output) const {
    gemm.Run(id, input, 1, output);
    for (std::size_t i = 0; i < bias.size(); ++i) output[i] += bias[i];
  }
  void AddResidual(Q8& gemm, const float* input, float* temp, float* output) const {
    Run(gemm, input, temp);
    for (int i = 0; i < kWidth; ++i) output[i] += temp[i];
  }
  std::vector<float> bias;
  int id;
};

std::vector<float> MergeProjections(Weights& w, const std::string& prefix, std::string_view names) {
  std::vector<float> weights;
  weights.reserve(names.size() * kWidth * kWidth);
  for (char name : names) {
    const auto part = w.Read(prefix + name + "_proj.weight", {kWidth, kWidth});
    weights.insert(weights.end(), part.begin(), part.end());
  }
  return weights;
}

struct Layer {
  Layer(Q8& gemm, Bfp& prefill, Weights& w, const std::string& prefix)
      : self_norm(w, prefix + "self_attn_layer_norm"),
        cross_norm(w, prefix + "encoder_attn_layer_norm"), ffn_norm(w, prefix + "final_layer_norm"),
        self_out(gemm, w, prefix + "self_attn.out_proj", kWidth, kWidth),
        cross_q(gemm, w, prefix + "encoder_attn.q_proj", kWidth, kWidth),
        cross_out(gemm, w, prefix + "encoder_attn.out_proj", kWidth, kWidth),
        up(gemm, w, prefix + "fc1", kHidden, kWidth), down(gemm, w, prefix + "fc2", kWidth, kHidden),
        self_q_bias(w.Read(prefix + "self_attn.q_proj.bias", {kWidth})),
        self_v_bias(w.Read(prefix + "self_attn.v_proj.bias", {kWidth})),
        cross_v_bias(w.Read(prefix + "encoder_attn.v_proj.bias", {kWidth})),
        self_qkv(whisper_bench::UploadQ8(gemm, 3 * kWidth, kWidth,
                                       MergeProjections(w, prefix + "self_attn.", "qkv"))),
        cross_kv(prefill.Upload(2 * kWidth, kWidth, MergeProjections(w, prefix + "encoder_attn.", "kv"))) {}
  Norm self_norm, cross_norm, ffn_norm;
  Matrix self_out, cross_q, cross_out, up, down;
  std::vector<float> self_q_bias, self_v_bias, cross_v_bias;
  int self_qkv, cross_kv;
};
}  // namespace

struct Decoder::Impl {
  Impl(gufo::npu::Device& device, Weights& weights, const std::filesystem::path& design)
      : checkpoint(weights), shared(std::filesystem::is_regular_file(design / kSharedDesign)),
        q8(OpenProjection<Q8>(device, design, shared)),
        bfp(Bfp::Open(device, gufo::npu::FindDesign("bfpgemm"), std::size_t(32) << 20)),
        attention(device, design, kPositions, BorrowProgram(q8, shared)), norm(weights, "model.decoder.layer_norm"),
        positions(weights.Read("model.decoder.embed_positions.weight", {kPositions, kWidth})),
        token_id(whisper_bench::UploadQ8(q8, kVocab, kWidth, weights.Read(kEmbedding, {kVocab, kWidth}))) {
    layers.reserve(kLayers);
    for (int index = 0; index < kLayers; ++index) {
      layers.emplace_back(q8, bfp, checkpoint, "model.decoder.layers." + std::to_string(index) + ".");
      attention.AddSelfCache();
    }
  }

  Weights& checkpoint;
  bool shared;
  Q8 q8;
  Bfp bfp;
  whisper_bench::DecoderAttention attention;
  Norm norm;
  std::vector<float> positions;
  int token_id;
  std::vector<Layer> layers;
  std::vector<float> cross = std::vector<float>(std::size_t(kRows) * 2 * kWidth);
  std::vector<float> logits = std::vector<float>(kVocab);
  std::array<float, kWidth> x, n, value, temp;
  std::array<float, 3 * kWidth> qkv;
  std::array<float, kHidden> hidden;
  int position = kPositions;  // Prepare must complete before the first token.
};

Decoder::Decoder(gufo::npu::Device& device, Weights& weights,
                 const std::filesystem::path& design)
    : impl_(std::make_unique<Impl>(device, weights, design)) {}
Decoder::~Decoder() = default;
bool Decoder::UsesSharedContext() const { return impl_->shared; }

void Decoder::Prepare(std::span<const float> encoder) {
  if (encoder.size() != std::size_t(kRows) * kWidth)
    throw std::invalid_argument("Whisper decoder requires normalized [1500,1280] encoder output");
  auto& d = *impl_;
  d.position = kPositions;
  for (int index = 0; index < kLayers; ++index) {
    const auto& layer = d.layers[index];
    const auto* bias = layer.cross_v_bias.data();
    d.bfp.Run(layer.cross_kv, encoder.data(), kRows, d.cross.data());
    host::ParallelFor(kRows, 32, [&](std::size_t first, std::size_t last) {
      for (auto row = first; row < last; ++row) {
        auto* v = d.cross.data() + row * 2 * kWidth + kWidth;
        for (int i = 0; i < kWidth; ++i) v[i] += bias[i];
      }
    });
    d.attention.SetCrossCache(index, d.cross);
  }
  d.position = 0;
}

std::span<const float> Decoder::Step(std::uint32_t token) {
  auto& d = *impl_;
  if (d.position >= kPositions)
    throw std::runtime_error("Whisper decoder requires a prepared window and a free token position");
  d.checkpoint.ReadRow(kEmbedding, kVocab, token, d.x);
  const auto* pos = d.positions.data() + d.position * kWidth;
  for (int i = 0; i < kWidth; ++i) d.x[i] += pos[i];
  for (int index = 0; index < kLayers; ++index) {
    const auto& l = d.layers[index];
    l.self_norm.Run(d.x.data(), d.n.data());
    d.q8.Run(l.self_qkv, d.n.data(), 1, d.qkv.data());
    for (int i = 0; i < kWidth; ++i) {
      d.qkv[i] += l.self_q_bias[i];
      d.qkv[2 * kWidth + i] += l.self_v_bias[i];
    }
    d.attention.SelfStep(index, d.qkv.data(), d.qkv.data() + kWidth, d.position, d.value.data());
    l.self_out.AddResidual(d.q8, d.value.data(), d.temp.data(), d.x.data());
    l.cross_norm.Run(d.x.data(), d.n.data());
    l.cross_q.Run(d.q8, d.n.data(), d.temp.data());
    d.attention.Cross(index, d.temp.data(), d.value.data());
    l.cross_out.AddResidual(d.q8, d.value.data(), d.temp.data(), d.x.data());
    l.ffn_norm.Run(d.x.data(), d.n.data());
    d.q8.Run(l.up.id, d.n.data(), 1, d.hidden.data());
    host::ActivateRows(d.hidden.data(), 1, kHidden, l.up.bias.data(), host::Activation::kGeluErf);
    l.down.AddResidual(d.q8, d.hidden.data(), d.temp.data(), d.x.data());
  }
  d.norm.Run(d.x.data(), d.n.data());
  d.q8.Run(d.token_id, d.n.data(), 1, d.logits.data());
  ++d.position;
  return d.logits;
}
}  // namespace whisper_turbo
