#include "whisper_decoder.hpp"

#ifdef ENGINE_ENABLE_HIP
#include "whisper_hip_decoder.hpp"
#endif

#include "cpu_projection.hpp"
#include "decoder_attention.hpp"
#include "q8_weights.hpp"
#include "whisper_encoder.hpp"
#include "whisper_weights.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace whisper_turbo {
namespace {
namespace host = gufo::npu::host;
using Bfp = gufo::npu::BfpGemm;
using Q8 = gufo::npu::Q8Gemm;
constexpr int kWidth = Encoder::kWidth, kRows = Encoder::kRows;
constexpr int kHidden = 5120, kLayers = 4;
constexpr std::size_t kKvWidth = 2 * kWidth, kCrossElements = kRows * kKvWidth;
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

class Projection {
 public:
  Projection(gufo::npu::Device& device, const std::filesystem::path& design, bool shared, bool cpu)
      : engine_(cpu ? Engine(std::in_place_type<CpuProjection>)
                    : Engine(std::in_place_type<Q8>, OpenProjection<Q8>(device, design, shared))) {}

  int Upload(int outputs, int inputs, std::span<const std::int8_t> codes, std::span<const float> scales) {
    return std::visit([&](auto& engine) { return engine.Upload(outputs, inputs, codes, scales); }, engine_);
  }
  void Run(int id, const float* in, int rows, float* out) {
    std::visit([&](auto& engine) { engine.Run(id, in, rows, out); }, engine_);
  }
  gufo::npu::Program* SharedProgram(bool shared) {
    return shared ? BorrowProgram(std::get<Q8>(engine_), true) : nullptr;
  }
  [[nodiscard]] bool UsesCpu() const { return std::holds_alternative<CpuProjection>(engine_); }

 private:
  using Engine = std::variant<Q8, CpuProjection>;
  Engine engine_;
};

struct Norm {
  Norm(Weights& source, const std::string& name)
      : scale(source.Read(name + ".weight", {kWidth})), bias(source.Read(name + ".bias", {kWidth})) {}
  void Run(const float* in, float* out) const {
    host::LayerNormRows(in, out, 1, kWidth, scale.data(), bias.data(), 1e-5f);
  }
  std::vector<float> scale, bias;
};

struct Matrix {
  Matrix(Projection& gemm, Weights& w, const std::string& name, unsigned outputs, unsigned inputs)
      : bias(w.Read(name + ".bias", {outputs})),
        id(whisper_bench::UploadQ8(gemm, outputs, inputs, w.Read(name + ".weight", {outputs, inputs}))) {}
  void Run(Projection& gemm, const float* input, float* output) const {
    gemm.Run(id, input, 1, output);
    for (std::size_t i = 0; i < bias.size(); ++i) output[i] += bias[i];
  }
  void AddResidual(Projection& gemm, const float* input, float* temp, float* output) const {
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
  Layer(Projection& gemm, Bfp& prefill, Weights& w, const std::string& prefix)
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
  Impl(gufo::npu::Device& device, Weights& weights, const std::filesystem::path& design,
       bool cpu_attention, bool cpu_projection)
      : checkpoint(weights), shared(!cpu_attention && std::filesystem::is_regular_file(design / kSharedDesign)),
        q8(device, design, shared, cpu_projection),
        bfp(Bfp::Open(device, gufo::npu::FindDesign("bfpgemm"), std::size_t(32) << 20)),
        norm(weights, "model.decoder.layer_norm"),
        positions(weights.Read("model.decoder.embed_positions.weight", {kPositions, kWidth})),
        token_id(whisper_bench::UploadQ8(q8, kVocab, kWidth, weights.Read(kEmbedding, {kVocab, kWidth}))) {
    if (!cpu_attention) {
      attention.emplace(device, design, kPositions, q8.SharedProgram(shared));
      cross_scratch = std::make_unique_for_overwrite<float[]>(kCrossElements);
    }
    layers.reserve(kLayers);
    for (int index = 0; index < kLayers; ++index) {
      layers.emplace_back(q8, bfp, checkpoint, "model.decoder.layers." + std::to_string(index) + ".");
      if (attention) {
        attention->AddSelfCache();
      } else {
        self_host[index] = std::make_unique_for_overwrite<float[]>(kPositions * kKvWidth);
        cross_host[index] = std::make_unique_for_overwrite<float[]>(kCrossElements);
      }
    }
  }

  Weights& checkpoint;
  bool shared;
  Projection q8;
  Bfp bfp;
  std::optional<whisper_bench::DecoderAttention> attention;
  Norm norm;
  std::vector<float> positions;
  int token_id;
  std::vector<Layer> layers;
  std::unique_ptr<float[]> cross_scratch;
  std::array<std::unique_ptr<float[]>, kLayers> self_host, cross_host;
  std::vector<float> logits = std::vector<float>(kVocab);
  std::array<float, kWidth> x, n, value, temp;
  std::array<float, 3 * kWidth> qkv;
  std::array<float, kHidden> hidden;
  int position = kPositions;  // Prepare must complete before the first token.
  int cross_rows = 0;
};

Decoder::Decoder(gufo::npu::Device& device, Weights& weights,
                 const std::filesystem::path& design, bool cpu_attention, bool cpu_projection,
                 bool hip_decoder) {
  if (hip_decoder) {
#ifdef ENGINE_ENABLE_HIP
    hip_ = std::make_unique<HipDecoder>(device, weights);
    return;
#else
    throw std::invalid_argument("Whisper HIP decoding requires a HIP-enabled Gufo build");
#endif
  }
  impl_ = std::make_unique<Impl>(device, weights, design, cpu_attention || cpu_projection, cpu_projection);
}
Decoder::~Decoder() = default;
bool Decoder::UsesSharedContext() const { return impl_ && impl_->shared; }
bool Decoder::UsesCpuAttention() const { return impl_ && !impl_->attention; }
bool Decoder::UsesCpuProjection() const { return impl_ && impl_->q8.UsesCpu(); }
bool Decoder::UsesHip() const { return !impl_; }
const std::string& Decoder::HipDeviceName() const {
#ifdef ENGINE_ENABLE_HIP
  if (hip_) return hip_->DeviceName();
#endif
  throw std::logic_error("Whisper decoder is not using HIP");
}

void Decoder::Prepare(std::span<const float> encoder) {
#ifdef ENGINE_ENABLE_HIP
  if (hip_) return hip_->Prepare(encoder);
#endif
  auto& d = *impl_;
  if (encoder.size() != std::size_t(kRows) * kWidth &&
      (d.attention || encoder.size() != std::size_t(Encoder::kShortFrames / 2) * kWidth))
    throw std::invalid_argument("Whisper decoder received encoder rows incompatible with its attention backend");
  const int rows = static_cast<int>(encoder.size() / kWidth);
  d.position = kPositions;
  for (int index = 0; index < kLayers; ++index) {
    const auto& layer = d.layers[index];
    const auto* bias = layer.cross_v_bias.data();
    float* cross = d.attention ? d.cross_scratch.get() : d.cross_host[index].get();
    d.bfp.Run(layer.cross_kv, encoder.data(), rows, cross);
    host::ParallelFor(rows, 32, [&](std::size_t first, std::size_t last) {
      for (auto row = first; row < last; ++row) {
        auto* v = cross + row * kKvWidth + kWidth;
        for (int i = 0; i < kWidth; ++i) v[i] += bias[i];
      }
    });
    if (d.attention) d.attention->SetCrossCache(index, {cross, kCrossElements});
  }
  d.cross_rows = rows;
  d.position = 0;
}

std::span<const float> Decoder::Step(std::uint32_t token) {
#ifdef ENGINE_ENABLE_HIP
  if (hip_) return hip_->Step(token);
#endif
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
    if (d.attention) {
      d.attention->SelfStep(index, d.qkv.data(), d.qkv.data() + kWidth, d.position, d.value.data());
    } else {
      auto* cache = d.self_host[index].get();
      std::copy_n(d.qkv.data() + kWidth, kKvWidth, cache + d.position * kKvWidth);
      whisper_bench::CpuDecoderAttention(d.qkv.data(), cache, d.position + 1, d.value.data());
    }
    l.self_out.AddResidual(d.q8, d.value.data(), d.temp.data(), d.x.data());
    l.cross_norm.Run(d.x.data(), d.n.data());
    l.cross_q.Run(d.q8, d.n.data(), d.temp.data());
    if (d.attention)
      d.attention->Cross(index, d.temp.data(), d.value.data());
    else
      whisper_bench::CpuDecoderAttention(d.temp.data(), d.cross_host[index].get(), d.cross_rows, d.value.data());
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
