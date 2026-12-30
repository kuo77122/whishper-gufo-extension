#include "whisper_hip_decoder.hpp"

#include "hip_encoder_core.hpp"
#include "hip_batch_projection.hpp"
#include "whisper_decode_policy.hpp"
#include "whisper_weights.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <string_view>
#include <variant>

namespace whisper_turbo {
namespace {
using namespace hip_decode;
constexpr auto kEmbedding = "model.decoder.embed_tokens.weight";
constexpr int kCrossWidth = 2 * W;

template<int Width = W>
std::vector<float> Join(Weights& weights, const std::string& prefix, std::string_view names) {
  std::vector<float> result;
  result.reserve(names.size() * Width * Width);
  for (const char name : names) {
    const auto part = weights.Read(prefix + name + "_proj.weight", {Width, Width});
    result.insert(result.end(), part.begin(), part.end());
  }
  return result;
}

template<int Width = W>
struct WeightsSource {
  Weights& weights;
  std::string prefix;
  std::vector<float> operator()(std::string_view key, int rows, int cols) const {
    if (key == "token_w") return weights.Read(kEmbedding, {std::uint64_t(rows), Width});
    if (key == "self_qkv_w") return Join<Width>(weights, prefix + "self_attn.", "qkv");
    if (key == "self_qkv_b") {
      std::vector<float> bias(3 * Width);
      auto q = weights.Read(prefix + "self_attn.q_proj.bias", {Width});
      auto v = weights.Read(prefix + "self_attn.v_proj.bias", {Width});
      std::ranges::copy(q, bias.begin());
      std::ranges::copy(v, bias.begin() + 2 * Width);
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

template<int Width>
struct CrossProjection {
  explicit CrossProjection(Weights& w, int layer_count)
      : weights(layer_count), bias(layer_count) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
      const auto prefix = "model.decoder.layers." + std::to_string(i) + ".encoder_attn.";
      weights[i] = std::make_unique<Device<std::uint16_t>>(2 * Width * Width);
      upload(*weights[i], Join<Width>(w, prefix, "kv"));
      bias[i] = std::make_unique<Device<float>>(Width);
      bias[i]->load(w.Read(prefix + "v_proj.bias", {Width}).data(), Width);
    }
  }
  void Prepare(const std::uint16_t* input, float* cross, ResidentDecoderFor<Width>& decoder,
               Bf16Gemm& gemm, hipStream_t stream) {
    for (std::size_t i = 0; i < weights.size(); ++i) {
      gemm.Run(weights[i]->ptr, input, cross, R, 2 * Width, Width, stream);
      pack_cross<Width><<<grid(R*Width),256,0,stream>>>(cross, bias[i]->ptr, decoder.layers[i]->cross.ptr);
    }
    check(hipGetLastError());
    check(hipStreamSynchronize(stream));
  }

  std::vector<std::unique_ptr<Device<std::uint16_t>>> weights;
  std::vector<std::unique_ptr<Device<float>>> bias;
};

template<int Width>
struct GpuEncoder {
  GpuEncoder(Weights& w, int mel_bins, int layers) : encoder(w, mel_bins, layers) {}

  void Encode(std::span<const float> window, hipStream_t stream) {
    encoder.Encode(window, gemm, stream);
    check(hipStreamSynchronize(stream));
  }
  void Prepare(CrossProjection<Width>& projection, ResidentDecoderFor<Width>& decoder) {
    const auto stream = decoder.queue.stream;
    as_bf16<<<grid(R*Width),256,0,stream>>>(encoder.Output(), input.ptr, R*Width);
    FillCross(projection, decoder, stream);
  }
  void FillCross(CrossProjection<Width>& projection, ResidentDecoderFor<Width>& decoder, hipStream_t stream) {
    projection.Prepare(input.ptr, cross.ptr, decoder, gemm, stream);
  }

  ResidentEncoderFor<Width> encoder;
  Bf16Gemm gemm;
  Device<std::uint16_t> input{R*Width};
  Device<float> cross{R*2*Width};
};

struct GpuPrefill {
  GpuPrefill(Weights& w, int mel_bins, int decoder_layers)
      : encoder(w, mel_bins, 32), projection(w, decoder_layers) {}

  GpuEncoder<W> encoder;
  CrossProjection<W> projection;
};

struct BatchVerifier {
  BatchVerifier(ResidentDecoder& decoder, std::size_t size)
      : gpu(decoder), block(size), input(size * W), positions(size),
        norm(size * W), qkv(size * 3 * W), attn(size * W), hidden(size * F),
        partial(size * HEADS * kCrossSplits * kPartialStride),
        output(size * decoder.vocab.rows), host_input(size * W),
        host_positions(size), host_output(size * decoder.vocab.rows) {
    const auto stream = gpu.queue.stream;
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    if (block == 2) Launch<2>();
    else Launch<4>();
    hipGraph_t captured{};
    const auto end = hipStreamEndCapture(stream, &captured);
    const auto status = end == hipSuccess
        ? hipGraphInstantiate(&graph, captured, nullptr, nullptr, 0) : end;
    if (captured) (void)hipGraphDestroy(captured);
    check(status);
  }

  ~BatchVerifier() { if (graph) (void)hipGraphExecDestroy(graph); }

  template<int Batch>
  void Launch() {
    const auto s = gpu.queue.stream;
    for (const auto& layer : gpu.layers) {
      const auto& l = *layer;
      for (int b = 0; b < Batch; ++b)
        l.self_norm.run(s, input.ptr + b*W, norm.ptr + b*W);
      RunBatch<Batch, Epilogue::Plain>(l.qkv, s, norm.ptr, qkv.ptr);
      for (int b = 0; b < Batch; ++b)
        update_self<<<10,256,0,s>>>(qkv.ptr + b*3*W, l.qkv_bias.ptr,
                                    l.self.ptr, positions.ptr + b);
      for (int b = 0; b < Batch; ++b)
        attention<false><<<HEADS,256,0,s>>>(qkv.ptr + b*3*W, l.self.ptr,
                                             positions.ptr + b, attn.ptr + b*W);
      RunBatch<Batch, Epilogue::Residual>(l.self_out, s, attn.ptr, input.ptr, l.self_bias.ptr);
      for (int b = 0; b < Batch; ++b)
        l.cross_norm.run(s, input.ptr + b*W, norm.ptr + b*W);
      RunBatch<Batch, Epilogue::Bias>(l.cross_q, s, norm.ptr, attn.ptr, l.query_bias.ptr);
      attention<true,true,W,2><<<dim3(HEADS,kCrossSplits,Batch/2),256,0,s>>>(
          attn.ptr, l.cross.ptr, nullptr, partial.ptr);
      merge_cross<<<dim3(HEADS,Batch),D,0,s>>>(partial.ptr, norm.ptr);
      RunBatch<Batch, Epilogue::Residual>(l.cross_out, s, norm.ptr, input.ptr, l.cross_bias.ptr);
      for (int b = 0; b < Batch; ++b)
        l.ffn_norm.run(s, input.ptr + b*W, norm.ptr + b*W);
      RunBatch<Batch, Epilogue::Gelu>(l.up, s, norm.ptr, hidden.ptr, l.up_bias.ptr);
      RunBatchDown<Batch>(l, s, hidden.ptr, input.ptr);
    }
    for (int b = 0; b < Batch; ++b)
      gpu.final_norm.run(s, input.ptr + b*W, norm.ptr + b*W);
    RunBatch<Batch, Epilogue::Plain>(gpu.vocab, s, norm.ptr, output.ptr);
  }

  void Run() {
    const auto s = gpu.queue.stream;
    check(hipMemcpyAsync(input.ptr, host_input.data(), host_input.size()*sizeof(float),
                         hipMemcpyHostToDevice, s));
    check(hipMemcpyAsync(positions.ptr, host_positions.data(), host_positions.size()*sizeof(int),
                         hipMemcpyHostToDevice, s));
    check(hipGraphLaunch(graph, s));
    check(hipGetLastError());
    check(hipMemcpyAsync(host_output.data(), output.ptr, host_output.size()*sizeof(float),
                         hipMemcpyDeviceToHost, s));
    check(hipStreamSynchronize(s));
  }

  ResidentDecoder& gpu;
  std::size_t block;
  Device<float> input;
  Device<int> positions;
  Device<float> norm, qkv, attn, hidden, partial, output;
  std::vector<float> host_input;
  std::vector<int> host_positions;
  std::vector<float> host_output;
  hipGraphExec_t graph{};
};

template<int Width, int Layers>
struct DraftDecoder {
  DraftDecoder(const std::filesystem::path& file, int vocab_size)
      : weights(file), gpu(WeightsSource<Width>{weights, "model.decoder."}, Layers, vocab_size),
        projection(weights, Layers),
        positions(weights.Read("model.decoder.embed_positions.weight", {MAX_POS, Width})),
        logits(vocab_size) {
    for (int i = 0; i < Layers; ++i)
      gpu.LoadLayer(i, WeightsSource<Width>{weights, "model.decoder.layers." + std::to_string(i) + "."});
    gpu.CaptureGraph();
    if constexpr (Width != W) encoder.emplace(weights, 80, Layers);
  }

  void Prepare(GpuEncoder<W>& target, hipStream_t target_stream, std::span<const float> window) {
    position = MAX_POS;
    if constexpr (Width == W) {
      target.FillCross(projection, gpu, target_stream);
    } else {
      encoder->Encode(window, gpu.queue.stream);
      encoder->Prepare(projection, gpu);
    }
    position = 0;
  }

  std::span<const float> Step(std::uint32_t token) {
    if (position >= MAX_POS)
      throw std::runtime_error("Whisper draft requires a prepared window and a free token position");
    weights.ReadRow(kEmbedding, logits.size(), token, input.hidden);
    const auto* pos = positions.data() + position * Width;
    for (int i = 0; i < Width; ++i) input.hidden[i] += pos[i];
    input.position = position;
    try {
      gpu.Step(input, logits.data());
    } catch (...) {
      position = MAX_POS;
      throw;
    }
    ++position;
    return logits;
  }

  Weights weights;
  ResidentDecoderFor<Width> gpu;
  CrossProjection<Width> projection;
  std::optional<GpuEncoder<Width>> encoder;
  std::vector<float> positions;
  std::vector<float> logits;
  TokenInputFor<Width> input;
  int position = MAX_POS;
};

using DistilDraft = DraftDecoder<W, 2>;
using BaseDraft = DraftDecoder<512, 6>;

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
  std::unique_ptr<BatchVerifier> verifier;
  std::optional<std::variant<DistilDraft, BaseDraft>> draft;
  std::vector<float> positions;
  std::unique_ptr<float[]> cross;
  std::vector<float> logits;
  std::vector<int> ids;
  std::vector<std::vector<float>> value_bias;
  TokenInput input;
  std::string device;
  int position = MAX_POS;
  bool prepared = false;

  void ResetDraft() {
    if (draft) std::visit([](auto& decoder) { decoder.position = MAX_POS; }, *draft);
  }
};

HipDecoder::HipDecoder(gufo::npu::Device& device, Weights& weights)
    : impl_(std::make_unique<Impl>(&device, weights, 128, 4, VOCAB)) {}
HipDecoder::HipDecoder(Weights& weights, int mel_bins, int decoder_layers, int vocab_size)
    : impl_(std::make_unique<Impl>(nullptr, weights, mel_bins, decoder_layers, vocab_size)) {}
HipDecoder::~HipDecoder() = default;

void HipDecoder::Prepare(std::span<const float> encoder) {
  auto& d = *impl_;
  d.position = MAX_POS;
  d.prepared = false;
  d.ResetDraft();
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
  d.prepared = true;
}

void HipDecoder::Encode(std::span<const float> window) {
  auto& d = *impl_;
  d.position = MAX_POS;
  d.prepared = false;
  d.ResetDraft();
  if (!d.resident) throw std::logic_error("Whisper HIP encoder was not selected");
  d.resident->encoder.Encode(window, d.gpu.queue.stream);
}

void HipDecoder::PrepareResident() {
  auto& d = *impl_;
  if (!d.resident) throw std::logic_error("Whisper HIP encoder was not selected");
  d.position = MAX_POS;
  d.prepared = false;
  d.ResetDraft();
  d.resident->encoder.Prepare(d.resident->projection, d.gpu);
  d.position = 0;
  d.prepared = true;
}

void HipDecoder::EnableSpeculation(DraftModel model, const std::filesystem::path& draft_file, std::size_t block) {
  auto& d = *impl_;
  if (block != 2 && block != 4)
    throw std::invalid_argument("Whisper verifier block must be 2 or 4");
  if (!d.resident || d.gpu.layers.size() != 32)
    throw std::logic_error("Whisper verifier requires the full HIP large-v2 decoder");
  if (d.verifier) throw std::logic_error("Whisper speculation is already enabled");
  auto verifier = std::make_unique<BatchVerifier>(d.gpu, block);
  const auto vocab = static_cast<int>(d.logits.size());
  if (model == DraftModel::kBase)
    d.draft.emplace(std::in_place_type<BaseDraft>, draft_file, vocab);
  else
    d.draft.emplace(std::in_place_type<DistilDraft>, draft_file, vocab);
  d.verifier = std::move(verifier);
}

void HipDecoder::PrepareDraft(std::span<const float> window) {
  auto& d = *impl_;
  if (!d.draft) throw std::logic_error("Whisper speculation is not enabled");
  if (!d.prepared || !d.resident)
    throw std::logic_error("Whisper draft requires a prepared resident encoder window");
  std::visit([&](auto& draft) { draft.Prepare(d.resident->encoder, d.gpu.queue.stream, window); }, *d.draft);
}

std::span<const float> HipDecoder::DraftStep(std::uint32_t token) {
  auto& d = *impl_;
  if (!d.draft) throw std::logic_error("Whisper speculation is not enabled");
  return std::visit([token](auto& draft) { return draft.Step(token); }, *d.draft);
}

void HipDecoder::Rewind(std::size_t position) {
  auto& d = *impl_;
  if (!d.draft || !d.prepared || position > static_cast<std::size_t>(d.position))
    throw std::invalid_argument("Whisper rewind requires a valid prefix in both decoders");
  std::visit([&](auto& draft) {
    if (draft.position == MAX_POS || position > static_cast<std::size_t>(draft.position))
      throw std::invalid_argument("Whisper rewind requires a valid prefix in both decoders");
    draft.position = static_cast<int>(position);
  }, *d.draft);
  d.position = static_cast<int>(position);
}

std::span<const float> HipDecoder::Verify(std::span<const std::uint32_t> tokens) {
  auto& d = *impl_;
  if (!d.verifier) throw std::logic_error("Whisper verifier is not configured");
  auto& verifier = *d.verifier;
  if (tokens.size() != verifier.block)
    throw std::invalid_argument("Whisper verifier token count must match its configured block");
  if (d.position > MAX_POS - static_cast<int>(verifier.block))
    throw std::runtime_error("Whisper decoder requires a prepared window and free token positions");
  for (std::size_t b = 0; b < verifier.block; ++b) {
    auto row = std::span(verifier.host_input).subspan(b*W, W);
    d.weights.ReadRow(kEmbedding, d.logits.size(), tokens[b], row);
    const auto* pos = d.positions.data() + (d.position + b)*W;
    for (int i = 0; i < W; ++i) row[i] += pos[i];
    verifier.host_positions[b] = d.position + static_cast<int>(b);
  }
  try {
    verifier.Run();
  } catch (...) {
    d.position = MAX_POS;
    d.prepared = false;
    d.ResetDraft();
    throw;
  }
  d.position += static_cast<int>(verifier.block);
  return verifier.host_output;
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
    d.prepared = false;
    d.ResetDraft();
    throw;
  }
  ++d.position;
  return d.logits;
}

const std::string& HipDecoder::DeviceName() const { return impl_->device; }
}  // namespace whisper_turbo
