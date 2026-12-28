#include <gufo/ext/experimental/npu.hpp>

#include "decoder_attention.hpp"
#include "q8_weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace host = gufo::npu::host;
using Clock = std::chrono::steady_clock;
using Path = std::filesystem::path;
constexpr int kWidth = 1280, kHeads = 20, kHeadWidth = 64, kHidden = 5120;
constexpr int kDefaultSelfRows = 4, kCrossRows = 1500, kVocab = 51866;
constexpr int kKvWidth = 2 * kWidth;
// Gufo pads to 512-code chunks and its output tiling internally (about 109 MiB
// packed for these matrices, including the partial vocabulary tile).
constexpr std::size_t kArenaBytes = std::size_t(112) << 20;
constexpr float kNormEps = 1e-5f;
static_assert(kWidth == kHeads * kHeadWidth);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

std::vector<float> Read(const Path& dir, std::string_view name, std::size_t count) {
  const auto path = dir / (std::string(name) + ".f32");
  const auto bytes = static_cast<std::streamsize>(count * sizeof(float));
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != bytes)
    throw std::runtime_error("missing or wrong-sized fixture: " + path.string());
  std::vector<float> data(count);
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(data.data()), bytes))
    throw std::runtime_error("failed reading fixture: " + path.string());
  if (!std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }))
    throw std::runtime_error("nonfinite fixture data: " + path.string());
  return data;
}

struct Norm {
  Norm(const Path& dir, const std::string& name)
      : weights(Read(dir, name + "_w", kWidth)), bias(Read(dir, name + "_b", kWidth)) {}

  void Run(const float* x, float* y) const {
    host::LayerNormRows(x, y, 1, kWidth, weights.data(), bias.data(), kNormEps);
  }

  std::vector<float> weights, bias;
};

enum Matrix { kSelfQkv, kSelfOut, kCrossQ, kCrossOut, kUp, kDown, kToken, kMatrixCount };
struct Shape {
  const char* name;
  int outputs, inputs;
};
constexpr std::array<Shape, kMatrixCount> kShapes = {{
    {"self_qkv", 3 * kWidth, kWidth}, {"self_out", kWidth, kWidth},
    {"cross_q", kWidth, kWidth}, {"cross_out", kWidth, kWidth},
    {"up", kHidden, kWidth}, {"down", kWidth, kHidden}, {"token", kVocab, kWidth},
}};

struct LayerFixture {
  LayerFixture(const Path& dir, int rows)
      : self_cache(Read(dir, "self_cache", (rows - 1) * kKvWidth)),
        cross_cache(Read(dir, "cross_cache", kCrossRows * kKvWidth)),
        self_norm(dir, "self_norm"), cross_norm(dir, "cross_norm"),
        ffn_norm(dir, "ffn_norm"),
        ref_y(Read(dir, "ref_y", kWidth)), ref_kv(Read(dir, "ref_kv", kKvWidth)) {
    self_cache.resize(rows * kKvWidth);
    for (std::size_t i = 0; i < kToken; ++i) {
      const auto& shape = kShapes[i];
      biases[i] = Read(dir, std::string(shape.name) + "_b", shape.outputs);
    }
  }

  std::vector<float> self_cache, cross_cache;
  Norm self_norm, cross_norm, ffn_norm;
  std::vector<float> ref_y, ref_kv;
  std::array<std::vector<float>, kToken> biases;
};

using MatrixIds = std::array<int, kToken>;
int ReadWeight(const Path& dir, Matrix matrix, gufo::npu::Q8Gemm* gemm) {
  const auto& shape = kShapes[matrix];
  const auto weights = Read(dir, std::string(shape.name) + "_w",
                            std::size_t(shape.outputs) * shape.inputs);
  return gemm ? whisper_bench::UploadQ8(*gemm, shape.outputs, shape.inputs, weights) : 0;
}

void CpuAttention(const float* q, const float* cache, std::size_t rows, float* out) {
  // The single-query Gufo host path accepts an independent key range. Each
  // cached row stores K then V, so both strides span twice the model width.
  const host::AttentionArgs args{q, kWidth, cache, kKvWidth, cache + kWidth,
                                  kKvWidth, out, kWidth, 1, kHeads, kHeads,
                                  kHeadWidth, kHeadWidth, 0.125f};
  host::Attention(args, [rows](std::size_t, std::size_t* begin, std::size_t* end) {
    *begin = 0;
    *end = rows;
  });
}

void AddResidual(float* state, const float* projected, const float* bias) {
  for (int i = 0; i < kWidth; ++i) state[i] += projected[i] + bias[i];
}

void AddBias(float* values, const std::vector<float>& bias) {
  for (std::size_t i = 0; i < bias.size(); ++i) values[i] += bias[i];
}

double Millis(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

enum Phase {
  kSelfNorm, kSelfQkvWall, kAppend, kSelfAttn, kSelfOutWall, kSelfResidual,
  kCrossNorm, kCrossQWall, kCrossBias, kCrossAttn, kCrossOutWall, kCrossResidual,
  kFfnNorm, kUpWall, kGelu, kDownWall, kFfnResidual, kBlock,
  kFinalNorm, kTokenWall, kVocabHead, kTotal, kProjectionWall,
  kSelfSyncIn, kSelfRun, kSelfSyncOut, kCrossSyncIn, kCrossRun, kCrossSyncOut,
  kPhaseCount,
};
constexpr std::array<const char*, kPhaseCount> kPhaseNames = {{
    "self_norm_cpu", "self_qkv_q8_wall", "self_bias_and_kv_append_cpu", "self_attention_wall",
    "self_out_q8_wall", "self_residual_cpu", "cross_norm_cpu", "cross_q_q8_wall",
    "cross_q_bias_cpu", "cross_attention_wall", "cross_out_q8_wall", "cross_residual_cpu",
    "ffn_norm_cpu", "up_q8_wall", "up_bias_and_gelu_cpu", "down_q8_wall", "ffn_residual_cpu",
    "decoder_block_wall", "final_norm_cpu", "vocab_projection_q8_wall", "vocab_head_wall",
    "token_total_wall", "decoder_projection_q8_wall",
    "self_pack_sync", "self_dispatch_wait", "self_readback",
    "cross_pack_sync", "cross_dispatch_wait", "cross_readback",
}};
using Timing = std::array<double, kPhaseCount>;

struct Workspace {
  std::array<float, kWidth> y, normed, attn, projected, q;
  std::array<float, 3 * kWidth> qkv;
  std::array<float, kHidden> hidden;
  std::vector<float> logits = std::vector<float>(kVocab);
};

void Verify(std::string_view name, std::span<const float> reference, const float* output,
            double max_relative_l2, double min_cosine);

void LayerStep(const MatrixIds& ids, gufo::npu::Q8Gemm& gemm, LayerFixture& f,
               const float* input, Workspace& s, Timing& timing,
               whisper_bench::DecoderAttention* npu, std::size_t layer,
               int self_rows, bool verify, bool sequence) {
  const auto phase = [&](Phase label, auto&& task) {
    const auto t = Clock::now();
    task();
    timing[label] += Millis(t);
  };
  const auto project = [&](Phase label, Matrix matrix, const float* x, float* y) {
    // Run() wall includes host activation packing, transfers, dispatch/wait and unpacking.
    phase(label, [&] { gemm.Run(ids[matrix], x, 1, y); });
  };
  const auto residual = [&](Phase label, Matrix matrix) {
    phase(label, [&] { AddResidual(s.y.data(), s.projected.data(), f.biases[matrix].data()); });
  };

  phase(kSelfNorm, [&] { f.self_norm.Run(input, s.normed.data()); });
  project(kSelfQkvWall, kSelfQkv, s.normed.data(), s.qkv.data());
  phase(kAppend, [&] {
    AddBias(s.qkv.data(), f.biases[kSelfQkv]);
    // Repeat this position: prefix K/V is unchanged, only the current row is overwritten.
    std::copy_n(s.qkv.data() + kWidth, kKvWidth,
                f.self_cache.data() + (self_rows - 1) * kKvWidth);
  });
  phase(kSelfAttn, [&] {
    if (npu) {
      const auto t = sequence
          ? npu->SelfStep(layer, s.qkv.data(), s.qkv.data() + kWidth, self_rows - 1, s.attn.data())
          : npu->Self(s.qkv.data(), f.self_cache, s.attn.data());
      timing[kSelfSyncIn] += t.sync_in;
      timing[kSelfRun] += t.dispatch_wait;
      timing[kSelfSyncOut] += t.sync_out;
    } else {
      CpuAttention(s.qkv.data(), f.self_cache.data(), self_rows, s.attn.data());
    }
  });
  if (npu && verify) {
    std::array<float, kWidth> oracle;
    CpuAttention(s.qkv.data(), f.self_cache.data(), self_rows, oracle.data());
    Verify("self_attention", oracle, s.attn.data(), 2e-4, 0.99999);
  }
  project(kSelfOutWall, kSelfOut, s.attn.data(), s.projected.data());
  phase(kSelfResidual, [&] {
    for (int i = 0; i < kWidth; ++i)
      s.y[i] = input[i] + (s.projected[i] + f.biases[kSelfOut][i]);
  });

  phase(kCrossNorm, [&] { f.cross_norm.Run(s.y.data(), s.normed.data()); });
  project(kCrossQWall, kCrossQ, s.normed.data(), s.q.data());
  phase(kCrossBias, [&] { AddBias(s.q.data(), f.biases[kCrossQ]); });
  phase(kCrossAttn, [&] {
    if (npu) {
      const auto t = npu->Cross(layer, s.q.data(), s.attn.data());
      timing[kCrossSyncIn] += t.sync_in;
      timing[kCrossRun] += t.dispatch_wait;
      timing[kCrossSyncOut] += t.sync_out;
    } else {
      CpuAttention(s.q.data(), f.cross_cache.data(), kCrossRows, s.attn.data());
    }
  });
  if (npu && verify) {
    std::array<float, kWidth> oracle;
    CpuAttention(s.q.data(), f.cross_cache.data(), kCrossRows, oracle.data());
    Verify("cross_attention", oracle, s.attn.data(), 2e-4, 0.99999);
  }
  project(kCrossOutWall, kCrossOut, s.attn.data(), s.projected.data());
  residual(kCrossResidual, kCrossOut);

  phase(kFfnNorm, [&] { f.ffn_norm.Run(s.y.data(), s.normed.data()); });
  project(kUpWall, kUp, s.normed.data(), s.hidden.data());
  phase(kGelu, [&] {
    host::ActivateRows(s.hidden.data(), 1, kHidden, f.biases[kUp].data(), host::Activation::kGeluErf);
  });
  project(kDownWall, kDown, s.hidden.data(), s.projected.data());
  residual(kFfnResidual, kDown);
  if (verify) {
    Verify("block_output", f.ref_y, s.y.data(), 0.03, 0.999);
    Verify("appended_kv", f.ref_kv, f.self_cache.data() + (self_rows - 1) * kKvWidth,
           0.02, 0.9995);
  }
}

void Verify(std::string_view name, std::span<const float> reference, const float* output,
            double max_relative_l2, double min_cosine) {
  double error2 = 0, expected2 = 0, actual2 = 0, dot = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double expected = reference[i], actual = output[i];
    if (!std::isfinite(actual))
      throw std::runtime_error(std::string(name) + " contains a nonfinite result at " + std::to_string(i));
    const double error = actual - expected;
    error2 += error * error;
    expected2 += expected * expected;
    actual2 += actual * actual;
    dot += expected * actual;
  }
  const double relative_l2 = std::sqrt(error2 / expected2);
  const double cosine = dot / std::sqrt(expected2 * actual2);
  std::cout << std::setprecision(8) << "verify=" << name << " relative_l2=" << relative_l2
            << " cosine=" << cosine << " max_relative_l2=" << max_relative_l2
            << " min_cosine=" << min_cosine << '\n';
  if (!(std::isfinite(relative_l2) && std::isfinite(cosine) && relative_l2 <= max_relative_l2 &&
        cosine >= min_cosine))
    throw std::runtime_error(std::string(name) + " failed FP32 relative L2/cosine bounds");
}



void Report(const std::vector<Timing>& samples, bool npu) {
  std::vector<double> values(samples.size());
  std::cout << std::fixed << std::setprecision(4);
  for (std::size_t p = 0; p < (npu ? kPhaseCount : kSelfSyncIn); ++p) {
    std::transform(samples.begin(), samples.end(), values.begin(), [p](const Timing& t) { return t[p]; });
    std::sort(values.begin(), values.end());
    const auto percentile = [&](double fraction) {
      return values[static_cast<std::size_t>(std::ceil(fraction * values.size())) - 1];
    };
    std::cout << "phase=" << kPhaseNames[p] << " p50_ms=" << percentile(0.5)
              << " p95_ms=" << percentile(0.95) << '\n';
  }
}

int Iterations(std::string_view text) {
  int count = 0;
  const auto* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, count);
  if (result.ec != std::errc{} || result.ptr != end || count <= 0)
    throw std::runtime_error("iterations must be a positive integer");
  return count;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool sequence = argc > 1 && std::string_view(argv[argc - 1]) == "--sequence";
    if (sequence) --argc;
    const bool check = argc >= 2 && std::string_view(argv[1]) == "--check";
    if (argc < (check ? 3 : 2) || argc > (check ? 5 : 6)) {
      std::cerr << "usage: decoder_step FIXTURE_DIR [ITERATIONS [ATTENTION_DESIGN_DIR|- [LAYERS [SELF_KEYS]]]] [--sequence]\n"
                   "       decoder_step --check FIXTURE_DIR [LAYERS [SELF_KEYS]]\n";
      return 2;
    }
    if constexpr (std::endian::native != std::endian::little)
      throw std::runtime_error("fixture requires a little-endian host");
    const int iterations = !check && argc >= 3 ? Iterations(argv[2]) : 20;
    const Path dir(argv[check ? 2 : 1]);
    const int extra = check ? 3 : 4;
    const int layers = argc > extra ? Iterations(argv[extra]) : 1;
    const int self_rows = argc > extra + 1 ? Iterations(argv[extra + 1]) : kDefaultSelfRows;
    if (layers > 4 || self_rows > 448)
      throw std::runtime_error("Whisper Turbo supports at most 4 decoder layers and 448 positions");

    if (sequence && (check || argc < 4 || std::string_view(argv[3]) == "-"))
      throw std::runtime_error("--sequence requires an NPU attention design");
    const auto setup = Clock::now();
    const auto x = sequence ? Read(dir, "prompt_x", std::size_t(self_rows) * kWidth)
                            : Read(dir, "x", kWidth);
    const Norm final_norm(dir, "final_norm");
    const auto ref_logits = Read(dir, "ref_logits", kVocab);

    std::optional<gufo::npu::Device> device;
    std::optional<gufo::npu::Q8Gemm> gemm;
    std::optional<whisper_bench::DecoderAttention> attention;
    if (!check) {
      device.emplace(gufo::npu::Device::Open());
      gemm.emplace(gufo::npu::Q8Gemm::Open(*device, gufo::npu::FindDesign("q8gemm"),
                                          kArenaBytes + (std::size_t(layers - 1) << 25)));
      if (argc >= 4 && std::string_view(argv[3]) != "-")
        attention.emplace(*device, argv[3], self_rows);
    }
    auto* npu = attention ? &*attention : nullptr;
    auto* q8 = gemm ? &*gemm : nullptr;
    const int token_id = ReadWeight(dir, kToken, q8);
    std::vector<LayerFixture> fixtures;
    std::vector<MatrixIds> ids(layers);
    fixtures.reserve(layers);
    for (int i = 0; i < layers; ++i) {
      const auto path = i == 0 ? dir : dir / ("layer_" + std::to_string(i));
      auto& f = fixtures.emplace_back(path, self_rows);
      for (int matrix = 0; matrix < kToken; ++matrix)
        ids[i][matrix] = ReadWeight(path, static_cast<Matrix>(matrix), q8);
      if (npu) {
        npu->AddCrossCache(f.cross_cache);
        if (sequence) npu->AddSelfCache();
      }
    }
    if (check) {
      std::cout << "fixture_check=pass layers=" << layers << " self_rows=" << self_rows
                << " cross_rows=" << kCrossRows << " vocab=" << kVocab << '\n';
      return 0;
    }

    Workspace work;
    std::vector<Timing> samples;
    samples.reserve(std::size_t(iterations) * (sequence ? self_rows : 1));
    std::cout << "decoder=whisper-large-v3-turbo layers=" << layers << " query_rows=1"
              << " sequence=" << sequence
              << " self_cache_prefix=" << (sequence ? 0 : self_rows - 1)
              << " self_keys=" << self_rows
              << " cross_keys=" << kCrossRows << " vocab=" << kVocab
              << " projections=gufo_npu_q8gemm attention=" << (npu ? "gufo_npu_custom" : "cpu")
              << " layer_norm=cpu gelu=cpu cache_append=cpu"
              << (layers == 4 ? " vocab_head=after_full_decoder" : " vocab_head=after_partial_decoder")
              << " q8_weight_block=32 warmup=1 iterations=" << iterations
              << " setup_ms=" << Millis(setup) << '\n';

    const auto step = [&](int position, bool verify) {
      Timing timing{};
      const auto start = Clock::now();
      const float* input = x.data() + (sequence ? position * kWidth : 0);
      for (int i = 0; i < layers; ++i) {
        if (verify) std::cout << "verification_layer=" << i << '\n';
        LayerStep(ids[i], *q8, fixtures[i], input, work, timing, npu, i, position + 1,
                  verify, sequence);
        input = work.y.data();
      }
      const auto head = Clock::now();
      timing[kBlock] = Millis(start);
      final_norm.Run(input, work.normed.data());
      const auto project = Clock::now();
      timing[kFinalNorm] = Millis(head);
      q8->Run(token_id, work.normed.data(), 1, work.logits.data());
      timing[kTokenWall] = Millis(project);
      timing[kVocabHead] = Millis(head);
      timing[kTotal] = Millis(start);
      timing[kProjectionWall] = timing[kSelfQkvWall] + timing[kSelfOutWall] +
          timing[kCrossQWall] + timing[kCrossOutWall] + timing[kUpWall] + timing[kDownWall];
      if (verify) Verify("vocab_head", ref_logits, work.logits.data(), 0.03, 0.999);
      return timing;
    };

    const int begin = sequence ? 0 : self_rows - 1;
    for (int position = begin; position < self_rows; ++position)
      step(position, position == self_rows - 1);
    for (int iteration = 0; iteration < iterations; ++iteration)
      for (int position = begin; position < self_rows; ++position)
        samples.push_back(step(position, false));
    Verify("timed_vocab_head", ref_logits, work.logits.data(), 0.03, 0.999);
    Report(samples, npu != nullptr);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "decoder_step: " << error.what() << '\n';
    return 1;
  }
}
