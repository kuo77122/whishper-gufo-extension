#include <gufo/ext/experimental/npu.hpp>

#include "cascade_encoder_attention.hpp"
#include "q8_weights.hpp"

#ifdef WHISPER_BENCH_FUSED
#include "fused_attention_kernel.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
namespace host = gufo::npu::host;
using Clock = std::chrono::steady_clock;
#ifdef WHISPER_BENCH_SHORT_WINDOW
constexpr int kRows = 750;
using Cascade = whisper_turbo::ShortCascadeEncoderAttention;
#else
constexpr int kRows = 1500;
using Cascade = whisper_turbo::CascadeEncoderAttention;
#endif
constexpr int kDim = 1280, kHidden = 5120, kHeads = 20;
constexpr std::size_t kElements = std::size_t(kRows) * kDim;
constexpr std::size_t kQkvElements = kElements * 3;
constexpr std::size_t kHiddenElements = std::size_t(kRows) * kHidden;
constexpr unsigned kMaxLayers = 32;
#ifdef WHISPER_BENCH_XDNA2_SWITCH_STACK
constexpr bool kSwitchStack = true;
#else
constexpr bool kSwitchStack = false;
#endif
constexpr std::size_t kPackedBytesPerLayer = std::size_t(32) << 20;

std::vector<float> Read(const std::filesystem::path& dir, const char* name,
                        std::size_t count) {
  const auto path = dir / name;
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != static_cast<std::streamoff>(count * sizeof(float)))
    throw std::runtime_error("missing or wrong-sized fixture: " + path.string());
  std::vector<float> data(count);
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(data.data()),
               static_cast<std::streamsize>(count * sizeof(float))))
    throw std::runtime_error("failed reading fixture: " + path.string());
  return data;
}

enum Phase { kNorm1, kQkv, kAttention, kOut, kResidual, kNorm2, kFc1, kGelu,
             kFc2, kPhaseCount };
constexpr std::array<const char*, kPhaseCount> kNames = {
    "norm1", "qkv_and_bias", "attention", "out_projection", "out_residual",
    "norm2", "fc1", "gelu_and_bias", "fc2_and_residual"};
struct Timing {
  double wall = 0, busy = 0, fused_dispatch = 0, fused_pack = 0, fused_unpack = 0;
  std::array<double, kPhaseCount> phase{};
  double sync_to = 0, sync_from = 0, to_attn = 0, to_mm = 0;
  double out_projection_busy = 0;
};

struct Layer {
  std::vector<float> reference, ln1w, ln1b, ln2w, ln2b, qkvb, outb, upb, downb;
  int qkv, out, up, down;
};

double Millis(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void AddBias(float* values, const float* bias, int width) {
  host::ParallelFor(kRows, 32, [&](std::size_t begin, std::size_t end) {
    for (std::size_t row = begin; row < end; ++row) {
      auto* dst = values + row * width;
      for (int i = 0; i < width; ++i) dst[i] += bias[i];
    }
  });
}

void AddResidual(float* values, const float* bias, const float* residual) {
  host::ParallelFor(kRows, 32, [&](std::size_t begin, std::size_t end) {
    for (std::size_t row = begin; row < end; ++row) {
      auto* dst = values + row * kDim;
      const auto* skip = residual + row * kDim;
      for (int i = 0; i < kDim; ++i) dst[i] += bias[i] + skip[i];
    }
  });
}

void PrintTiming(const char* label, const Timing& t, int iterations) {
  std::cout << label << " iterations=" << iterations << " wall_ms=" << t.wall / iterations;
  if (t.busy > 0)
    std::cout << " npu_busy_ms=" << t.busy / iterations
              << " wall_minus_busy_ms=" << (t.wall - t.busy) / iterations;
  std::cout << '\n';
  for (std::size_t i = 0; i < kNames.size(); ++i)
    std::cout << "  " << kNames[i] << "_ms=" << t.phase[i] / iterations << '\n';
}

double Percentile(std::vector<double>& values, double p) {
  std::sort(values.begin(), values.end());
  return values[static_cast<std::size_t>(std::ceil(values.size() * p)) - 1];
}

struct Samples {
  Samples(unsigned layers, int iterations) : by_layer(layers) {
    totals.reserve(iterations);
    for (auto& samples : by_layer) samples.reserve(iterations);
  }

  void Add(Timing total, const std::vector<Timing>& pass) {
    totals.push_back(total);
    for (std::size_t i = 0; i < by_layer.size(); ++i) by_layer[i].push_back(pass[i]);
  }

  std::vector<Timing> totals;
  std::vector<std::vector<Timing>> by_layer;
};

void Report(const char* mode, const Samples& data) {
  const auto& samples = data.totals;
  Timing mean;
  for (const auto& sample : samples) {
    mean.wall += sample.wall;
    mean.busy += sample.busy;
    for (std::size_t p = 0; p < kNames.size(); ++p) mean.phase[p] += sample.phase[p];
  }
  std::cout << "attention_mode=" << mode << '\n' << std::setprecision(3);
  PrintTiming("warm_mean", mean, static_cast<int>(samples.size()));

  std::vector<double> values(samples.size());
  const auto report = [&](const auto& source, const char* name, auto measure) {
    std::transform(source.begin(), source.end(), values.begin(), measure);
    const auto p50 = Percentile(values, 0.50);
    const auto p95 = Percentile(values, 0.95);
    std::cout << name << "_p50_ms=" << p50 << ' ' << name << "_p95_ms=" << p95 << ' ';
  };
  const auto phases = [&](const auto& source) {
    report(source, "wall", [](const Timing& t) { return t.wall; });
    for (std::size_t p = 0; p < kNames.size(); ++p)
      report(source, kNames[p], [p](const Timing& t) { return t.phase[p]; });
    if (source.front().out_projection_busy > 0)
      report(source, "out_projection_npu_wait", [](const Timing& t) { return t.out_projection_busy; });
    if (source.front().busy > 0)
      report(source, "projection_npu_busy", [](const Timing& t) { return t.busy; });
    if (source.front().fused_dispatch > 0) {
      report(source, "fused_dispatch_wait", [](const Timing& t) { return t.fused_dispatch; });
      report(source, "fused_pack_to_device", [](const Timing& t) { return t.fused_pack; });
      report(source, "fused_from_device_unpack", [](const Timing& t) { return t.fused_unpack; });
    }
    if (source.front().sync_to > 0 || source.front().sync_from > 0) {
      report(source, "pack", [](const Timing& t) { return t.fused_pack - t.sync_to; });
      report(source, "sync_to_device", [](const Timing& t) { return t.sync_to; });
      report(source, "sync_from_device", [](const Timing& t) { return t.sync_from; });
      report(source, "unpack", [](const Timing& t) { return t.fused_unpack - t.sync_from; });
    }
    if (source.front().to_attn > 0) {
      report(source, "switch_to_attention", [](const Timing& t) { return t.to_attn; });
      report(source, "switch_to_bfp", [](const Timing& t) { return t.to_mm; });
    }
    std::cout << '\n';
  };
  phases(samples);
  if (data.by_layer.size() > 1) {
    for (std::size_t i = 0; i < data.by_layer.size(); ++i) {
      std::cout << "attention_mode=" << mode << " layer=" << i << ' ';
      phases(data.by_layer[i]);
    }
  }
}

bool Verify(const char* mode, std::string_view output, const std::vector<float>& reference,
            const std::vector<float>& result) {
  double error2 = 0, ref2 = 0, got2 = 0, dot = 0;
  for (std::size_t i = 0; i < kElements; ++i) {
    const double expected = reference[i], actual = result[i], diff = actual - expected;
    if (!std::isfinite(actual)) throw std::runtime_error("encoder produced a non-finite output");
    error2 += diff * diff; ref2 += expected * expected;
    got2 += actual * actual; dot += actual * expected;
  }
  const double relative_l2 = std::sqrt(error2 / ref2);
  const double cosine = dot / std::sqrt(ref2 * got2);
  std::cout << std::setprecision(8) << "attention_mode=" << mode << ' ' << output
            << " relative_l2=" << relative_l2 << " cosine=" << cosine << '\n';
  return relative_l2 < 0.06 && cosine > 0.995;
}
}  // namespace

int main(int argc, char** argv) {
  try {
#ifdef WHISPER_BENCH_FUSED
    if (argc < 5 || argc > 6)
      throw std::runtime_error("usage: encoder_block_fused FIXTURE_DIR ITERATIONS POOL_SHARES XCLBIN [LAYERS]");
    static_assert(kRows == whisper_bench::kRows && kDim == whisper_bench::kWidth &&
                  kHeads == whisper_bench::kHeads);
#elif defined(WHISPER_BENCH_WARM_CASCADE)
    const std::string_view mode = argc == 7 ? argv[6] : "";
    const bool native_replay = mode == "native-replay";
    const bool fixed_qkv = native_replay || mode == "first" || mode == "roundtrip" || mode == "after-bfp";
    const bool projection_probe = mode == "projection";
    if (argc < 6 || argc > 7 || (argc == 7 && mode != "split" && !fixed_qkv && !projection_probe))
      throw std::runtime_error("usage: encoder_block_warm FIXTURE ITERATIONS POOL_SHARES WARM_BUNDLE LAYERS "
                               "[split|first|roundtrip|after-bfp|native-replay|projection]");
    const std::filesystem::path bundle(argv[4]);
    const bool warm_context = argc == 6;
#else
    if (argc < 2 || argc > 6)
      throw std::runtime_error("usage: encoder_block FIXTURE_DIR [ITERATIONS [POOL_SHARES [CASCADE_DESIGNS [LAYERS]]]]");
#endif
    const auto positive = [](std::string_view s, const char* name) {
      unsigned value = 0;
      const auto result = std::from_chars(s.data(), s.data() + s.size(), value);
      if (result.ec != std::errc{} || result.ptr != s.data() + s.size() ||
          value == 0 || value > static_cast<unsigned>(std::numeric_limits<int>::max()))
        throw std::runtime_error(std::string(name) + " must be a positive integer");
      return value;
    };
    const int iterations = argc > 2 ? static_cast<int>(positive(argv[2], "iterations")) : 20;
    const unsigned hardware = std::max(1u, std::thread::hardware_concurrency());
    const unsigned pools = argc > 3 ? positive(argv[3], "pool shares") :
                                      (hardware - 1) / 8 + 1;
    const unsigned layer_count = argc > 5 ? positive(argv[5], "layers") : 1;
    if (layer_count > kMaxLayers)
      throw std::runtime_error("Whisper Turbo has at most 32 encoder layers");
#ifdef WHISPER_BENCH_WARM_CASCADE
    if ((fixed_qkv || projection_probe) && layer_count != 1)
      throw std::runtime_error("fixed QKV and projection probes require one layer");
#endif
    if (pools > hardware)
      throw std::runtime_error("pool shares exceed the number of hardware threads");
    if constexpr (std::endian::native != std::endian::little)
      throw std::runtime_error("fixture requires a little-endian host");
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto setup = Clock::now();
    const std::filesystem::path dir(argv[1]);
    const auto x = Read(dir, "x.f32", kElements);

    // BfpGemm captures this environment variable at construction, before Open.
    if (setenv("GUFO_NPU_PROFILE", "1", 1) != 0)
      throw std::runtime_error("could not enable GUFO_NPU_PROFILE");
    host::SharePool pool(0, pools);
    auto device = gufo::npu::Device::Open();
    const char* requested = std::getenv("WHISPER_BENCH_ENCODER_PROJECTION");
    const bool use_q8 = requested && std::string_view(requested) == "q8";
#ifdef WHISPER_BENCH_WARM_CASCADE
    if (use_q8) throw std::runtime_error("cascade warm switch requires BFP projections");
    const auto bfp_design = bundle / "mm";
#else
    const auto bfp_design = use_q8 ? std::filesystem::path{} : gufo::npu::FindDesign("bfpgemm");
#endif
    if (requested && !use_q8 && std::string_view(requested) != "bfp")
      throw std::runtime_error("WHISPER_BENCH_ENCODER_PROJECTION must be bfp or q8");
#ifndef WHISPER_BENCH_WARM_CASCADE
    constexpr bool native_replay = false;
#endif
    const auto arena_bytes = native_replay ? 0 :
        kPackedBytesPerLayer * std::max(2u, layer_count) * (use_q8 ? 2 : 1);
    std::optional<gufo::npu::BfpGemm> gemm;
    std::optional<gufo::npu::Q8Gemm> q8;
    if (use_q8)
      q8.emplace(gufo::npu::Q8Gemm::Open(device, gufo::npu::FindDesign("q8gemm"), arena_bytes));
    else if (!native_replay)
      gemm.emplace(gufo::npu::BfpGemm::Open(device, bfp_design, arena_bytes));
    const auto project = [&](int id, const float* input, float* output) {
      if (q8) q8->Run(id, input, kRows, output);
      else gemm->Run(id, input, kRows, output);
    };
    std::vector<Layer> layers;
    layers.reserve(layer_count);
    for (unsigned i = 0; !native_replay && i < layer_count; ++i) {
      const auto path = i == 0 ? dir : dir / ("layer_" + std::to_string(i));
      const auto upload = [&](const char* name, int n, int k) {
        auto weights = Read(path, name, std::size_t(n) * k);
        return q8 ? whisper_bench::UploadQ8(*q8, n, k, weights) : gemm->Upload(n, k, weights);
      };
      layers.push_back({
          Read(path, "y.f32", kElements),
          Read(path, "ln1_w.f32", kDim), Read(path, "ln1_b.f32", kDim),
          Read(path, "ln2_w.f32", kDim), Read(path, "ln2_b.f32", kDim),
          Read(path, "qkv_b.f32", 3 * kDim), Read(path, "out_b.f32", kDim),
          Read(path, "up_b.f32", kHidden), Read(path, "down_b.f32", kDim),
          upload("qkv_w.f32", 3 * kDim, kDim), upload("out_w.f32", kDim, kDim),
          upload("up_w.f32", kHidden, kDim), upload("down_w.f32", kDim, kHidden)});
    }
    std::cout << std::fixed << std::setprecision(3)
              << "device=" << device.name() << " host_threads=" << host::Threads()
              << " pool_shares=" << pools << " layers=" << layer_count
              << " projections=" << (q8 ? "q8" : gemm ? "bfp" : "none")
              << " arena_allocated_bytes=" << arena_bytes;
    if (gemm) std::cout << " arena_used_bytes=" << gemm->arena_used();
    std::cout << '\n';

    std::vector<float> norm(kElements), qkvbuf(kQkvElements), attention(kElements),
        state(kElements), hidden(kHiddenElements), result(kElements);
    const host::KeyRange all_keys = [](std::size_t, std::size_t* begin, std::size_t* end) {
      *begin = 0; *end = kRows;
    };
    const host::AttentionArgs args{qkvbuf.data(), 3 * kDim,
        qkvbuf.data() + kDim, 3 * kDim, qkvbuf.data() + 2 * kDim, 3 * kDim,
        attention.data(), kDim, kRows, kHeads, kHeads, 64, 64, 1.0f / 8.0f};
    const auto cpu_attention = [&](Timing&) { host::Attention(args, all_keys); };
#ifdef WHISPER_BENCH_FUSED
    constexpr auto device_mode = "fused";
#elif defined(WHISPER_BENCH_WARM_CASCADE)
    const auto* device_mode = warm_context ? "cascade_warm" : "cascade_split";
#else
    constexpr auto device_mode = "cascade";
#endif
#ifdef WHISPER_BENCH_FUSED
    const whisper_bench::FusedAttentionPlan plan(argv[4]);
    whisper_bench::FusedAttention fused(plan);
    const auto fused_attention = [&](Timing& timing) {
      const auto t = fused.Run(qkvbuf.data(), attention.data());
      timing.fused_dispatch = t.run_ms;
      timing.fused_pack = t.pack_to_ms;
      timing.fused_unpack = t.from_unpack_ms;
    };
    const bool compare_device = true;
#else
#ifdef WHISPER_BENCH_WARM_CASCADE
    std::optional<gufo::npu::Program> native_program;
#endif
    std::optional<Cascade> cascade;
#ifdef WHISPER_BENCH_WARM_CASCADE
    if (native_replay) {
      native_program.emplace(gufo::npu::Program::Load(
          device, bundle / "attn" / whisper_turbo::CascadeEncoderAttention::Image));
      cascade.emplace(*native_program, bundle / "attn");
    } else {
      cascade.emplace(device, bundle / "attn");
    }
    std::optional<whisper_turbo::CascadeEncoderAttention> shared;
    auto& program = native_replay ? *native_program : gemm->program();
    gufo::npu::Instructions to_attn, to_mm;
    const auto reconfigure = [&](const gufo::npu::Instructions& instructions) {
      const auto start = Clock::now();
      program.Start(instructions, {}).Wait();
      return Millis(start);
    };
    if (warm_context || fixed_qkv) {
      to_attn = program.LoadInstructions(bundle / "switch/to_attn.txn");
      if (warm_context || mode == "roundtrip")
        to_mm = program.LoadInstructions(bundle / "switch/to_mm.txn");
    }
    if (projection_probe) {
      const auto& l = layers.front();
      host::LayerNormRows(x.data(), norm.data(), kRows, kDim, l.ln1w.data(), l.ln1b.data(), 1e-5f);
      project(l.qkv, norm.data(), qkvbuf.data());
      AddBias(qkvbuf.data(), l.qkvb.data(), 3 * kDim);
      cascade->Run(qkvbuf.data(), attention.data());
      project(l.out, attention.data(), result.data());
      const auto trial = [&](const char* name, int round, int position) {
        std::cerr << "projection_probe=" << name << " round=" << round << " position=" << position << '\n';
        const auto start = Clock::now();
        project(l.out, attention.data(), state.data());
        std::cout << "projection_probe=" << name << " round=" << round << " position=" << position
                  << " wall_ms=" << Millis(start) << '\n';
        if (state != result) throw std::runtime_error("fixed attention output projection changed");
      };
      for (int i = 0; i < iterations; ++i) {
        if (!(i % 2)) trial("continuous", i, 1);
        cascade->Run(qkvbuf.data(), hidden.data());
        trial("after_cascade", i, 1);
        trial("after_cascade", i, 2);
        if (!std::equal(attention.begin(), attention.end(), hidden.begin()))
          throw std::runtime_error("fixed cascade attention changed");
        if (i % 2) trial("continuous", i, 1);
      }
      return 0;
    }
    if (fixed_qkv) {
      // Same nonuniform input for all epochs, independent of any BFP dispatch.
      for (std::size_t row = 0; row < kRows; ++row) {
        std::copy_n(x.data() + row * kDim, kDim, qkvbuf.data() + row * 3 * kDim);
        std::copy_n(x.data() + ((row + 17) % kRows) * kDim, kDim, qkvbuf.data() + row * 3 * kDim + kDim);
        std::copy_n(x.data() + ((row + 31) % kRows) * kDim, kDim, qkvbuf.data() + row * 3 * kDim + 2 * kDim);
      }
      std::vector<float> expected(kElements);
      cascade->RunProfiled(qkvbuf.data(), expected.data());
      cascade->RunProfiled(qkvbuf.data(), attention.data());
      if (attention != expected)
        throw std::runtime_error("fixed QKV split reference is not repeatable");
      if (mode == "roundtrip") {
        reconfigure(to_attn);
        shared.emplace(program, bundle / "attn");
        reconfigure(to_mm);
      } else if (mode == "after-bfp") {
        // Run a real first-layer QKV projection, but never use it as attention input.
        project(layers.front().qkv, x.data(), hidden.data());
        if (!(gemm->TakeBusyMs() > 0.0))
          throw std::runtime_error("fixed QKV probe did not dispatch BFP");
      }
      reconfigure(to_attn);
      if (!native_replay && !shared) shared.emplace(program, bundle / "attn");
      auto& candidate = native_replay ? *cascade : *shared;
      bool identical = true;
      for (int i = 0; i < iterations; ++i) {
        candidate.RunProfiled(qkvbuf.data(), attention.data());
        std::size_t mismatches = 0;
        double error = 0.0, signal = 0.0;
        for (std::size_t j = 0; j < kElements; ++j) {
          mismatches += attention[j] != expected[j];
          const double ref = expected[j], diff = attention[j] - ref;
          error += diff * diff;
          signal += ref * ref;
        }
        std::cout << "fixed_qkv=" << mode << " run=" << i
                  << " different=" << mismatches << '/' << kElements
                  << " relative_l2=" << std::setprecision(8) << std::sqrt(error / signal) << '\n';
        identical &= mismatches == 0;
      }
      return identical ? 0 : 1;
    }
    if (warm_context) {
      reconfigure(to_attn);
      shared.emplace(program, bundle / "attn");
      reconfigure(to_mm);
    }
#else
    if (argc > 4) cascade.emplace(device, argv[4]);
#endif
    const bool compare_device = cascade.has_value();
    const auto fused_attention = [&](Timing& timing) {
#ifdef WHISPER_BENCH_WARM_CASCADE
      if (warm_context) timing.to_attn = reconfigure(to_attn);
      const auto t = (warm_context ? *shared : *cascade).RunProfiled(qkvbuf.data(), attention.data());
      if (warm_context) timing.to_mm = reconfigure(to_mm);
#else
      const auto t = cascade->RunProfiled(qkvbuf.data(), attention.data());
#endif
      timing.fused_dispatch = t.dispatch_ms;
      timing.fused_pack = t.pack_ms + t.sync_to_ms;
      timing.fused_unpack = t.unpack_ms + t.sync_from_ms;
      timing.sync_to = t.sync_to_ms;
      timing.sync_from = t.sync_from_ms;
    };
#endif

    std::vector<float> repeat_out(kSwitchStack ? kElements : 0);
    int stack_pass = 0;
    unsigned stack_layer = 0;
    const auto stage = [&](const char* name) {
      if constexpr (kSwitchStack)
        std::cerr << "stack_stage pass=" << stack_pass << " layer=" << stack_layer
                  << " stage=" << name << '\n';
    };
    const auto same_bits = [](float a, float b) {
      return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
    };
    const auto run_layer = [&](const Layer& layer, const float* input, auto run_attention) {
      Timing timing;
      if (gemm) (void)gemm->TakeBusyMs();
      const auto whole = Clock::now();
      auto section = Clock::now();
      const auto mark = [&](Phase phase) {
        timing.phase[phase] += Millis(section);
        section = Clock::now();
      };
      host::LayerNormRows(input, norm.data(), kRows, kDim, layer.ln1w.data(), layer.ln1b.data(), 1e-5f);
      mark(kNorm1);
      stage("qkv");
      project(layer.qkv, norm.data(), qkvbuf.data());
      AddBias(qkvbuf.data(), layer.qkvb.data(), 3 * kDim);
      mark(kQkv);
      stage("attention");
      run_attention(timing);
      mark(kAttention);
      const double qkv_busy = gemm ? gemm->TakeBusyMs() : 0;
      section = Clock::now();
      stage("out");
      project(layer.out, attention.data(), state.data());
      mark(kOut);
      if (gemm) timing.out_projection_busy = gemm->TakeBusyMs();
      if constexpr (kSwitchStack) {
        if (stack_pass != 0) {
          stage("out_repeat");
          project(layer.out, attention.data(), repeat_out.data());
          if (!std::equal(state.begin(), state.end(), repeat_out.begin(), same_bits))
            throw std::runtime_error("same-input O repeat changed at layer " + std::to_string(stack_layer));
          (void)gemm->TakeBusyMs();
          stage("out_exact");
        }
      }
      section = Clock::now();
      AddResidual(state.data(), layer.outb.data(), input);
      mark(kResidual);
      host::LayerNormRows(state.data(), norm.data(), kRows, kDim, layer.ln2w.data(), layer.ln2b.data(), 1e-5f);
      mark(kNorm2);
      stage("fc1");
      project(layer.up, norm.data(), hidden.data());
      mark(kFc1);
      host::ActivateRows(hidden.data(), kRows, kHidden, layer.upb.data(), host::Activation::kGeluErf);
      mark(kGelu);
      // The input skip has been consumed; result can now overwrite the prior layer's output.
      stage("fc2");
      project(layer.down, hidden.data(), result.data());
      AddResidual(result.data(), layer.downb.data(), state.data());
      mark(kFc2);
      timing.wall = Millis(whole);
      if (gemm) {
        timing.busy = qkv_busy + timing.out_projection_busy + gemm->TakeBusyMs();
        if (!(timing.busy > 0.0))
          throw std::runtime_error("NPU busy profiling reported no projection dispatch evidence");
      }
      return timing;
    };
    const bool complete_encoder = layer_count == kMaxLayers;
    const auto encoder_reference = complete_encoder ? Read(dir, "encoder.f32", kElements)
                                                    : std::vector<float>{};
    const auto encoder_norm_w = complete_encoder ? Read(dir, "encoder_norm_w.f32", kDim)
                                                 : std::vector<float>{};
    const auto encoder_norm_b = complete_encoder ? Read(dir, "encoder_norm_b.f32", kDim)
                                                 : std::vector<float>{};
    const auto verify_output = [&](const char* mode) {
      return complete_encoder
          ? Verify(mode, "output=encoder_norm", encoder_reference, norm)
          : Verify(mode, "layer=" + std::to_string(layer_count - 1), layers.back().reference, result);
    };
    std::cout << "setup_ms=" << Millis(setup) << '\n';
    std::vector<Timing> layer_pass(layer_count);
    bool verified = true;
#ifdef WHISPER_BENCH_WARM_CASCADE
    enum class Check { None, Capture, Compare };
    auto checked = Check::None;
    struct LayerOutput { std::vector<float> qkv, attended, result; };
    std::vector<LayerOutput> split_output(warm_context ? layer_count : 0);
#endif
    const auto pass = [&](auto run_attention, const char* verify_mode = nullptr, bool diagnostic_only = false) {
      const auto start = Clock::now();
      Timing total;
      const float* input = x.data();
      for (unsigned i = 0; i < layer_count; ++i) {
        if constexpr (kSwitchStack) stack_layer = i;
        const auto& layer = layers[i];
        const auto t = run_layer(layer, input, run_attention);
        layer_pass[i] = t;
#ifdef WHISPER_BENCH_WARM_CASCADE
        if (checked == Check::Capture) {
          split_output[i] = {qkvbuf, attention, result};
        } else if (checked == Check::Compare) {
          const auto& expected = split_output[i];
          const auto same = [&](const auto& actual, const auto& reference, const char* phase) {
            const auto difference = std::mismatch(actual.begin(), actual.end(), reference.begin());
            if (difference.first != actual.end())
              throw std::runtime_error("warm and split " + std::string(phase) + " differ at layer " +
                                       std::to_string(i) + ", element " +
                                       std::to_string(difference.first - actual.begin()) + " (" +
                                       std::to_string(*difference.first) + " vs " +
                                       std::to_string(*difference.second) + ")");
          };
          same(qkvbuf, expected.qkv, "QKV");
          same(attention, expected.attended, "attention");
          same(result, expected.result, "layer output");
        }
#endif
        total.busy += t.busy;
        total.fused_dispatch += t.fused_dispatch;
        total.fused_pack += t.fused_pack;
        total.fused_unpack += t.fused_unpack;
        total.sync_to += t.sync_to;
        total.sync_from += t.sync_from;
        total.to_attn += t.to_attn;
        total.to_mm += t.to_mm;
        total.out_projection_busy += t.out_projection_busy;
        for (std::size_t p = 0; p < kNames.size(); ++p) total.phase[p] += t.phase[p];
        if (verify_mode && !Verify(verify_mode, "layer=" + std::to_string(i), layer.reference, result) && !diagnostic_only)
          verified = false;
        input = result.data();
      }
      if (complete_encoder) {
        host::LayerNormRows(result.data(), norm.data(), kRows, kDim,
                            encoder_norm_w.data(), encoder_norm_b.data(), 1e-5f);
        if (verify_mode && !verify_output(verify_mode) && !diagnostic_only) verified = false;
      }
      total.wall = Millis(start);
      return total;
    };
    if constexpr (kSwitchStack) {
      if (!complete_encoder || !compare_device || !gemm)
        throw std::runtime_error("switch stack requires a complete full-row BFP + Cascade fixture");
      const auto traced_attention = [&](Timing& t) {
        fused_attention(t);
        std::cerr << "stack_attention pass=" << stack_pass << " layer=" << stack_layer
                  << " pack_ms=" << t.fused_pack - t.sync_to << " sync_to_ms=" << t.sync_to
                  << " start_wait_ms=" << t.fused_dispatch << " sync_from_ms=" << t.sync_from
                  << " unpack_ms=" << t.fused_unpack - t.sync_from << '\n';
      };
      // Pass 0 preserves the fixture stack operator order. Subsequent passes
      // insert a matched O replay, but only the original O drives the stack.
      pass(traced_attention, "split_fp32_diagnostic", true);
      const auto baseline = norm;
      for (stack_pass = 1; stack_pass <= iterations; ++stack_pass) {
        pass(traced_attention);
        const bool exact = std::equal(norm.begin(), norm.end(), baseline.begin(), same_bits);
        std::cout << "stack_check pass=" << stack_pass << " out_repeats=" << layer_count
                  << " final_bitwise_equal=" << exact << '\n';
        if (!exact) throw std::runtime_error("matched O replay changed the fixture stack output");
      }
      return 0;
    }
    pass(cpu_attention, "cpu");
#ifdef WHISPER_BENCH_FUSED
    fused.PoisonOutput();
    pass(fused_attention, device_mode);
    fused.VerifyWrites();
#else
    if (compare_device) {
#ifdef WHISPER_BENCH_WARM_CASCADE
      if (warm_context) {
        checked = Check::Capture;
        pass([&](Timing&) { cascade->Run(qkvbuf.data(), attention.data()); });
        checked = Check::Compare;
      }
#endif
      const auto timing = pass(fused_attention, device_mode, true);
#ifdef WHISPER_BENCH_WARM_CASCADE
      if (warm_context) {
        checked = Check::None;
        split_output.clear();
        std::cout << "all warm and split QKV, attention, and layer outputs identical\n";
      }
#endif
      if (!(timing.fused_dispatch > 0))
        throw std::runtime_error("cascade profile reported no attention dispatch");
    }
#endif
    if (!verified)
      throw std::runtime_error("at least one layer failed FP32 validation; timing skipped");
    PrintTiming("warmup_cpu_attention_stack", pass(cpu_attention), 1);
    Samples cpu_samples(layer_count, iterations);
    const auto record = [&](Samples& samples, auto run_attention) {
      const auto timing = pass(run_attention);
      samples.Add(timing, layer_pass);
    };
    if (compare_device) {
      Samples fused_samples(layer_count, iterations);
      pass(fused_attention);
      for (int i = 0; i < iterations; ++i) {
        if (i % 2 == 0) {
          record(cpu_samples, cpu_attention);
          record(fused_samples, fused_attention);
        } else {
          record(fused_samples, fused_attention);
          record(cpu_samples, cpu_attention);
        }
      }
      const bool last_cpu = iterations % 2 == 0;
      if (!verify_output(last_cpu ? "cpu" : device_mode) &&
          (last_cpu || std::string_view(device_mode) == "fused"))
        throw std::runtime_error("timed output failed FP32 validation");
      Report("cpu", cpu_samples);
      Report(device_mode, fused_samples);

#ifdef WHISPER_BENCH_WARM_CASCADE
      if (warm_context) return 0;  // For this control the split arm already measures hot dispatch.
#endif
      // Reuse the last-layer buffers and QKV, but stop dispatching GEMMs.
      // This is a scheduling comparison, not a direct switch measurement.
      if (last_cpu) pass(fused_attention);
      Timing hot;
      fused_attention(hot);
      std::vector<double> hot_dispatch;
      hot_dispatch.reserve(iterations);
      for (int i = 0; i < iterations; ++i) {
        fused_attention(hot);
        hot_dispatch.push_back(hot.fused_dispatch);
      }
      const auto hot_p50 = Percentile(hot_dispatch, 0.50);
      const auto hot_p95 = Percentile(hot_dispatch, 0.95);
      std::cout << device_mode << "_without_gemm_dispatch_wait_p50_ms=" << hot_p50
                << ' ' << device_mode << "_without_gemm_dispatch_wait_p95_ms=" << hot_p95 << '\n';
    } else {
      for (int i = 0; i < iterations; ++i) record(cpu_samples, cpu_attention);
      if (!verify_output("cpu"))
        throw std::runtime_error("timed output failed FP32 validation");
      Report("cpu", cpu_samples);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "encoder_block: " << e.what() << '\n';
    return 1;
  }
}
