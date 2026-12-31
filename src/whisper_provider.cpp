#include <gufo/ext/asr.hpp>
#include <gufo/ext/audio.hpp>
#include <gufo/ext/generated/whisper_turbo_constants.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/registry.hpp>

#include "cascade_encoder_attention.hpp"
#ifdef WHISPER_LEGACY_XRT
#include "fused_attention_kernel.hpp"
#endif
#include "npu_encoder_attention.hpp"
#include "whisper_audio.hpp"
#include "whisper_decode_policy.hpp"
#include "whisper_decoder.hpp"
#include "whisper_encoder.hpp"
#include "whisper_text.hpp"
#include "whisper_weights.hpp"

#ifdef ENGINE_ENABLE_HIP
#include "whisper_hip_decoder.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

namespace whisper_turbo {
namespace {
namespace ext = gufo::ext;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
struct Model {
  const char* id;
  int mel_bins, decoder_layers, vocab_size;
  bool hip_only;
  int width = Encoder::kWidth;
  int encoder_layers = 32;
  bool taigi = false;
};
constexpr Model kTurbo{"whisper-large-v3-turbo", Encoder::kMelBins, 4, Decoder::kVocab, false};
constexpr Model kLargeV2{"whisper-large-v2", 80, 32, 51865, true};
constexpr Model kLargeV3{"whisper-large-v3", Encoder::kMelBins, 32, Decoder::kVocab, true};
constexpr Model kBreeze{"breeze-asr-26", 80, 32, 51865, true, Encoder::kWidth, 32, true};
constexpr auto kWeightsIndex = "model.safetensors.index.json";

#ifdef ENGINE_ENABLE_HIP
constexpr Model kDistilV2{"distil-large-v2", kLargeV2.mel_bins, 2, kLargeV2.vocab_size, true};
constexpr Model kDistilV3{"distil-large-v3", kLargeV3.mel_bins, 2, kLargeV3.vocab_size, true};
constexpr Model kBase{"whisper-base", kLargeV2.mel_bins, 6, kLargeV2.vocab_size, true, 512, 6};
#endif
constexpr std::uint32_t kRate = 16000;
constexpr std::uint64_t kMaxSeconds = 1800;
constexpr std::size_t kTailOverlapFrames = 500;  // 5 s at 100 mel frames/s.

double Ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <const Model& model>
bool Probe(std::string_view root) {
  try {
    const fs::path dir(root);
    if constexpr (model.taigi || &model == &kLargeV2) {
      if (fs::is_regular_file(dir / kWeightsIndex) != model.taigi) return false;
    }
    std::ifstream file(dir / "config.json", std::ios::binary);
    if (!file) return false;
    const std::string text{std::istreambuf_iterator<char>(file), {}};
    const auto config = gufo::json::parse(text);
    if constexpr (model.width == 512) {
      if (config.member_size("encoder_attention_heads") != 8 ||
          config.member_size("decoder_attention_heads") != 8 ||
          config.member_size("encoder_ffn_dim") != 2048 ||
          config.member_size("decoder_ffn_dim") != 2048)
        return false;
    }
    return config.member_str("model_type") == "whisper" &&
           config.member_size("vocab_size") == model.vocab_size &&
           config.member_size("num_mel_bins") == model.mel_bins &&
           config.member_size("d_model") == model.width &&
           config.member_size("encoder_layers") == model.encoder_layers &&
           config.member_size("decoder_layers") == model.decoder_layers;
  } catch (const std::exception&) {
    return false;
  }
}

template <const Model& model>
void CheckModel(const fs::path& root) {
  if (!Probe<model>(root.string()))
    throw std::runtime_error(std::string("this provider requires ") + model.id);
  for (const auto* name : {model.taigi ? kWeightsIndex : "model.safetensors",
                          "vocab.json", "merges.txt", "added_tokens.json", "generation_config.json"})
    if (!fs::is_regular_file(root / name)) throw std::runtime_error("missing " + (root / name).string());
}

template <const Model& model>
bool Resolve(std::string_view root, std::string* error) {
  try {
    CheckModel<model>(fs::path(root));
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

enum class EncoderAttention { kAmd, kCpu, kNative, kCascade };

class NpuStages {
 public:
  NpuStages(Weights& weights, const fs::path& designs, bool cpu_attention, bool cpu_decoder, bool hip_decoder,
            EncoderAttention mode, const fs::path& short_designs)
      : device(gufo::npu::Device::Open()),
#ifdef WHISPER_LEGACY_XRT
        amd_plan(mode == EncoderAttention::kAmd
                     ? std::optional<whisper_bench::FusedAttentionPlan>(
                           std::in_place, (designs / "encoder_attn.xclbin").string(), designs / "encoder_attn.elf")
                     : std::nullopt),
        amd(amd_plan ? std::make_unique<whisper_bench::FusedAttention>(*amd_plan) : nullptr),
#endif
        native(mode == EncoderAttention::kNative ? std::make_unique<NpuEncoderAttention>(device, designs) : nullptr),
        cascade(mode == EncoderAttention::kCascade ? std::make_unique<CascadeEncoderAttention>(device, designs) : nullptr),
        short_cascade(short_designs.empty() ? nullptr
                                             : std::make_unique<ShortCascadeEncoderAttention>(device, short_designs)),
        encoder(device, weights, [this](const float* qkv, float* out, int rows) {
          if (rows == Encoder::kShortFrames / 2) {
            if (!short_cascade) throw std::logic_error("short Whisper window requires its cascade design");
            short_cascade->Run(qkv, out);
          } else if (cascade) {
            cascade->Run(qkv, out);
          } else if (native) {
            native->Run(qkv, out);
#ifdef WHISPER_LEGACY_XRT
          } else if (amd) {
            amd->Run(qkv, out);
#endif
          } else {
            constexpr auto w = Encoder::kWidth;
            constexpr auto heads = NpuEncoderAttention::Heads;
            constexpr auto width = NpuEncoderAttention::HeadWidth;
            gufo::npu::host::Attention(
                {qkv, 3 * w, qkv + w, 3 * w, qkv + 2 * w, 3 * w, out, w, Encoder::kRows,
                 heads, heads, width, width, 0.125f},
                [](std::size_t, std::size_t* lo, std::size_t* hi) { *lo = 0; *hi = Encoder::kRows; });
          }
        }), decoder(device, weights, designs, cpu_attention, cpu_decoder, hip_decoder) {}

  bool UsesLegacyAttention() const {
#ifdef WHISPER_LEGACY_XRT
    return static_cast<bool>(amd);
#else
    return false;
#endif
  }

  gufo::npu::Device device;
#ifdef WHISPER_LEGACY_XRT
  std::optional<whisper_bench::FusedAttentionPlan> amd_plan;
  std::unique_ptr<whisper_bench::FusedAttention> amd;
#endif
  std::unique_ptr<NpuEncoderAttention> native;
  std::unique_ptr<CascadeEncoderAttention> cascade;
  std::unique_ptr<ShortCascadeEncoderAttention> short_cascade;
  Encoder encoder;
  Decoder decoder;
};

class Runner final : public ext::AsrRunner {
 public:
  Runner(const Model& model, const fs::path& root, const fs::path& npu, bool timestamps, bool cpu_attention,
         bool cpu_decoder, bool hip_decoder, bool pure_hip, EncoderAttention attention,
         const fs::path& short_designs, [[maybe_unused]] const fs::path& draft_model,
         [[maybe_unused]] std::size_t speculative_tokens, [[maybe_unused]] bool multilingual_draft)
      : model_(model), timestamps_(timestamps),
        weights_(root / (model.taigi ? kWeightsIndex : "model.safetensors")),
        tokenizer_(root / "vocab.json", root / "merges.txt", model.vocab_size),
        policy_(tokenizer_, root / "generation_config.json", model.vocab_size) {
#ifdef ENGINE_ENABLE_HIP
    if (pure_hip) {
      if (!draft_model.empty()) {
        if (&model == &kLargeV3) {
          if (!Probe<kDistilV3>(draft_model.string()))
            throw std::invalid_argument("whisper-large-v3 requires a compatible distil-large-v3 draft");
          draft_ = multilingual_draft ? DraftModel::kMultilingualV3 : DraftModel::kDistil;
        } else if (Probe<kBase>(draft_model.string())) {
          draft_ = DraftModel::kBase;
        } else if (Probe<kDistilV2>(draft_model.string())) {
          draft_ = DraftModel::kDistil;
        } else {
          throw std::invalid_argument("whisper-large-v2 requires multilingual whisper-base or distil-large-v2");
        }
        const bool same_tokens = multilingual_draft
            ? tokenizer_.MatchesTokenizerJson(draft_model / "tokenizer.json")
            : tokenizer_.HasSameVocabulary(
                  Tokenizer(draft_model / "vocab.json", draft_model / "merges.txt", model.vocab_size));
        if (!same_tokens)
          throw std::invalid_argument("Whisper draft and target must have identical token IDs");
      }
      hip_ = std::make_unique<HipDecoder>(weights_, model.mel_bins, model.decoder_layers, model.vocab_size);
      if (draft_) {
        hip_->EnableSpeculation(*draft_, draft_model / "model.safetensors", speculative_tokens);
        speculative_tokens_ = speculative_tokens;
      }
      return;
    }
#else
    if (pure_hip) throw std::invalid_argument("Whisper HIP inference requires a HIP-enabled Gufo build");
#endif
    npu_ = std::make_unique<NpuStages>(weights_, npu, cpu_attention, cpu_decoder, hip_decoder, attention, short_designs);
  }

  std::string ModelId() const override { return model_.id; }
  std::string BackendName() const override {
    if (!npu_) return "native-hip";
    if (npu_->decoder.UsesHip()) return "native-xdna2+hip";
    return npu_->decoder.UsesCpuAttention() ? "native-xdna2+cpu" : "native-xdna2";
  }
  std::size_t MaximumNewTokens() const override { return Decoder::kPositions - 4; }
  std::uint64_t MaximumAudioSeconds() const override { return kMaxSeconds; }

  bool Transcribe(const ext::TranscriptionRequest& request, const ext::CancellationCheck& is_cancelled,
                  ext::TranscriptionResult* result, std::string* error) override {
    const auto start = Clock::now();
    *result = {};
    const auto fail = [&](const char* message) {
      result->timings.total_ms = Ms(start);
      if (error) *error = message;
      return false;
    };
    const auto cancelled = [&] { return is_cancelled && is_cancelled(); };
    std::vector<float> pcm;
    auto samples = request.pcm16k;
    try {
      if (request.wav.empty() == samples.empty())
        throw std::invalid_argument("provide one nonempty audio source");
      if (!request.wav.empty()) {
        auto audio = gufo::core::DecodeAudio(request.wav,
            {.formats = gufo::core::AudioFormats::kAll, .max_seconds = kMaxSeconds, .downmix_mono = true},
            cancelled);
        pcm = audio.sample_rate == kRate ? std::move(audio.samples)
                                         : gufo::core::Resample(audio.samples, audio.sample_rate, kRate);
        samples = pcm;
      }
      if (samples.empty() || samples.size() > kMaxSeconds * kRate)
        throw std::invalid_argument("Whisper input length is outside the accepted range");
      result->audio_samples = samples.size();
      result->timings.decode_audio_ms = Ms(start);
    } catch (const std::exception& e) {
      result->invalid_audio = !cancelled();
      return fail(e.what());
    }

    try {
      const auto language = request.language.value_or("");
      if (model_.taigi && !language.empty() && language != "nan" && language != "zh")
        throw std::invalid_argument("breeze-asr-26 accepts Taigi (nan)");
      // Digital silence contains no speech to infer and can trigger a
      // spurious stock phrase in greedy decode. Do not threshold quiet audio.
      if (std::ranges::all_of(samples, [](float sample) { return sample == 0.0f; })) {
        if (cancelled()) return fail("Whisper transcription cancelled");
        if (!model_.taigi && !language.empty() && !policy_.HasLanguage(language)) {
          result->invalid_request = true;
          return fail("unsupported Whisper language");
        }
        result->language = model_.taigi ? "nan" : language;
        result->timings.total_ms = Ms(start);
        return true;
      }
      const auto queued = Clock::now();
      std::unique_lock lock(mutex_, std::defer_lock);
      while (!lock.try_lock_for(std::chrono::milliseconds(20))) {
        if (cancelled()) {
          result->timings.queue_ms = Ms(queued);
          return fail("Whisper transcription cancelled");
        }
      }
      result->timings.queue_ms = Ms(queued);
      if (cancelled()) return fail("Whisper transcription cancelled");
      const gufo::npu::host::SharePool pool(0, 1);
      auto phase = Clock::now();
      LogMel mel;
      try {
        mel = ComputeLogMel(samples, model_.mel_bins);
      } catch (const std::invalid_argument& e) {
        result->invalid_audio = true;
        return fail(e.what());
      }
      result->timings.feature_extraction_ms = Ms(phase);
      result->mel_frames = mel.frames;
      result->language = model_.taigi ? "nan" : language;
      // Do not change long-audio window boundaries or decode the tail with a second model shape.
      const bool short_window = npu_ && npu_->short_cascade && mel.frames <= Encoder::kShortFrames;
      const auto frames = short_window ? Encoder::kShortFrames : Encoder::kFrames;
      std::vector<float> window(std::size_t(frames) * model_.mel_bins);
      // Ordinary Whisper uses timestamps to place the next window. Breeze
      // does not emit reliable segment ends, so it uses fixed text-only windows.
      const bool timed_decode = !model_.taigi && (timestamps_ || mel.frames > Encoder::kFrames);
      bool used_speculation = false;
      std::optional<DecodePolicy::Speculation> speculation;
#ifdef ENGINE_ENABLE_HIP
      if (draft_) {
        speculation.emplace(DecodePolicy::Speculation{
            .model = *draft_,
            .block = speculative_tokens_,
            .prepare = [this, &window] { hip_->PrepareDraft(window); },
            .draft_step = [this](std::uint32_t token) { return hip_->DraftStep(token); },
            .verify = [this](std::span<const std::uint32_t> tokens) { return hip_->Verify(tokens); },
            .rewind = [this](std::size_t position) { hip_->Rewind(position); }});
      }
#endif
      const DecodePolicy::Step step = [this](std::uint32_t token) {
#ifdef ENGINE_ENABLE_HIP
        if (hip_) return hip_->Step(token);
#endif
        return npu_->decoder.Step(token);
      };
      for (std::size_t offset = 0; offset < mel.frames;) {
        if (cancelled()) return fail("Whisper transcription cancelled");
        const auto rows = std::min(mel.frames - offset, std::size_t(frames));
        const auto values = rows * model_.mel_bins;
        std::copy_n(mel.values.data() + offset * model_.mel_bins, values, window.data());
        std::fill(window.begin() + values, window.end(), 0.0f);
        phase = Clock::now();
        std::span<const float> encoded;
#ifdef ENGINE_ENABLE_HIP
        if (hip_) hip_->Encode(window);
        else
#endif
          encoded = npu_->encoder.Encode(window);
        result->timings.audio_encoder_ms += Ms(phase);
        phase = Clock::now();
#ifdef ENGINE_ENABLE_HIP
        if (hip_) hip_->PrepareResident();
        else
#endif
          npu_->decoder.Prepare(encoded);
        auto decoded = policy_.Run(step, model_.taigi ? std::string_view("zh") : result->language, request.context,
                                   request.max_new_tokens, timed_decode ? rows : 0, cancelled,
                                   speculation ? &*speculation : nullptr);
        used_speculation |= decoded.speculative_batches != 0;
        result->timings.text_decoder_ms += Ms(phase);
        if (!model_.taigi) result->language = decoded.language;
        if (!decoded.text.empty() && !result->text.empty() && decoded.text.front() != ' ' &&
            result->text.back() != ' ')
          result->text += ' ';
        result->text += decoded.text;
        result->generated_ids.insert(result->generated_ids.end(), decoded.tokens.begin(), decoded.tokens.end());
        if (timestamps_) {
          for (auto& segment : decoded.segments) {
            result->segments.push_back({
                .start = (offset + segment.begin_frame) / 100.0,
                .end = (offset + segment.end_frame) / 100.0,
                .text = std::move(segment.text), .speaker = std::nullopt});
          }
        }
        auto advance = timed_decode ? decoded.advance_frames : rows;
        const bool more = offset + rows < mel.frames;
        if (timed_decode && more && advance == rows &&
            (!decoded.segments.empty() || decoded.text.empty())) {
          // A fixed 30 s cut can hide the first words of speech still in
          // progress at the edge. Re-read the tail after the last emitted
          // native segment, never overlap a segment already emitted.
          const auto committed = decoded.segments.empty() ? 0 : decoded.segments.back().end_frame;
          advance = std::max(rows - kTailOverlapFrames, committed);
        }
        result->incomplete |= !decoded.ended && (advance == rows || !more);
        offset += advance;
        ++result->chunks;
        result->audio_tokens += frames / 2;
        if (request.on_text && !request.on_text(result->text)) return fail("Whisper transcription cancelled");
      }
      if (!result->segments.empty()) result->segment_timestamp_source = ext::TranscriptionTimestampSource::kNative;
      if (result->chunks) result->inference_provenance = Provenance(short_window, used_speculation);
      result->decoded = result->text;
      result->timings.total_ms = Ms(start);
      return true;
    } catch (const std::invalid_argument& e) {
      result->invalid_request = true;
      return fail(e.what());
    } catch (const std::exception& e) {
      return fail(e.what());
    }
  }

 private:
  ext::TranscriptionInferenceProvenance Provenance(bool short_window, [[maybe_unused]] bool speculative) const {
#ifdef ENGINE_ENABLE_HIP
    if (hip_) {
      const auto& name = hip_->DeviceName();
      return {.source = "whisper_turbo",
              .audio_encoder = {"hip-bf16-gemm+flash64", "gpu", name, true, false},
              .text_decoder = {speculative ? "hip-bf16-prefill+w8a32-speculative" : "hip-bf16-prefill+w8a32-decode",
                               "gpu", name, true, false}};
    }
#endif
    const auto device = npu_->device.name();
    const auto& decoder = npu_->decoder;
    return {.source = "whisper_turbo",
            .audio_encoder = {npu_->UsesLegacyAttention() ? "gufo-bfpgemm+xrt-attention"
                              : npu_->native ? "gufo-bfpgemm+native-aie-attention"
                              : short_window ? "gufo-bfpgemm+cascade-attention-750"
                              : npu_->cascade ? "gufo-bfpgemm+cascade-attention" : "gufo-bfpgemm+cpu-attention",
                              npu_->UsesLegacyAttention() || npu_->native || npu_->cascade ? "npu" : "npu+cpu",
                              device, true, false},
            .text_decoder = {decoder.UsesHip() ? "gufo-bfpgemm-prefill+hip-w8a32-decode"
                              : decoder.UsesCpuProjection() ? "gufo-bfpgemm-prefill+cpu-vnni-decode"
                              : decoder.UsesCpuAttention() ? "gufo-q8gemm+cpu-attention"
                              : decoder.UsesSharedContext() ? "gufo-q8gemm+aie-attention-shared"
                                                            : "gufo-q8gemm+aie-attention",
                             decoder.UsesHip() ? "npu+gpu" : decoder.UsesCpuAttention() ? "npu+cpu" : "npu",
                             decoder.UsesHip() ? device + " + " + decoder.HipDeviceName() : device, true, false}};
  }

  const Model& model_;
  bool timestamps_;
  std::timed_mutex mutex_;
  Weights weights_;
  Tokenizer tokenizer_;
  DecodePolicy policy_;
  std::unique_ptr<NpuStages> npu_;
#ifdef ENGINE_ENABLE_HIP
  std::unique_ptr<HipDecoder> hip_;
  std::optional<DraftModel> draft_;
  std::size_t speculative_tokens_ = 0;
#endif
};

template <const Model& model>
std::unique_ptr<ext::AsrRunner> Create(const ext::AsrRunnerOptions& options, std::string* error) {
  try {
    const fs::path root(options.model_root);
    CheckModel<model>(root);
    if (!options.projector_path.empty()) throw std::invalid_argument("Whisper does not take --mmproj");
    const auto* override_dir = ext::FindOption<std::string>(options.provider_options, "--whisper-npu-designs");
    const fs::path dir = override_dir ? fs::path(*override_dir) : root / "npu";
    const auto* cpu = ext::FindOption<bool>(options.provider_options, "--whisper-cpu-attention");
    const auto* cpu_decoder_option = ext::FindOption<bool>(options.provider_options, "--whisper-cpu-decoder");
    const bool cpu_decoder = cpu_decoder_option && *cpu_decoder_option;
    const bool cpu_attention = cpu_decoder || (cpu && *cpu);
    const auto* hip_option = ext::FindOption<bool>(options.provider_options, "--whisper-hip-decoder");
    const bool hip_decoder = hip_option && *hip_option;
    const auto* pure_hip_option = ext::FindOption<bool>(options.provider_options, "--whisper-hip");
    const bool pure_hip = pure_hip_option && *pure_hip_option;
    if (model.hip_only && !pure_hip)
      throw std::invalid_argument(std::string(model.id) + " requires --whisper-hip");
    const auto* draft = ext::FindOption<std::string>(options.provider_options, "--whisper-draft-model");
    const auto* block = ext::FindOption<std::int64_t>(options.provider_options, "--whisper-speculative-tokens");
    const auto* multilingual = ext::FindOption<bool>(options.provider_options, "--whisper-multilingual-draft");
    if (multilingual && *multilingual && (&model != &kLargeV3 || !draft))
      throw std::invalid_argument("--whisper-multilingual-draft requires large-v3 and --whisper-draft-model");
    if (draft && ((&model != &kLargeV2 && &model != &kLargeV3) || !pure_hip || draft->empty()))
      throw std::invalid_argument("--whisper-draft-model requires a draft directory and large-v2 or large-v3 on HIP");
    if (block && !draft)
      throw std::invalid_argument("--whisper-speculative-tokens requires --whisper-draft-model");
    if (block && *block != 2 && *block != 4)
      throw std::invalid_argument("--whisper-speculative-tokens must be 2 or 4");
    const auto* encoder_option = ext::FindOption<std::string>(options.provider_options, "--whisper-encoder-attention");
    const auto* short_option =
        ext::FindOption<std::string>(options.provider_options, "--whisper-cascade-short-designs");
    if (pure_hip && (hip_decoder || cpu_attention || override_dir || encoder_option || short_option))
      throw std::invalid_argument("--whisper-hip cannot be combined with Whisper NPU or CPU options; remove them or omit --whisper-hip");
    if (hip_decoder && cpu_attention)
      throw std::invalid_argument("--whisper-hip-decoder cannot be combined with the Whisper CPU options");
    auto attention = EncoderAttention::kAmd;
    if (encoder_option) {
      if (!cpu_decoder || hip_decoder)
        throw std::invalid_argument("--whisper-encoder-attention requires --whisper-cpu-decoder");
      if (*encoder_option == "native") attention = EncoderAttention::kNative;
      else if (*encoder_option == "cascade") attention = EncoderAttention::kCascade;
      else if (*encoder_option == "cpu") attention = EncoderAttention::kCpu;
      else if (*encoder_option != "amd")
        throw std::invalid_argument("--whisper-encoder-attention must be amd, cpu, native or cascade");
    }
    fs::path short_designs;
    if (short_option) {
      if (attention != EncoderAttention::kCascade)
        throw std::invalid_argument("--whisper-cascade-short-designs requires cascade attention and --whisper-cpu-decoder");
      short_designs = *short_option;
      for (const auto* asset : {ShortCascadeEncoderAttention::Image, ShortCascadeEncoderAttention::Schedule})
        if (short_designs.empty() || !fs::is_regular_file(short_designs / asset))
          throw std::runtime_error("missing short-window NPU asset " + (short_designs / asset).string());
    }
#ifndef ENGINE_ENABLE_HIP
    if (hip_decoder || pure_hip)
      throw std::invalid_argument("Whisper HIP inference requires a HIP-enabled Gufo build");
#endif
    const auto require = [&](const fs::path& path) {
      if (!fs::is_regular_file(dir / path))
        throw std::runtime_error("missing NPU asset " + (dir / path).string());
    };
    if (!pure_hip) {
      if (attention == EncoderAttention::kAmd) {
#ifdef WHISPER_LEGACY_XRT
        require("encoder_attn.xclbin");
        require("encoder_attn.elf");
#else
        throw std::invalid_argument(
            "legacy AMD attention requires a source build with XRT; use "
            "--whisper-cpu-decoder --whisper-encoder-attention cascade, or --whisper-hip");
#endif
      } else if (attention == EncoderAttention::kNative) {
        require(NpuEncoderAttention::Image);
        require(NpuEncoderAttention::Schedule);
      } else if (attention == EncoderAttention::kCascade) {
        require(CascadeEncoderAttention::Image);
        require(CascadeEncoderAttention::Schedule);
      }
    }
    if (!pure_hip && !cpu_attention && !hip_decoder) {
      const bool shared = fs::is_regular_file(dir / "decoder_shared.xclbin");
      if (shared) {
        require("decoder_shared_dispatch.so");
      } else if (!fs::is_regular_file(dir / "decoder_attention_bf16x2.xclbin") &&
                 !fs::is_regular_file(dir / "decoder_attention_header.xclbin")) {
        require("decoder_attention.xclbin");
      }
      require("self_attention.insts");
      require("cross_attention.insts");
      for (int i = 2; i <= 28; ++i)
        require("self_attention_" + std::to_string(i) + ".insts");
    }
    const auto* timestamps = ext::FindOption<bool>(options.provider_options, "--whisper-timestamps");
    if (model.taigi && timestamps && *timestamps)
      throw std::invalid_argument("breeze-asr-26 supports text-only transcription");
    return std::make_unique<Runner>(model, root, dir, timestamps && *timestamps, cpu_attention, cpu_decoder,
                                    hip_decoder, pure_hip, attention, short_designs,
                                    draft ? fs::path(*draft) : fs::path{},
                                    block ? static_cast<std::size_t>(*block) : 4, multilingual && *multilingual);
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return nullptr;
  }
}
}  // namespace
}  // namespace whisper_turbo

namespace {
template <const whisper_turbo::Model& model>
void RegisterAsr(gufo::ext::Registry& registry) {
  registry.AddAsrProvider({.id = model.id, .probe = &whisper_turbo::Probe<model>,
                           .resolve = &whisper_turbo::Resolve<model>,
                           .create_with_options = &whisper_turbo::Create<model>});
}
}  // namespace

void whisper_turbo_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_whisper_turbo::kProvider_whisper_large_v3_turbo);
  RegisterAsr<whisper_turbo::kTurbo>(registry);
}

void whisper_large_v2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_whisper_turbo::kProvider_whisper_large_v2);
  RegisterAsr<whisper_turbo::kLargeV2>(registry);
}

void whisper_large_v3_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_whisper_turbo::kProvider_whisper_large_v3);
  RegisterAsr<whisper_turbo::kLargeV3>(registry);
}

void breeze_asr_26_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_whisper_turbo::kProvider_breeze_asr_26);
  RegisterAsr<whisper_turbo::kBreeze>(registry);
}

void whisper_turbo_register(gufo::ext::Registry&) {}
