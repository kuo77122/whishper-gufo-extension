#include "whisper_audio.hpp"
#include "whisper_decode_policy.hpp"
#include "whisper_text.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>

namespace {
using whisper_turbo::ComputeLogMel;
using whisper_turbo::DecodePolicy;
using whisper_turbo::DraftModel;
using whisper_turbo::Tokenizer;

void Require(bool good, std::string_view message) {
  if (!good) throw std::runtime_error(std::string(message));
}

template <typename Error, typename Function>
void Rejects(Function&& call, std::string_view message) {
  try {
    call();
  } catch (const Error& error) {
    Require(std::string_view(error.what()).find(message) != std::string_view::npos, error.what());
    return;
  }
  throw std::runtime_error("expected rejection: " + std::string(message));
}

void Audio() {
  std::array<float, 160> short_clip{};
  const auto subframe = ComputeLogMel(std::span(short_clip).first(159), 128);
  Require(subframe.frames == 0 && subframe.values.empty(), "a partial hop emitted a frame");
  const auto silent = ComputeLogMel(short_clip, 128);
  Require(silent.frames == 1 && silent.values.size() == 128 &&
              std::ranges::all_of(silent.values, [](float x) { return x == -1.5f; }),
          "silence did not produce one floor-valued mel frame");
  for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity()}) {
    short_clip.back() = bad;
    Rejects<std::invalid_argument>([&] { ComputeLogMel(short_clip, 128); }, "finite samples");
  }

  std::vector<float> tone(160 * 97 + 31);
  for (std::size_t i = 0; i < tone.size(); ++i)
    tone[i] = static_cast<float>(0.5 * std::sin(2 * std::numbers::pi * (i % 16) / 16));
  for (const int count : {80, 128}) {
    const auto mel = ComputeLogMel(tone, count);
    Require(mel.frames == 97 && mel.values.size() == 97 * count, "tail padding leaked into mel output");
    for (auto frame : {2, 32, 64, 90}) {
      const auto bands = std::span(mel.values).subspan(frame * count, count);
      const auto peak = std::ranges::max_element(bands);
      const auto expected = (count + 1) * 15 / 45 - 1;
      Require(std::abs((peak - bands.begin()) - expected) <= 2 && *peak - bands.back() > 1.5f,
              "a 1 kHz tone did not concentrate around the 1 kHz mel filters");
    }
  }
}

constexpr std::uint32_t kEnd = 50257, kJa = 50266, kTranscribe = 50360,
                        kNoTime = 50364, kTime = 50365;
constexpr std::uint32_t kHi = 256, kVocab = 51866;

// Supply logits at the model boundary so the real policy and tokenizer run
// deterministically without a checkpoint or accelerator.
struct Script {
  std::vector<float> logits = std::vector<float>(kVocab, -100.0f);
  std::vector<std::vector<std::pair<std::uint32_t, float>>> rows;
  std::size_t index = 0;
  std::uint32_t trigger;
  bool decoding = false;

  std::span<const float> operator()(std::uint32_t token) {
    std::ranges::fill(logits, -100.0f);
    decoding = decoding || token == trigger;
    if (!decoding) {
      logits[kJa] = 15.0f;
    } else if (index < rows.size()) {
      for (auto [id, value] : rows[index++]) logits[id] = value;
    } else {
      logits[kEnd] = 15.0f;
    }
    return logits;
  }
};

void Text(const Tokenizer& tokenizer) {
  constexpr std::array<std::uint32_t, 6> ids{kJa, kHi, 0xe7, 0x8c, 0xab, kTime};
  Require(tokenizer.Decode(ids) == "hi猫", "split UTF-8 or control tokens leaked into decoded text");
  Require(tokenizer.Encode("hi猫") == std::vector<std::uint32_t>{kHi, 0xe7, 0x8c, 0xab},
          "literal text lost its BPE merge or split UTF-8 bytes");
  Require(tokenizer.Decode(tokenizer.Encode("<|ja|>")) == "<|ja|>",
          "user prompt text was interpreted as a control token");
}

// Cache-aware model: each row predicts the next token after the current input.
struct SpecScript {
  std::size_t vocab, prefix;
  std::vector<std::uint32_t> sequence, target, draft;
  std::vector<std::pair<std::size_t, std::uint32_t>> mistakes;
  std::vector<float> logits, verified;
  std::vector<std::size_t> rewinds;
  bool prepared = false;

  std::span<const float> Row(std::size_t position, bool is_draft) {
    logits.assign(vocab, -100.0f);
    auto token = position < prefix ? kJa :
        position - prefix < sequence.size() ? sequence[position - prefix] : kEnd;
    if (is_draft && position >= prefix) {
      for (auto [index, wrong] : mistakes)
        if (index == position - prefix) token = wrong;
    }
    logits[token] = 15.0f;
    return logits;
  }
  std::span<const float> Target(std::uint32_t token) {
    target.push_back(token);
    return Row(target.size(), false);
  }
  std::span<const float> Draft(std::uint32_t token) {
    draft.push_back(token);
    return Row(draft.size(), true);
  }
  std::span<const float> Verify(std::span<const std::uint32_t> tokens) {
    verified.clear();
    for (const auto token : tokens) {
      const auto row = Target(token);
      verified.insert(verified.end(), row.begin(), row.end());
    }
    return verified;
  }
  void Rewind(std::size_t position) {
    Require(position <= target.size() && position <= draft.size(), "rewind exceeds cache");
    target.resize(position);
    draft.resize(position);
    Require(target == draft, "draft and target caches diverged after rewind");
    rewinds.push_back(position);
  }
};

void Speculative(const DecodePolicy& policy, std::uint32_t vocab) {
  const auto first_time = kTime - (kVocab - vocab);
  const auto compare = [&](std::vector<std::uint32_t> sequence, std::size_t timed_frames,
                           std::vector<std::pair<std::size_t, std::uint32_t>> mistakes,
                           std::size_t block, std::size_t limit, std::string_view language,
                           bool expect_rewind, DraftModel draft = DraftModel::kDistil,
                           bool expect_speculation = true) {
    const auto prefix = timed_frames ? std::size_t(5) : std::size_t(6);
    SpecScript baseline{.vocab = vocab, .prefix = prefix, .sequence = sequence};
    const auto expected = policy.Run([&](auto token) { return baseline.Target(token); },
                                     language, "hi", limit, timed_frames);
    SpecScript model{.vocab = vocab, .prefix = prefix, .sequence = sequence, .mistakes = mistakes};
    const DecodePolicy::Speculation spec{
        draft, block, [&] { model.prepared = true; },
        [&](auto token) { return model.Draft(token); },
        [&](auto tokens) { return model.Verify(tokens); },
        [&](auto position) { model.Rewind(position); }};
    const auto actual = policy.Run([&](auto token) { return model.Target(token); },
                                   language, "hi", limit, timed_frames, {}, &spec);
    Require(actual.tokens == expected.tokens && actual.text == expected.text &&
                actual.language == expected.language && actual.ended == expected.ended &&
                actual.advance_frames == expected.advance_frames &&
                actual.segments.size() == expected.segments.size(),
            "speculation changed greedy output");
    for (std::size_t i = 0; i < actual.segments.size(); ++i)
      Require(actual.segments[i].begin_frame == expected.segments[i].begin_frame &&
                  actual.segments[i].end_frame == expected.segments[i].end_frame &&
                  actual.segments[i].text == expected.segments[i].text,
              "speculation changed timed segments");
    if (expect_speculation) {
      Require(model.prepared && actual.speculative_batches > 0, "speculation did not run");
      Require(!expect_rewind || !model.rewinds.empty(), "draft rejection did not rewind");
    } else {
      Require(!model.prepared && actual.speculative_batches == 0 && model.rewinds.empty(),
              "ineligible decode prepared or used the draft");
    }
  };
  compare({kHi, kHi, kHi, kHi, kHi, kEnd}, 0, {{1, 'x'}, {3, kEnd}}, 4, 12, "en", true);
  compare({kHi, kHi, kHi, kHi, kHi, kEnd}, 0, {}, 2, 5, "en", false);
  compare({first_time + 3, kHi, first_time + 6, first_time + 6, kHi, kEnd},
          120, {{2, kHi}}, 4, 12, "en", true);
  compare({kHi, kHi, kEnd}, 0, {{1, 'x'}}, 4, 8, "ja", false, DraftModel::kDistil, false);

  if (vocab == kVocab) {
    const std::vector<std::uint32_t> plain{kHi, kHi, kHi, kHi, kEnd};
    compare(plain, 0, {{1, 'x'}}, 4, 8, "", true, DraftModel::kMultilingualV3);
    compare(plain, 0, {{1, 'x'}}, 2, 8, "zh", true, DraftModel::kMultilingualV3);
    compare(plain, 0, {}, 4, 8, "en", false, DraftModel::kMultilingualV3, false);
    compare({first_time + 3, kHi, first_time + 6, kEnd}, 120, {}, 4, 8, "ja",
            false, DraftModel::kMultilingualV3, false);
  } else {
    const std::vector<std::uint32_t> plain{kHi, kHi, kHi, kHi, kEnd};
    compare(plain, 0, {{1, 'x'}}, 4, 8, "", true, DraftModel::kBase);  // Detects Japanese.
    compare(plain, 0, {{1, 'x'}}, 2, 8, "zh", true, DraftModel::kBase);
    compare(plain, 0, {}, 4, 8, "en", false, DraftModel::kBase, false);
    compare(plain, 0, {}, 4, 1, "zh", false, DraftModel::kBase, false);
    compare({first_time + 3, kHi, first_time + 6, kEnd}, 120, {}, 4, 8, "ja",
            false, DraftModel::kBase, false);
  }
}

void Decode(const DecodePolicy& policy, std::uint32_t vocab) {
  const auto shift = kVocab - vocab;
  const auto first_time = kTime - shift;
  const auto EmptyLogits = [vocab] { return std::vector<float>(vocab, -100.0f); };
  Script plain{.logits = EmptyLogits(), .rows = {{{'!', 20}, {first_time, 19}, {kHi, 15}}},
               .trigger = kNoTime - shift};
  const auto text = policy.Run(std::ref(plain), "", "", 3);
  Require(text.language == "ja" && text.text == "hi" && text.segments.empty() && text.ended,
          "text-only decode lost language detection, first-token suppression, or EOS handling");

  Script timed{.logits = EmptyLogits(),
               .rows = {{{first_time + 51, 25}, {first_time + 3, 15}}, {{kHi, 15}},
                        {{first_time + 70, 25}, {first_time + 2, 20}, {first_time + 6, 15}},
                        {{first_time + 6, 15}}, {{'x', 15}}}, .trigger = kTranscribe - shift};
  const auto truncated = policy.Run(std::ref(timed), "en", "", 5, 120);
  Require(!truncated.ended && truncated.advance_frames == 12 && truncated.text == "hi",
          "unfinished text was published or the next window would skip the suffix");
  Require(truncated.segments.size() == 1 && truncated.segments[0].begin_frame == 6 &&
              truncated.segments[0].end_frame == 12 && truncated.segments[0].text == "hi",
          "timestamp cap, monotonicity, or segment text regressed");

  Rejects<std::invalid_argument>([&] { policy.Run(std::ref(plain), "unsupported", "", 3); },
                                 "unsupported Whisper language");
  Rejects<std::runtime_error>([&] { policy.Run(std::ref(plain), "en", "", 3, 0, [] { return true; }); },
                              "transcription cancelled");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const std::filesystem::path fixture = argv[1];
    Audio();
    std::cout << "PASS: audio framing, silence, non-finite input, and tone\n";
    const Tokenizer tokenizer(fixture / "vocab.json", fixture / "merges.txt", kVocab);
    Text(tokenizer);
    Require(tokenizer.MatchesTokenizerJson(fixture / "tokenizer.json"), "matching draft vocabulary was rejected");
    Require(!tokenizer.MatchesTokenizerJson(fixture / "wrong-tokenizer.json"), "different draft token ID was accepted");
    std::cout << "PASS: byte-level BPE, UTF-8, and literal controls\n";
    Decode(DecodePolicy(tokenizer, fixture / "generation_config.json", kVocab), kVocab);
    Speculative(DecodePolicy(tokenizer, fixture / "generation_config.json", kVocab), kVocab);
    Rejects<std::runtime_error>([&] { DecodePolicy invalid(tokenizer, fixture / "bad_config.json", kVocab); },
                                "invalid language token");
    const auto v2 = fixture / "v2";
    const Tokenizer large_v2(v2 / "vocab.json", v2 / "merges.txt", kVocab - 1);
    Decode(DecodePolicy(large_v2, v2 / "generation_config.json", kVocab - 1), kVocab - 1);
    Speculative(DecodePolicy(large_v2, v2 / "generation_config.json", kVocab - 1), kVocab - 1);
    Rejects<std::runtime_error>(
        [&] { DecodePolicy invalid(large_v2, v2 / "generation_config.json", kVocab); }, "generation config");
    std::cout << "PASS: decode, timestamp bounds, unfinished suffix, and validation\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
