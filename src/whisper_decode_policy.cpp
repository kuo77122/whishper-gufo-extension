#include "whisper_decode_policy.hpp"

#include "whisper_decoder.hpp"
#include "whisper_text.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace whisper_turbo {
namespace {
std::uint32_t Control(const Tokenizer& tokenizer, std::string_view name, std::size_t vocab_size) {
  const auto id = tokenizer.TokenId(name);
  if (!id || *id >= vocab_size)
    throw std::runtime_error("missing Whisper control token " + std::string(name));
  return *id;
}

void LoadSuppression(const gufo::json::Value& config, const char* key,
                     std::vector<bool>& mask) {
  const auto* values = config.find(key);
  if (!values || !values->is_array())
    throw std::runtime_error(std::string("invalid Whisper generation config: ") + key);
  for (const auto& value : values->items()) {
    const auto id = value.as_size(mask.size());
    if (id >= mask.size())
      throw std::runtime_error(std::string("invalid Whisper token in ") + key);
    mask[id] = true;
  }
}
}  // namespace

DecodePolicy::DecodePolicy(const Tokenizer& tokenizer, const std::filesystem::path& path,
                           std::size_t vocab_size)
    : tokenizer_(tokenizer), start_(Control(tokenizer, "<|startoftranscript|>", vocab_size)),
      end_(Control(tokenizer, "<|endoftext|>", vocab_size)), transcribe_(Control(tokenizer, "<|transcribe|>", vocab_size)),
      no_times_(Control(tokenizer, "<|notimestamps|>", vocab_size)), previous_(Control(tokenizer, "<|startofprev|>", vocab_size)),
      first_time_(Control(tokenizer, "<|0.00|>", vocab_size)),
      suppress_(vocab_size), suppress_first_(vocab_size) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open " + path.string());
  const std::string data{std::istreambuf_iterator<char>(file), {}};
  const auto config = gufo::json::parse(data);
  if (config.member_size("max_length") != Decoder::kPositions ||
      config.member_size("eos_token_id") != end_ ||
      config.member_size("no_timestamps_token_id") != no_times_ || first_time_ + 1501 != vocab_size)
    throw std::runtime_error("generation config does not match Whisper vocabulary");
  LoadSuppression(config, "suppress_tokens", suppress_);
  LoadSuppression(config, "begin_suppress_tokens", suppress_first_);
  const auto* languages = config.find("lang_to_id");
  if (!languages || !languages->is_object() || languages->empty())
    throw std::runtime_error("Whisper generation config lacks language IDs");
  for (const auto& [name, value] : languages->members()) {
    if (!name.starts_with("<|") || !name.ends_with("|>") || name.size() <= 4 ||
        value.as_size(vocab_size) != Control(tokenizer, name, vocab_size))
      throw std::runtime_error("invalid language token in Whisper generation config");
    languages_.emplace_back(name.substr(2, name.size() - 4), static_cast<std::uint32_t>(value.as_size()));
  }
}

bool DecodePolicy::HasLanguage(std::string_view language) const {
  return std::ranges::find(languages_, language, &decltype(languages_)::value_type::first) != languages_.end();
}

DecodePolicy::Result DecodePolicy::Run(const Step& step, std::string_view language,
                                       std::string_view context, std::size_t max_tokens,
                                       std::size_t timed_frames, const std::function<bool()>& cancelled,
                                       const Speculation* speculation) const {
  Result result;
  auto selected = languages_.end();
  if (!language.empty()) {
    selected = std::ranges::find(languages_, language, &decltype(languages_)::value_type::first);
    if (selected == languages_.end()) throw std::invalid_argument("unsupported Whisper language");
  }
  const auto check = [&] {
    if (cancelled && cancelled()) throw std::runtime_error("Whisper transcription cancelled");
  };
  std::size_t used = 0;
  const auto prompt = tokenizer_.Encode(context);
  if (!prompt.empty()) {
    check();
    step(previous_);
    ++used;
    const auto tail = std::span(prompt).last(std::min(prompt.size(), std::size_t(223)));
    for (const auto token : tail) {
      check();
      step(token);
      ++used;
    }
  }
  check();
  auto logits = step(start_);
  if (selected == languages_.end()) {
    selected = std::ranges::max_element(languages_, [&](const auto& a, const auto& b) {
      return logits[a.second] < logits[b.second];
    });
    if (!std::isfinite(logits[selected->second]))
      throw std::runtime_error("non-finite Whisper language logits");
  }
  result.language = selected->first;
  for (const auto control : {selected->second, transcribe_}) {
    check();
    logits = step(control);
  }
  used += 3;
  if (!timed_frames) {
    check();
    logits = step(no_times_);
    ++used;
  }
  const auto count = std::min(max_tokens, std::size_t(Decoder::kPositions) - used);
  const auto max_time = first_time_ + static_cast<std::uint32_t>(std::min(timed_frames / 2, std::size_t(1500)));
  auto next_time = first_time_;
  std::size_t begin = 0, committed = 0;
  const auto choose = [&](std::span<const float> scores, std::size_t i, std::uint32_t time) {
    std::uint32_t id = 0;
    float best = -std::numeric_limits<float>::infinity();
    const auto last_time = i > 0 && result.tokens.back() >= first_time_;
    const auto after_close = last_time && i > 1 && result.tokens[i - 2] < first_time_;
    for (std::uint32_t candidate = i == 0 && timed_frames ? end_ + 1 : after_close ? end_ : 0;
         candidate <= end_; ++candidate) {
      if (suppress_[candidate] || (i == 0 && suppress_first_[candidate])) continue;
      const auto score = scores[candidate];
      if (!std::isfinite(score)) throw std::runtime_error("non-finite Whisper text logits");
      if (score > best) {
        id = candidate;
        best = score;
      }
    }
    if (timed_frames && (!last_time || after_close)) {
      const auto high = i == 0 ? std::min(max_time, first_time_ + 50) : max_time;
      if (time <= high) {
        auto stamp = time;
        for (auto candidate = time; candidate <= high; ++candidate) {
          if (!std::isfinite(scores[candidate])) throw std::runtime_error("non-finite Whisper time logits");
          if (scores[candidate] > scores[stamp]) stamp = candidate;
        }
        const float peak = scores[stamp];
        // logsumexp(time) and max(text) share the same softmax normalization.
        // Skip exponentials when the maximum alone already beats text.
        double mass = 0;
        if (peak <= best) {
          for (auto candidate = time; candidate <= high; ++candidate)
            mass += std::exp(double(scores[candidate]) - best);
        }
        if (peak > best || mass > 1.0) {
          id = stamp;
          best = peak;
        }
      }
    }
    if (!std::isfinite(best)) throw std::runtime_error("all Whisper tokens were suppressed");
    return id;
  };
  const auto commit = [&](std::uint32_t id) {
    const auto i = result.tokens.size();
    if (id == end_) {
      result.ended = true;
      return;
    }
    const auto last_time = i > 0 && result.tokens.back() >= first_time_;
    const auto after_close = last_time && i > 1 && result.tokens[i - 2] < first_time_;
    if (timed_frames && id >= first_time_) {
      const auto frame = std::size_t(id - first_time_) * 2;
      if (i == 0 || after_close) {
        begin = i;
        next_time = id + 1;
      } else {
        const auto start_frame = std::size_t(result.tokens[begin] - first_time_) * 2;
        auto text = tokenizer_.Decode(std::span(result.tokens).subspan(begin + 1));
        if (!text.empty()) result.segments.push_back({start_frame, frame, std::move(text)});
        committed = i + 1;
        next_time = id;
      }
    }
    result.tokens.push_back(id);
  };

  const bool enabled = speculation && (speculation->block == 2 || speculation->block == 4) &&
                       (speculation->model == DraftModel::kDistil
                            ? result.language == "en"
                            : !timed_frames && (result.language == "zh" || result.language == "ja"));
  bool prepared = false;
  std::uint32_t known = 0;
  bool has_known = false;
  while (result.tokens.size() < count && !result.ended) {
    check();
    const auto i = result.tokens.size();
    const auto id = has_known ? known : choose(logits, i, next_time);
    has_known = false;
    if (!enabled || id == end_ || count - i < speculation->block) {
      commit(id);
      if (!result.ended && result.tokens.size() < count) logits = step(id);
      continue;
    }

    if (!prepared) {
      speculation->prepare();
      if (!prompt.empty()) {
        check();
        speculation->draft_step(previous_);
        for (const auto token : std::span(prompt).last(std::min(prompt.size(), std::size_t(223)))) {
          check();
          speculation->draft_step(token);
        }
      }
      for (const auto token : {start_, selected->second, transcribe_}) {
        check();
        speculation->draft_step(token);
      }
      if (!timed_frames) {
        check();
        speculation->draft_step(no_times_);
      }
      prepared = true;
    }

    std::array<std::uint32_t, 4> proposal;
    const auto candidates = std::span(proposal).first(speculation->block);
    candidates.front() = id;
    auto draft_time = next_time;
    for (std::size_t n = 1; n < candidates.size(); ++n) {
      check();
      const auto previous = candidates[n - 1];
      if (previous == end_) {
        candidates[n] = end_;
        continue;
      }
      const auto index = result.tokens.size();
      const bool last = index > 0 && result.tokens.back() >= first_time_;
      const bool after = last && index > 1 && result.tokens[index - 2] < first_time_;
      if (timed_frames && previous >= first_time_)
        draft_time = index == 0 || after ? previous + 1 : previous;
      result.tokens.push_back(previous);
      const auto draft_logits = speculation->draft_step(previous);
      candidates[n] = choose(draft_logits, result.tokens.size(), draft_time);
    }
    result.tokens.resize(i);

    check();
    const auto verified = speculation->verify(candidates);
    ++result.speculative_batches;
    for (std::size_t n = 0; n < candidates.size(); ++n) {
      check();
      commit(candidates[n]);
      if (result.ended || result.tokens.size() == count) break;
      const auto row = verified.subspan(n * suppress_.size(), suppress_.size());
      known = choose(row, result.tokens.size(), next_time);
      has_known = true;
      if (n + 1 < candidates.size() && known != candidates[n + 1]) {
        speculation->rewind(used + result.tokens.size());
        break;
      }
      if (n + 1 == candidates.size() && known != end_ && count - result.tokens.size() >= candidates.size()) {
        // The next batch needs the draft to consume the last accepted token.
        speculation->draft_step(candidates[n]);
      }
    }
  }
  result.advance_frames = timed_frames;
  if (timed_frames && !result.ended && committed != 0 && result.tokens.size() > committed) {
    // An unfinished suffix can continue in the next window; retry it from
    // the last closed timestamp instead of publishing it twice.
    result.advance_frames = std::size_t(result.tokens[committed - 1] - first_time_) * 2;
    result.tokens.resize(committed);
  }
  result.text = tokenizer_.Decode(result.tokens);
  return result;
}
}  // namespace whisper_turbo
