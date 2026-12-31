#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace whisper_turbo {
class Tokenizer;
enum class DraftModel { kDistil, kBase, kMultilingualV3 };

class DecodePolicy {
 public:
  struct Segment {
    std::size_t begin_frame, end_frame;
    std::string text;
  };
  struct Result {
    std::string language;
    std::string text;
    std::vector<std::uint32_t> tokens;
    std::vector<Segment> segments;
    std::size_t advance_frames = 0;
    std::size_t speculative_batches = 0;
    bool ended = false;
  };

  DecodePolicy(const Tokenizer& tokenizer, const std::filesystem::path& generation_config,
               std::size_t vocab_size);
  using Step = std::function<std::span<const float>(std::uint32_t)>;
  struct Speculation {
    DraftModel model;
    std::size_t block;
    std::function<void()> prepare;
    Step draft_step;
    std::function<std::span<const float>(std::span<const std::uint32_t>)> verify;
    std::function<void(std::size_t)> rewind;
  };
  bool HasLanguage(std::string_view language) const;
  // The caller prepares the decoder for each window. Segment times are in
  // 10 ms mel frames relative to this window; zero timed_frames is text-only.
  Result Run(const Step& step, std::string_view language, std::string_view context,
             std::size_t max_tokens, std::size_t timed_frames = 0,
             const std::function<bool()>& cancelled = {},
             const Speculation* speculation = nullptr) const;

 private:
  const Tokenizer& tokenizer_;
  std::uint32_t start_, end_, transcribe_, no_times_, previous_, first_time_;
  std::vector<bool> suppress_, suppress_first_;
  std::vector<std::pair<std::string, std::uint32_t>> languages_;
};
}  // namespace whisper_turbo
