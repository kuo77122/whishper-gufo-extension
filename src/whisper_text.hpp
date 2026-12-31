#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace whisper_turbo {

class Tokenizer {
 public:
  // Control IDs absent from vocab are read from a sibling added_tokens.json
  // (preferred) or tokenizer.json when available.
  Tokenizer(const std::filesystem::path& vocab,
            const std::filesystem::path& merges, std::size_t vocab_size);

  // Concatenates raw bytes before interpreting UTF-8: a character may span
  // multiple tokens. Added tokens (including timestamps) are omitted.
  [[nodiscard]] std::string Decode(std::span<const std::uint32_t> ids) const;

  // Encodes literal prompt text, with no automatic framing or interpreting
  // control-token spellings. Use TokenId to deliberately emit control IDs.
  [[nodiscard]] std::vector<std::uint32_t> Encode(std::string_view text) const;
  [[nodiscard]] std::optional<std::uint32_t> TokenId(std::string_view token) const;

  // A decoder-only draft consumes and proposes target token IDs, not text.
  [[nodiscard]] bool HasSameVocabulary(const Tokenizer& other) const { return ids_ == other.ids_; }
  [[nodiscard]] bool MatchesTokenizerJson(const std::filesystem::path& path) const;

 private:
  struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view text) const noexcept {
      return std::hash<std::string_view>{}(text);
    }
  };

  struct Merge {
    std::uint32_t rank;
    std::uint32_t id;
  };

  std::unordered_map<std::string, std::uint32_t, StringHash, std::equal_to<>> ids_;
  std::vector<std::string> decoded_;
  std::array<std::uint32_t, 256> byte_ids_;
  std::unordered_map<std::uint64_t, Merge> merges_;
};

}  // namespace whisper_turbo
