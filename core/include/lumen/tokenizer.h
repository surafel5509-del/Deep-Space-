// PROJECT LUMEN AI — core/include/lumen/tokenizer.h
// Byte-level BPE tokenizer.
//
// Algorithm (Sennrich et al. 2016; GPT-2 variant):
//   1. The base vocabulary is the 256 byte values, so *any* input string is
//      representable and unknown-token errors are impossible.
//   2. The corpus is pre-split into chunks (letter runs, digit runs,
//      whitespace runs, single punctuation) and identical chunks are counted,
//      so training cost depends on the number of *unique* chunks, not the
//      corpus length. This is the key trick that makes BPE trainable on a
//      phone in seconds instead of minutes.
//   3. At each of (vocab_size - 256) rounds we merge the most frequent
//      adjacent symbol pair weighted by chunk frequency, then append the new
//      symbol to the vocabulary.
//   4. Encoding greedily applies merges in learned rank order.
#pragma once

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lumen/common.h"

namespace lumen {

class ByteBpeTokenizer {
 public:
  ByteBpeTokenizer();

  // Trains merges until the vocabulary reaches `vocab_size` or no pair occurs
  // more than once. Returns the number of merges learned.
  int train(const std::string& text, int vocab_size);

  std::vector<int> encode(const std::string& text) const;
  std::string decode(const std::vector<int>& ids) const;

  int vocab_size() const { return static_cast<int>(id_to_bytes_.size()); }
  int num_merges() const { return static_cast<int>(merges_.size()); }
  const std::vector<std::pair<int, int>>& merges() const { return merges_; }

  // Merge table as text: one "left right new_id" triple per line.
  std::string serialize_merges() const;
  void load_merges(const std::string& text);

  void save(const std::string& path) const;
  void load(const std::string& path);

  static std::vector<std::string> split_chunks(const std::string& text);

 private:
  std::vector<std::vector<std::uint8_t>> id_to_bytes_;
  std::vector<std::pair<int, int>> merges_;
  std::unordered_map<u64, int> pair_to_id_;  // (left << 32 | right) -> merged id
  int merge_rounds_ = 0;
};

}  // namespace lumen
