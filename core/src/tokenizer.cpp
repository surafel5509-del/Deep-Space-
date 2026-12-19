// PROJECT LUMEN AI — core/src/tokenizer.cpp
#include "lumen/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace lumen {
namespace {
inline u64 pair_key(int a, int b) { return (static_cast<u64>(static_cast<u32>(a)) << 32) | static_cast<u32>(b); }

bool is_space(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
bool is_alpha(unsigned char c) { return std::isalpha(c) != 0; }
bool is_digit(unsigned char c) { return std::isdigit(c) != 0; }
}  // namespace

ByteBpeTokenizer::ByteBpeTokenizer() {
  id_to_bytes_.resize(256);
  for (int i = 0; i < 256; ++i) id_to_bytes_[i] = {static_cast<std::uint8_t>(i)};
}

// Greedy, deterministic pre-tokenisation. Kept deliberately simple: it is a
// *pre*-tokenizer only, and the BPE merges do the real work.
std::vector<std::string> ByteBpeTokenizer::split_chunks(const std::string& text) {
  std::vector<std::string> out;
  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    size_t j = i + 1;
    if (is_alpha(c)) {
      while (j < n && is_alpha(static_cast<unsigned char>(text[j]))) ++j;
    } else if (is_digit(c)) {
      while (j < n && is_digit(static_cast<unsigned char>(text[j]))) ++j;
    } else if (is_space(c)) {
      while (j < n && is_space(static_cast<unsigned char>(text[j]))) ++j;
    }
    out.emplace_back(text.substr(i, j - i));
    i = j;
  }
  return out;
}

int ByteBpeTokenizer::train(const std::string& text, int target_vocab) {
  LUMEN_CHECK(target_vocab > 256, "vocab_size must exceed the 256 byte tokens");

  // Frequency table over unique chunks.
  std::unordered_map<std::string, int> freq;
  for (const std::string& chunk : split_chunks(text)) ++freq[chunk];

  struct Chunk {
    std::vector<int> syms;
    int count;
  };
  std::vector<Chunk> chunks;
  chunks.reserve(freq.size());
  for (const auto& kv : freq) {
    Chunk ch;
    ch.count = kv.second;
    ch.syms.reserve(kv.first.size());
    for (unsigned char c : kv.first) ch.syms.push_back(static_cast<int>(c));
    chunks.push_back(std::move(ch));
  }
  std::sort(chunks.begin(), chunks.end(),
            [](const Chunk& a, const Chunk& b) { return a.syms.size() > b.syms.size(); });

  int merges_done = 0;
  while (vocab_size() < target_vocab) {
    // Count adjacent pairs, weighted by chunk frequency.
    std::unordered_map<u64, i64> counts;
    for (const Chunk& ch : chunks)
      for (size_t k = 0; k + 1 < ch.syms.size(); ++k)
        counts[pair_key(ch.syms[k], ch.syms[k + 1])] += ch.count;

    int best_a = -1, best_b = -1;
    i64 best_count = 0;
    for (const auto& kv : counts) {
      if (kv.second > best_count ||
          (kv.second == best_count && best_count > 0 &&
           kv.first < pair_key(best_a, best_b))) {  // deterministic tie-break
        best_count = kv.second;
        best_a = static_cast<int>(kv.first >> 32);
        best_b = static_cast<int>(kv.first & 0xFFFFFFFFu);
      }
    }
    if (best_count < 2) break;  // stop early instead of creating singletons

    const int new_id = static_cast<int>(id_to_bytes_.size());
    std::vector<std::uint8_t> bytes = id_to_bytes_[best_a];
    bytes.insert(bytes.end(), id_to_bytes_[best_b].begin(), id_to_bytes_[best_b].end());
    id_to_bytes_.push_back(std::move(bytes));
    merges_.emplace_back(best_a, best_b);
    pair_to_id_[pair_key(best_a, best_b)] = new_id;
    ++merges_done;

    // Apply the merge inside every chunk so the next round sees merged symbols.
    for (Chunk& ch : chunks) {
      std::vector<int> merged;
      merged.reserve(ch.syms.size());
      for (size_t k = 0; k < ch.syms.size();) {
        if (k + 1 < ch.syms.size() && ch.syms[k] == best_a && ch.syms[k + 1] == best_b) {
          merged.push_back(new_id);
          k += 2;
        } else {
          merged.push_back(ch.syms[k]);
          ++k;
        }
      }
      ch.syms.swap(merged);
    }
  }
  merge_rounds_ = merges_done;
  return merges_done;
}

std::vector<int> ByteBpeTokenizer::encode(const std::string& text) const {
  std::vector<int> out;
  for (const std::string& chunk : split_chunks(text)) {
    std::vector<int> syms;
    syms.reserve(chunk.size());
    for (unsigned char c : chunk) syms.push_back(static_cast<int>(c));

    // Repeatedly apply the lowest-rank merge that is present. This is the
    // canonical greedy BPE encoder and is O(len * merges) worst case; for the
    // short chunks we produce (< 24 chars) that is far below one millisecond.
    bool changed = true;
    while (changed && syms.size() > 1) {
      changed = false;
      // Find the *rank* of the best available merge; the merge is then applied
      // to every occurrence in the chunk, so the position itself is not needed.
      int best_rank = -1;
      for (size_t k = 0; k + 1 < syms.size(); ++k) {
        auto it = pair_to_id_.find(pair_key(syms[k], syms[k + 1]));
        if (it == pair_to_id_.end()) continue;
        const int rank = it->second - 256;
        if (best_rank < 0 || rank < best_rank) best_rank = rank;
      }
      if (best_rank < 0) break;
      const int new_id = best_rank + 256;
      std::vector<int> merged;
      merged.reserve(syms.size());
      for (size_t k = 0; k < syms.size();) {
        if (k + 1 < syms.size() && pair_to_id_.find(pair_key(syms[k], syms[k + 1])) !=
                                       pair_to_id_.end() &&
            pair_to_id_.at(pair_key(syms[k], syms[k + 1])) == new_id) {
          merged.push_back(new_id);
          k += 2;
          changed = true;
        } else {
          merged.push_back(syms[k]);
          ++k;
        }
      }
      syms.swap(merged);
    }
    out.insert(out.end(), syms.begin(), syms.end());
  }
  return out;
}

std::string ByteBpeTokenizer::decode(const std::vector<int>& ids) const {
  std::string out;
  for (int id : ids) {
    LUMEN_CHECK(id >= 0 && id < vocab_size(), "token id out of range");
    const auto& bytes = id_to_bytes_[id];
    out.append(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  }
  return out;
}

std::string ByteBpeTokenizer::serialize_merges() const {
  std::ostringstream os;
  os << "lumen-bpe 1\n";
  for (size_t i = 0; i < merges_.size(); ++i)
    os << merges_[i].first << ' ' << merges_[i].second << ' ' << (256 + static_cast<int>(i)) << '\n';
  return os.str();
}

void ByteBpeTokenizer::load_merges(const std::string& text) {
  std::istringstream is(text);
  std::string header;
  std::getline(is, header);
  LUMEN_CHECK(header.rfind("lumen-bpe", 0) == 0, "not a LUMEN BPE merge file");
  id_to_bytes_.resize(256);
  for (int i = 0; i < 256; ++i) id_to_bytes_[i] = {static_cast<std::uint8_t>(i)};
  merges_.clear();
  pair_to_id_.clear();
  int a, b, id;
  while (is >> a >> b >> id) {
    LUMEN_CHECK(id == static_cast<int>(id_to_bytes_.size()), "non-sequential merge ids");
    std::vector<std::uint8_t> bytes = id_to_bytes_[a];
    bytes.insert(bytes.end(), id_to_bytes_[b].begin(), id_to_bytes_[b].end());
    id_to_bytes_.push_back(std::move(bytes));
    merges_.emplace_back(a, b);
    pair_to_id_[pair_key(a, b)] = id;
  }
  merge_rounds_ = static_cast<int>(merges_.size());
}

void ByteBpeTokenizer::save(const std::string& path) const {
  std::ofstream f(path, std::ios::binary);
  LUMEN_CHECK(f.good(), "cannot write tokenizer: " + path);
  const std::string s = serialize_merges();
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void ByteBpeTokenizer::load(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  LUMEN_CHECK(f.good(), "cannot read tokenizer: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  load_merges(ss.str());
}

}  // namespace lumen
