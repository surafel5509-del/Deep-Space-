// PROJECT LUMEN AI — core/tests/test_tokenizer.cpp
#include <filesystem>

#include "lumen/tokenizer.h"
#include "test_framework.h"

using namespace lumen;

namespace {
const char* kText =
    "the quick brown fox jumps over the lazy dog. "
    "the quick brown fox jumps over the lazy cat. "
    "pack my box with five dozen liquor jugs. "
    "how vexingly quick daft zebras jump!";
}

TEST(tokenizer_base_vocabulary_is_bytes) {
  ByteBpeTokenizer tok;
  CHECK(tok.vocab_size() == 256);
  // Every byte value must be representable, including invalid UTF-8.
  // Built with an explicit length: a const char* stops at the embedded \x00.
  // Escapes are separated: "\x00abc" would parse as one hex escape (0x0abc).
  std::vector<int> ids = tok.encode(std::string("\xff" "\x00" "abc", 5));
  CHECK(ids.size() == 5);
  CHECK(ids[0] == 0xFF);
  CHECK(ids[1] == 0x00);
}

TEST(tokenizer_round_trip_is_lossless) {
  ByteBpeTokenizer tok;
  tok.train(kText, 320);
  const std::vector<int> ids = tok.encode(kText);
  CHECK(tok.decode(ids) == std::string(kText));
}

TEST(tokenizer_training_reduces_token_count) {
  ByteBpeTokenizer tok;
  const size_t before = tok.encode(kText).size();
  const int merges = tok.train(kText, 340);
  CHECK(merges > 0);
  const size_t after = tok.encode(kText).size();
  CHECK(after < before);
  std::printf("      %zu bytes -> %zu tokens (%d merges)\n", before, after, merges);
}

TEST(tokenizer_learns_frequent_pair) {
  ByteBpeTokenizer tok;
  tok.train("aaaaaaaabbbbbbbb", 257);  // exactly one merge
  // "aa" is the most frequent adjacent pair, so it is merged first.
  const auto& m = tok.merges();
  CHECK(!m.empty());
  CHECK(m[0].first == 'a' && m[0].second == 'a');
  const auto ids = tok.encode("aaaa");
  CHECK(ids.size() == 2);  // "aa" + "aa"
}

TEST(tokenizer_save_load_roundtrip) {
  ByteBpeTokenizer tok;
  tok.train(kText, 300);
  const std::string path = "test_tokenizer_tmp.json";
  tok.save(path);
  ByteBpeTokenizer loaded;
  loaded.load(path);
  CHECK(loaded.vocab_size() == tok.vocab_size());
  CHECK(loaded.encode(kText) == tok.encode(kText));
  std::filesystem::remove(path);
}

TEST(tokenizer_handles_empty_and_whitespace) {
  ByteBpeTokenizer tok;
  tok.train(kText, 280);
  CHECK(tok.encode("").empty());
  const std::string ws = "   \n\t  ";
  CHECK(tok.decode(tok.encode(ws)) == ws);
}
