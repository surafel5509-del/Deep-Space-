// PROJECT LUMEN AI — core/tests/test_kv_cache.cpp
// The KV cache is an optimisation, so the only thing that matters is that it
// computes the same function as the naive path. These tests pin that down
// numerically and then behaviourally (identical greedy output).
#include <cmath>

#include "lumen/layers.h"
#include "test_framework.h"

using namespace lumen;

namespace {
LumenLiteConfig cache_cfg() {
  LumenLiteConfig c;
  c.vocab_size = 37;
  c.d_model = 16;
  c.n_heads = 2;
  c.n_layers = 2;
  c.block_size = 12;
  c.dropout = 0.0f;
  return c;
}
}  // namespace

TEST(kv_cache_reproduces_full_sequence_logits) {
  Pcg32 rng(51, 1);
  LumenLiteModel model(cache_cfg(), rng);
  model.set_training(false);

  const std::vector<int> ids{5, 9, 2, 14, 33, 7};
  const Tensor full = model.forward_ids(ids, 1, static_cast<int>(ids.size()));

  KvCache cache;
  init_kv_cache(cache, model.cfg, model.cfg.block_size);
  Tensor last;
  for (size_t i = 0; i < ids.size(); ++i) last = model.forward_token(ids[i], static_cast<int>(i), cache);

  CHECK(cache.len == static_cast<int>(ids.size()));
  CHECK(last.rows() == 1 && last.cols() == model.cfg.vocab_size);
  double max_diff = 0.0;
  for (int v = 0; v < last.cols(); ++v)
    max_diff = std::max(max_diff, (double)std::fabs(last.at(0, v) - full.at((int)ids.size() - 1, v)));
  std::printf("      max |logit_cached - logit_full| = %.3e\n", max_diff);
  CHECK(max_diff < 1e-5);
}

TEST(kv_cache_greedy_matches_naive_generation) {
  Pcg32 rng(52, 1);
  LumenLiteModel model(cache_cfg(), rng);
  model.set_training(false);
  const std::vector<int> prompt{1, 4, 4, 9};

  Pcg32 r1(7, 3);
  const std::vector<int> naive = model.generate(prompt, 20, 0.0f, 0, r1);
  Pcg32 r2(7, 3);
  const std::vector<int> cached = model.generate_cached(prompt, 20, 0.0f, 0, r2);

  CHECK(naive.size() == cached.size());
  bool same = naive == cached;
  if (!same) {
    for (size_t i = 0; i < std::min(naive.size(), cached.size()); ++i)
      if (naive[i] != cached[i]) {
        std::printf("      first divergence at token %zu: naive %d vs cached %d\n", i, naive[i],
                    cached[i]);
        break;
      }
  }
  CHECK_MSG(same, "greedy decoding must be identical with and without the cache");
}

TEST(kv_cache_matches_naive_across_the_context_boundary) {
  // The cache is exact inside the context window; beyond it the engine falls
  // back to the re-indexing path (a learned-absolute-position model cannot be
  // slid). The output must still match the naive generator token for token,
  // including across that hand-over point.
  Pcg32 rng(53, 1);
  LumenLiteModel model(cache_cfg(), rng);
  model.set_training(false);

  const std::vector<int> prompt{2, 3, 5, 8};
  Pcg32 r1(11, 3);
  const std::vector<int> naive = model.generate(prompt, 30, 0.0f, 0, r1);  // crosses block=12
  Pcg32 r2(11, 3);
  const std::vector<int> cached = model.generate_cached(prompt, 30, 0.0f, 0, r2);
  CHECK(naive == cached);
}

TEST(kv_cache_rejects_positions_beyond_capacity) {
  Pcg32 rng(54, 1);
  LumenLiteModel model(cache_cfg(), rng);
  KvCache cache;
  init_kv_cache(cache, model.cfg, 4);
  model.forward_token(1, 0, cache);
  model.forward_token(2, 1, cache);
  bool threw = false;
  try {
    model.forward_token(3, 2, cache);  // cache.len is 2, so pos 2 is fine
    model.forward_token(4, 3, cache);
    model.forward_token(5, 4, cache);  // row 4 does not exist (capacity 4)
  } catch (const LumenError&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(kv_cache_reset_clears_length) {
  Pcg32 rng(55, 1);
  LumenLiteModel model(cache_cfg(), rng);
  KvCache cache;
  init_kv_cache(cache, model.cfg, 6);
  model.forward_token(1, 0, cache);
  model.forward_token(2, 1, cache);
  CHECK(cache.len == 2);
  cache.reset();
  CHECK(cache.len == 0);
  // Re-decoding from position 0 after a reset must be valid again.
  const Tensor l = model.forward_token(3, 0, cache);
  CHECK(l.finite());
}
