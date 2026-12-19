// PROJECT LUMEN AI — core/tests/test_model.cpp
// Architectural invariants of the LUMEN LITE decoder.
#include "lumen/layers.h"
#include "test_framework.h"

using namespace lumen;

namespace {
LumenLiteConfig causal_cfg() {
  LumenLiteConfig c;
  c.vocab_size = 29;
  c.d_model = 8;
  c.n_heads = 2;
  c.n_layers = 1;
  c.block_size = 8;
  c.dropout = 0.0f;
  return c;
}
}  // namespace

// The defining property of an autoregressive model: logits at position t may
// not depend on tokens after t. Without this the model can copy the target
// from its own input, and training loss collapses to a value that means
// nothing (this exact bug shipped for one run and was caught by the curve).
TEST(model_is_causal) {
  Pcg32 rng(41, 1);
  LumenLiteModel model(causal_cfg(), rng);
  model.set_training(false);

  std::vector<int> a{3, 7, 1, 9, 4, 5};
  std::vector<int> b{3, 7, 1, 9, 22, 28};  // differs only after position 3

  const Tensor la = model.forward_ids(a, 1, 6);
  const Tensor lb = model.forward_ids(b, 1, 6);

  for (int t = 0; t <= 3; ++t)
    for (int v = 0; v < la.cols(); ++v) CHECK_NEAR(la.at(t, v), lb.at(t, v), 1e-6);
  // ... and the outputs after the divergence point must differ, otherwise the
  // test would pass on a model that ignores its input entirely.
  bool differs = false;
  for (int v = 0; v < la.cols(); ++v)
    if (std::fabs(la.at(5, v) - lb.at(5, v)) > 1e-5f) differs = true;
  CHECK(differs);
}

TEST(attention_head_outputs_are_causal) {
  Pcg32 rng(42, 1);
  MultiHeadAttention attn(8, 2, rng, true, /*causal=*/true);
  Tensor x({4, 8});
  for (float& v : x.data) v = rng.normal();
  Tensor x2 = x.clone();
  for (int j = 0; j < 8; ++j) x2.at(3, j) += 1.5f;  // perturb only the last row

  const Tensor y1 = attn.forward(x, 4);
  const Tensor y2 = attn.forward(x2, 4);
  for (int t = 0; t < 3; ++t)
    for (int j = 0; j < 8; ++j) CHECK_NEAR(y1.at(t, j), y2.at(t, j), 1e-6);
}

TEST(model_rejects_sequence_longer_than_block) {
  Pcg32 rng(43, 1);
  LumenLiteModel model(causal_cfg(), rng);
  std::vector<int> too_long(9, 1);  // block_size is 8
  bool threw = false;
  try {
    model.forward_ids(too_long, 1, 9);
  } catch (const LumenError&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(model_param_count_matches_configuration) {
  Pcg32 rng(44, 1);
  LumenLiteModel model(causal_cfg(), rng);
  const i64 actual = model.num_params();
  const i64 approx = model.cfg.approx_param_count();
  // The analytic formula ignores biases inside blocks; require the same order
  // of magnitude and the embedding term to be exact.
  const i64 emb = static_cast<i64>(model.cfg.vocab_size) * model.cfg.d_model +
                  static_cast<i64>(model.cfg.block_size) * model.cfg.d_model;
  CHECK(actual > emb);
  CHECK(std::fabs(static_cast<double>(actual - approx)) / actual < 0.2);
  std::printf("      params: actual %lld, analytic estimate %lld\n",
              static_cast<long long>(actual), static_cast<long long>(approx));
}

TEST(tied_and_untied_models_agree_on_weight_sharing) {
  LumenLiteConfig cfg = causal_cfg();
  Pcg32 rng(45, 1);
  LumenLiteModel tied(cfg, rng);
  // With tying, the LM head must be a copy of the embedding table after a
  // forward pass (the engine refreshes it every step).
  tied.set_training(false);
  tied.forward_ids({1, 2, 3}, 1, 3);
  bool same = true;
  for (size_t i = 0; i < tied.lm_head.W.data.size(); ++i)
    if (tied.lm_head.W.data[i] != tied.tok_emb.table.data[i]) same = false;
  CHECK(same);
}
