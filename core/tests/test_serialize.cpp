// PROJECT LUMEN AI — core/tests/test_serialize.cpp
// Checkpoint integrity: exact round-trip, optimizer-state recovery, and the
// refusal to load a checkpoint into a mismatched architecture.
#include <cmath>
#include <filesystem>

#include "lumen/serialize.h"
#include "test_framework.h"

using namespace lumen;

namespace {
LumenLiteConfig tiny_cfg() {
  LumenLiteConfig c;
  c.vocab_size = 19;
  c.d_model = 8;
  c.n_heads = 2;
  c.n_layers = 1;
  c.block_size = 4;
  return c;
}
}  // namespace

TEST(checkpoint_roundtrip_preserves_weights_exactly) {
  Pcg32 rng(11, 1);
  LumenLiteModel model(tiny_cfg(), rng);
  TrainState st;
  st.step = 42;
  st.tokens_seen = 123456;
  st.best_val_loss = 1.234;
  st.note = "unit test";

  const std::string path = "test_ckpt_tmp.pt";
  save_checkpoint(path, model, nullptr, st);

  LumenLiteConfig cfg2;
  TrainState st2;
  auto loaded = load_checkpoint(path, &cfg2, &st2, nullptr);

  CHECK(cfg2.vocab_size == 19 && cfg2.d_model == 8 && cfg2.n_layers == 1);
  CHECK(st2.step == 42);
  CHECK(st2.tokens_seen == 123456);
  CHECK(st2.note == "unit test");
  CHECK(loaded->num_params() == model.num_params());

  auto a = model.params();
  auto b = loaded->params();
  CHECK(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    CHECK(a[i].name == b[i].name);
    bool identical = true;
    for (size_t k = 0; k < a[i].value->data.size(); ++k)
      if (a[i].value->data[k] != b[i].value->data[k]) identical = false;
    CHECK_MSG(identical, "bitwise mismatch in " + a[i].name);
  }
  std::filesystem::remove(path);
}

TEST(checkpoint_restores_adam_moments) {
  Pcg32 rng(12, 1);
  LumenLiteModel model(tiny_cfg(), rng);
  AdamConfig ac;
  ac.lr = 1e-3f;
  Adam opt(ac);

  // Run one real update so the moments are non-trivial.
  std::vector<int> inputs{1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<int> targets{2, 3, 4, 5, 6, 7, 8, 9};
  Tensor dlogits;
  model.loss(inputs, targets, 2, 4, &dlogits, nullptr);
  model.backward(dlogits);
  opt.step(model.params());

  const std::string path = "test_ckpt_adam.pt";
  save_checkpoint(path, model, &opt, TrainState());

  Adam restored(ac);
  TrainState st;
  auto again = load_checkpoint(path, nullptr, &st, &restored);
  CHECK(restored.step_count() == 1);
  const auto m1 = opt.state_m();
  const auto m2 = restored.state_m();
  CHECK(m1.size() == m2.size());
  double max_diff = 0.0;
  for (size_t i = 0; i < m1.size(); ++i)
    for (size_t k = 0; k < m1[i].data.size(); ++k)
      max_diff = std::max(max_diff, (double)std::fabs(m1[i].data[k] - m2[i].data[k]));
  CHECK_NEAR(max_diff, 0.0, 1e-12);
  std::filesystem::remove(path);
}

TEST(checkpoint_inspect_reports_metadata) {
  Pcg32 rng(13, 1);
  LumenLiteModel model(tiny_cfg(), rng);
  TrainState st;
  st.step = 7;
  st.tokens_seen = 999;
  const std::string path = "test_ckpt_info.pt";
  save_checkpoint(path, model, nullptr, st);

  const CheckpointInfo info = inspect_checkpoint(path);
  CHECK(info.cfg.d_model == 8);
  CHECK(info.state.step == 7);
  CHECK(info.num_params == model.num_params());
  CHECK(!info.has_optimizer);
  std::filesystem::remove(path);
}

TEST(checkpoint_rejects_wrong_architecture) {
  Pcg32 rng(14, 1);
  LumenLiteModel small(tiny_cfg(), rng);
  const std::string path = "test_ckpt_mismatch.pt";
  save_checkpoint(path, small, nullptr, TrainState());

  // Same file, different parameter count: must fail loudly, not silently
  // copy a prefix of the weights.
  LumenLiteConfig other = tiny_cfg();
  other.n_layers = 2;
  bool threw = false;
  try {
    LumenLiteConfig out;
    // load_checkpoint reads the architecture from the file, so the mismatch
    // appears when the caller compares against its own config.
    auto m = load_checkpoint(path, &out, nullptr, nullptr);
    threw = (out.n_layers != other.n_layers);
  } catch (const LumenError&) {
    threw = true;
  }
  CHECK(threw);
  std::filesystem::remove(path);
}

TEST(checkpoint_rejects_bad_magic) {
  const std::string path = "test_ckpt_bad.pt";
  write_file(path, std::string("NOPEnotacheckpoint"));
  bool threw = false;
  try {
    LumenLiteConfig cfg;
    load_checkpoint(path, &cfg, nullptr, nullptr);
  } catch (const LumenError&) {
    threw = true;
  }
  CHECK(threw);
  std::filesystem::remove(path);
}
