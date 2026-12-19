// PROJECT LUMEN AI — core/tests/test_train.cpp
// End-to-end training behaviour: the model must actually learn, reproducibly,
// and must survive an interrupt/resume cycle without losing progress.
#include <cmath>
#include <filesystem>

#include "lumen/dataset.h"
#include "lumen/trainer.h"
#include "test_framework.h"

using namespace lumen;

namespace {

// A deterministic task with a learnable structure: the pattern 0..7 repeats,
// so the correct next-token prediction is a fixed function of the position.
TokenDataset pattern_dataset(int repeats) {
  std::vector<int> toks;
  toks.reserve(repeats * 8);
  for (int r = 0; r < repeats; ++r)
    for (int v = 0; v < 8; ++v) toks.push_back(v);
  return TokenDataset(toks);
}

LumenLiteConfig train_cfg() {
  LumenLiteConfig c;
  c.vocab_size = 8;
  c.d_model = 32;
  c.n_heads = 2;
  c.n_layers = 1;
  c.block_size = 16;
  c.mlp_mult = 2;
  c.dropout = 0.0f;
  c.tie_embeddings = true;
  return c;
}

}  // namespace

TEST(training_reduces_loss_on_a_structured_task) {
  TokenDataset train = pattern_dataset(64);  // 512 tokens
  TokenDataset empty;

  TrainConfig tc;
  tc.steps = 120;
  tc.batch_size = 8;
  tc.seq_len = 16;
  tc.lr = 5e-3f;
  tc.min_lr = 5e-4f;
  tc.warmup_frac = 0.1f;
  tc.log_every = 30;
  tc.eval_every = 0;
  tc.checkpoint_every = 0;
  tc.out_dir = "test_run_tmp";
  tc.resume = false;
  tc.seed = 3;

  Trainer trainer(train_cfg(), tc);
  const TrainResult r = trainer.run(train, empty);

  std::printf("      loss %.4f -> %.4f in %d steps (%.2fs)\n", r.first_loss, r.last_loss,
              r.steps_run, r.seconds);
  CHECK(std::isfinite(r.first_loss) && std::isfinite(r.last_loss));
  CHECK(r.last_loss < 0.5 * r.first_loss);
  CHECK(r.last_loss < 1.0);  // ~log(8)=2.08 at the start
  CHECK(r.tokens == static_cast<i64>(120) * 8 * 16);
  std::filesystem::remove_all("test_run_tmp");  // leave the tree as we found it
}

TEST(training_is_reproducible_for_a_fixed_seed) {
  TokenDataset train = pattern_dataset(32);
  TokenDataset empty;

  auto run_once = [&](const std::string& dir) {
    TrainConfig tc;
    tc.steps = 20;
    tc.batch_size = 4;
    tc.seq_len = 16;
    tc.lr = 3e-3f;
    tc.log_every = 20;
    tc.eval_every = 0;
    tc.checkpoint_every = 0;
    tc.out_dir = dir;
    tc.resume = false;
    tc.seed = 123;
    Trainer t(train_cfg(), tc);
    return t.run(train, empty).last_loss;
  };

  const double a = run_once("test_repro_a");
  const double b = run_once("test_repro_b");
  CHECK_NEAR(a, b, 1e-6);
  std::printf("      seed 123 -> %.8f twice\n", a);
  std::filesystem::remove_all("test_repro_a");
  std::filesystem::remove_all("test_repro_b");
}

TEST(training_resumes_from_checkpoint) {
  TokenDataset train = pattern_dataset(64);
  TokenDataset empty;

  TrainConfig tc;
  tc.steps = 40;
  tc.batch_size = 4;
  tc.seq_len = 16;
  tc.lr = 3e-3f;
  tc.log_every = 40;
  tc.eval_every = 0;
  tc.checkpoint_every = 20;
  tc.out_dir = "test_resume_tmp";
  tc.resume = false;
  tc.seed = 77;
  double loss_at_40 = 0.0;
  {
    Trainer t(train_cfg(), tc);
    loss_at_40 = t.run(train, empty).last_loss;
  }

  // Re-open with a higher step budget: the trainer must load the checkpoint
  // and continue, not restart from scratch.
  tc.steps = 60;
  tc.resume = true;
  tc.log_every = 20;
  Trainer t2(train_cfg(), tc);
  CHECK(t2.state().step == 40);
  const TrainResult r2 = t2.run(train, empty);
  CHECK(r2.steps_run == 60);
  CHECK(r2.tokens > static_cast<i64>(40) * 4 * 16);
  std::printf("      resumed at 40 (loss %.4f) -> 60 (loss %.4f)\n", loss_at_40, r2.last_loss);
  std::filesystem::remove_all("test_resume_tmp");
}

TEST(generation_produces_valid_token_ids) {
  Pcg32 rng(31, 1);
  LumenLiteModel model(train_cfg(), rng);
  model.set_training(false);
  Pcg32 gen(5, 9);
  const auto ids = model.generate({0, 1, 2}, 20, 1.0f, 4, gen);
  CHECK(ids.size() == 23);
  for (int id : ids) CHECK(id >= 0 && id < model.cfg.vocab_size);
  // Greedy decoding must be deterministic.
  Pcg32 g2(5, 9);
  const auto ids2 = model.generate({0, 1, 2}, 20, 0.0f, 0, g2);
  Pcg32 g3(6, 9);
  const auto ids3 = model.generate({0, 1, 2}, 20, 0.0f, 0, g3);
  CHECK(ids2 == ids3);
}

TEST(dataset_windows_are_shifted_by_one) {
  TokenDataset ds(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  Pcg32 rng(1, 1);
  const Batch b = ds.random_batch(1, 4, rng);
  for (int t = 0; t < 4; ++t) CHECK(b.targets[t] == b.inputs[t] + 1);
}

TEST(dataset_split_is_chronological) {
  TokenDataset ds(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  TokenDataset tr, va;
  ds.split(0.3f, tr, va);
  CHECK(tr.size() == 7);
  CHECK(va.size() == 3);
  CHECK(tr.tokens().front() == 0);
  CHECK(va.tokens().front() == 7);  // no overlap => no leakage
}
