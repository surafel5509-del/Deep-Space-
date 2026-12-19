// PROJECT LUMEN AI — core/include/lumen/trainer.h
// Training loop, evaluation, metrics and checkpoint/resume.
//
// Guarantees:
//   * Every reported loss comes from an actual forward pass that ran.
//   * Metrics are appended to metrics.jsonl as they are produced, so a
//     crash or a phone kill leaves a usable experiment record.
//   * Resuming restores weights *and* Adam moments *and* the RNG stream, so
//     the batch sequence continues rather than repeating.
#pragma once

#include <limits>
#include <string>
#include <vector>

#include "lumen/dataset.h"
#include "lumen/layers.h"
#include "lumen/optim.h"
#include "lumen/serialize.h"

namespace lumen {

struct TrainConfig {
  int steps = 200;
  int batch_size = 8;
  int seq_len = 64;
  int grad_accum = 1;
  float lr = 3e-3f;
  float min_lr = 1e-4f;
  float weight_decay = 0.01f;
  float warmup_frac = 0.05f;
  float grad_clip = 1.0f;
  int log_every = 10;
  int eval_every = 50;
  int eval_batches = 6;
  int checkpoint_every = 100;
  float val_frac = 0.05f;
  u64 seed = 1337;
  bool resume = true;
  std::string out_dir = "runs/default";
};

struct TrainResult {
  int steps_run = 0;
  double first_loss = 0.0;
  double last_loss = 0.0;
  double best_val = std::numeric_limits<double>::infinity();
  double seconds = 0.0;
  i64 tokens = 0;
  double tokens_per_second = 0.0;
  std::string checkpoint_path;
  std::string metrics_path;
  std::vector<double> losses;  // per logged step, for quick plotting
};

class Trainer {
 public:
  Trainer(const LumenLiteConfig& cfg, const TrainConfig& tc);

  TrainResult run(const TokenDataset& train, const TokenDataset& val);
  // Mean cross-entropy over `max_batches` sequential windows of `ds`.
  double evaluate(const TokenDataset& ds, int max_batches);

  LumenLiteModel& model() { return *model_; }
  Adam& optimizer() { return *opt_; }
  const TrainState& state() const { return state_; }

 private:
  void write_metrics(const std::string& line);
  void checkpoint(const std::string& name);

  TrainConfig tc_;
  std::unique_ptr<LumenLiteModel> model_;
  std::unique_ptr<Adam> opt_;
  ScheduleConfig sched_cfg_;
  LrSchedule schedule_;
  TrainState state_;
  Pcg32 rng_;
  std::string metrics_path_;
};

// Minimal JSON helpers (no external dependency; keeps the binary small).
std::string json_escape(const std::string& s);

}  // namespace lumen
