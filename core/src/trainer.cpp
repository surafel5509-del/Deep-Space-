// PROJECT LUMEN AI — core/src/trainer.cpp
#include "lumen/trainer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "lumen/bench.h"

namespace lumen {

std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out += c;
    }
  }
  return out;
}

namespace {
ScheduleConfig make_schedule(const TrainConfig& tc) {
  ScheduleConfig s;
  s.kind = ScheduleKind::LinearWarmupCosine;
  s.base_lr = tc.lr;
  s.min_lr = tc.min_lr;
  s.warmup_frac = tc.warmup_frac;
  return s;
}
}  // namespace

Trainer::Trainer(const LumenLiteConfig& cfg, const TrainConfig& tc)
    : tc_(tc), sched_cfg_(make_schedule(tc)), schedule_(make_schedule(tc)), rng_(tc.seed, 1) {
  namespace fs = std::filesystem;
  fs::create_directories(tc_.out_dir);
  metrics_path_ = tc_.out_dir + "/metrics.jsonl";

  AdamConfig ac;
  ac.lr = tc_.lr;
  ac.weight_decay = tc_.weight_decay;
  opt_ = std::make_unique<Adam>(ac);

  model_ = std::make_unique<LumenLiteModel>(cfg, rng_);
  rng_.set_state(tc_.seed * 6364136223846793005ULL + 1);

  const std::string ckpt = tc_.out_dir + "/ckpt.pt";
  if (tc_.resume && fs::exists(ckpt)) {
    LumenLiteConfig loaded;
    state_ = TrainState();
    auto m = load_checkpoint(ckpt, &loaded, &state_, opt_.get());
    LUMEN_CHECK(loaded.vocab_size == cfg.vocab_size && loaded.d_model == cfg.d_model &&
                    loaded.n_layers == cfg.n_layers && loaded.n_heads == cfg.n_heads,
                "existing checkpoint architecture differs from requested config");
    model_ = std::move(m);
    rng_.set_state(state_.rng_state ? state_.rng_state : tc_.seed);
    std::printf("[trainer] resumed from %s at step %d (tokens %lld)\n", ckpt.c_str(), state_.step,
                static_cast<long long>(state_.tokens_seen));
  } else {
    state_ = TrainState();
    state_.rng_state = rng_.state();
  }
}

void Trainer::write_metrics(const std::string& line) {
  std::ofstream f(metrics_path_, std::ios::app);
  f << line << '\n';
}

void Trainer::checkpoint(const std::string& name) {
  state_.rng_state = rng_.state();
  save_checkpoint(tc_.out_dir + "/" + name, *model_, opt_.get(), state_);
}

double Trainer::evaluate(const TokenDataset& ds, int max_batches) {
  if (ds.size() < tc_.seq_len + 2) return std::numeric_limits<double>::quiet_NaN();
  auto batches = ds.sequential_batches(tc_.batch_size, tc_.seq_len);
  if (batches.empty()) return std::numeric_limits<double>::quiet_NaN();
  model_->set_training(false);
  double total = 0.0;
  int used = 0;
  for (const Batch& b : batches) {
    if (used >= max_batches) break;
    total += model_->loss(b.inputs, b.targets, b.batch, b.seq, nullptr, nullptr);
    ++used;
  }
  model_->set_training(true);
  return used ? total / used : std::numeric_limits<double>::quiet_NaN();
}

TrainResult Trainer::run(const TokenDataset& train, const TokenDataset& val) {
  // Validate before touching the metrics file. An aborted run used to leave a
  // header with no data behind it, which reads like a real session in reports.
  LUMEN_CHECK(tc_.seq_len > 0, "seq_len must be positive");
  LUMEN_CHECK(tc_.seq_len <= model_->cfg.block_size,
              "seq_len exceeds the model's block_size (context length)");
  LUMEN_CHECK(tc_.batch_size > 0, "batch_size must be positive");
  LUMEN_CHECK(tc_.steps > 0, "steps must be positive");

  TrainResult res;
  res.metrics_path = metrics_path_;
  // Header line documenting the run's hyper-parameters.
  {
    std::ostringstream h;
    h << "# " << model_->cfg.to_string() << " steps=" << tc_.steps << " batch=" << tc_.batch_size
      << " seq=" << tc_.seq_len << " accum=" << tc_.grad_accum << " lr=" << tc_.lr
      << " wd=" << tc_.weight_decay << " seed=" << tc_.seed
      << " params=" << model_->num_params();
    write_metrics(h.str());
  }

  model_->set_training(true);
  const double t0 = now_ms();
  int micro = 0;
  res.first_loss = std::numeric_limits<double>::quiet_NaN();
  double running_loss = 0.0;
  int running_count = 0;

  for (int step = state_.step; step < tc_.steps; ++step) {
    const float lr_now = schedule_.at(step, tc_.steps);
    opt_->set_lr(lr_now);

    double step_loss = 0.0;
    for (int a = 0; a < tc_.grad_accum; ++a) {
      const Batch b = train.random_batch(tc_.batch_size, tc_.seq_len, rng_);
      Tensor dlogits;
      step_loss += model_->loss(b.inputs, b.targets, b.batch, b.seq, &dlogits, nullptr);
      model_->backward(dlogits);
      state_.tokens_seen += b.tokens();
      ++micro;
    }
    step_loss /= tc_.grad_accum;

    const double gnorm = clip_grad_norm([&] {
      std::vector<Tensor*> g;
      for (const Param& p : model_->params()) g.push_back(p.grad);
      return g;
    }(), tc_.grad_clip);

    opt_->step(model_->params());
    model_->zero_grad();

    state_.step = step + 1;
    if (std::isnan(res.first_loss)) res.first_loss = step_loss;
    res.last_loss = step_loss;
    running_loss += step_loss;
    ++running_count;

    if (tc_.log_every > 0 && (step + 1) % tc_.log_every == 0) {
      const double avg = running_loss / running_count;
      res.losses.push_back(avg);
      std::ostringstream line;
      line.setf(std::ios::fixed);
      line.precision(5);
      line << "{\"step\": " << (step + 1) << ", \"loss\": " << avg
           << ", \"lr\": " << lr_now << ", \"grad_norm\": " << gnorm
           << ", \"tokens\": " << state_.tokens_seen << "}";
      write_metrics(line.str());
      std::printf("[step %4d] loss %.4f lr %.5f gnorm %.3f tok %lld\n", step + 1, avg, lr_now,
                  gnorm, static_cast<long long>(state_.tokens_seen));
      running_loss = 0.0;
      running_count = 0;
    }

    if (tc_.eval_every > 0 && (step + 1) % tc_.eval_every == 0 && val.size() > 0) {
      const double vl = evaluate(val, tc_.eval_batches);
      if (std::isfinite(vl)) {
        std::ostringstream line;
        line.setf(std::ios::fixed);
        line.precision(5);
        line << "{\"step\": " << (step + 1) << ", \"val_loss\": " << vl
             << ", \"val_ppl\": " << std::exp(vl) << "}";
        write_metrics(line.str());
        std::printf("[step %4d] val loss %.4f ppl %.2f\n", step + 1, vl, std::exp(vl));
        if (vl < state_.best_val_loss) {
          state_.best_val_loss = vl;
          checkpoint("best.pt");
        }
      }
    }

    if (tc_.checkpoint_every > 0 && (step + 1) % tc_.checkpoint_every == 0) checkpoint("ckpt.pt");
  }

  checkpoint("ckpt.pt");
  const double t1 = now_ms();
  res.steps_run = state_.step;
  res.seconds = (t1 - t0) / 1e3;
  res.tokens = state_.tokens_seen;
  res.tokens_per_second = res.seconds > 0 ? static_cast<double>(res.tokens) / res.seconds : 0.0;
  res.checkpoint_path = tc_.out_dir + "/ckpt.pt";
  res.best_val = state_.best_val_loss;

  {
    std::ostringstream s;
    s.setf(std::ios::fixed);
    s.precision(4);
    s << "{\n  \"config\": \"" << json_escape(model_->cfg.to_string()) << "\",\n"
      << "  \"params\": " << model_->num_params() << ",\n"
      << "  \"steps\": " << res.steps_run << ",\n"
      << "  \"first_loss\": " << res.first_loss << ",\n"
      << "  \"last_loss\": " << res.last_loss << ",\n"
      << "  \"best_val_loss\": " << res.best_val << ",\n"
      << "  \"seconds\": " << res.seconds << ",\n"
      << "  \"tokens\": " << res.tokens << ",\n"
      << "  \"tokens_per_second\": " << res.tokens_per_second << ",\n"
      << "  \"training_memory_mb\": " << training_memory_mb(model_->num_params()) << "\n}\n";
    write_file(tc_.out_dir + "/summary.json", s.str());
  }
  return res;
}

}  // namespace lumen
