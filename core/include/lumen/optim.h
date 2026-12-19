// PROJECT LUMEN AI — core/include/lumen/optim.h
// Optimisers and learning-rate schedules.
//
// Implementations follow the original papers:
//   * SGD with momentum / Nesterov — Sutskever et al. (2013)
//   * Adam — Kingma & Ba (2015), with bias-corrected moments
//   * AdamW — Loshchilov & Hutter (2019), decoupled weight decay
//   * Cosine schedule with linear warmup — Loshchilov & Hutter (2017)
#pragma once

#include <string>
#include <vector>

#include "lumen/layers.h"

namespace lumen {

class Optimizer {
 public:
  explicit Optimizer(float lr) : lr_(lr) {}
  virtual ~Optimizer() = default;
  virtual void step(const std::vector<Param>& params) = 0;
  // State (momentum/moments) has one entry per parameter tensor, in the same
  // order as the params vector passed to step().
  virtual std::vector<Tensor> state_m() const { return {}; }
  virtual std::vector<Tensor> state_v() const { return {}; }
  virtual void load_state(const std::vector<Tensor>& m, const std::vector<Tensor>& v) {}

  float lr() const { return lr_; }
  void set_lr(float lr) { lr_ = lr; }

 protected:
  float lr_;
};

struct SgdConfig {
  float lr = 0.01f;
  float momentum = 0.9f;
  float weight_decay = 0.0f;
  bool nesterov = false;
};

class Sgd : public Optimizer {
 public:
  explicit Sgd(const SgdConfig& cfg) : Optimizer(cfg.lr), cfg_(cfg) {}
  void step(const std::vector<Param>& params) override;
  std::vector<Tensor> state_m() const override { return buf_; }
  void load_state(const std::vector<Tensor>& m, const std::vector<Tensor>&) override {
    buf_ = m;
  }

 private:
  SgdConfig cfg_;
  std::vector<Tensor> buf_;
};

struct AdamConfig {
  float lr = 3e-3f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0.0f;
  bool decoupled_decay = true;  // AdamW when true, L2 penalty when false
};

class Adam : public Optimizer {
 public:
  explicit Adam(const AdamConfig& cfg)
      : Optimizer(cfg.lr), cfg_(cfg), step_count_(0) {}
  void step(const std::vector<Param>& params) override;
  std::vector<Tensor> state_m() const override { return m_; }
  std::vector<Tensor> state_v() const override { return v_; }
  void load_state(const std::vector<Tensor>& m, const std::vector<Tensor>& v) override {
    m_ = m;
    v_ = v;
  }
  u64 step_count() const { return step_count_; }
  void set_step_count(u64 s) { step_count_ = s; }

 private:
  AdamConfig cfg_;
  std::vector<Tensor> m_, v_;
  u64 step_count_;
};

// Learning-rate schedules. `progress` is the fraction of training completed
// in [0,1]; the warmup region is expressed as a fraction of total steps.
enum class ScheduleKind { Constant, LinearWarmupCosine, StepDecay };

struct ScheduleConfig {
  ScheduleKind kind = ScheduleKind::LinearWarmupCosine;
  float base_lr = 3e-3f;
  float min_lr = 0.0f;
  float warmup_frac = 0.05f;
  int step_size = 500;   // used by StepDecay
  float gamma = 0.5f;    // used by StepDecay
};

class LrSchedule {
 public:
  explicit LrSchedule(const ScheduleConfig& cfg) : cfg_(cfg) {}
  float at(int step, int total_steps) const;
  const ScheduleConfig& config() const { return cfg_; }

 private:
  ScheduleConfig cfg_;
};

}  // namespace lumen
