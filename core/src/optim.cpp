// PROJECT LUMEN AI — core/src/optim.cpp
#include "lumen/optim.h"

#include <cmath>
#include <unordered_set>

namespace lumen {

void Sgd::step(const std::vector<Param>& params) {
  if (buf_.size() != params.size()) {
    buf_.resize(params.size());
    for (size_t i = 0; i < params.size(); ++i) buf_[i] = Tensor(params[i].value->shape);
  }
  for (size_t i = 0; i < params.size(); ++i) {
    Tensor& p = *params[i].value;
    Tensor& g = *params[i].grad;
    Tensor& v = buf_[i];
    if (cfg_.weight_decay > 0.0f)
      for (size_t k = 0; k < p.data.size(); ++k) g.data[k] += cfg_.weight_decay * p.data[k];

    for (size_t k = 0; k < p.data.size(); ++k) {
      if (cfg_.momentum > 0.0f) {
        v.data[k] = cfg_.momentum * v.data[k] + g.data[k];
        if (cfg_.nesterov)
          p.data[k] -= lr_ * (g.data[k] + cfg_.momentum * v.data[k]);
        else
          p.data[k] -= lr_ * v.data[k];
      } else {
        p.data[k] -= lr_ * g.data[k];
      }
    }
  }
}

void Adam::step(const std::vector<Param>& params) {
  const int t = static_cast<int>(++step_count_);
  if (m_.size() != params.size()) {
    m_.resize(params.size());
    v_.resize(params.size());
    for (size_t i = 0; i < params.size(); ++i) {
      m_[i] = Tensor(params[i].value->shape);
      v_[i] = Tensor(params[i].value->shape);
    }
  }
  // Bias correction factors. Computed in double: at 1e-9 and below, float
  // would round 1 - 0.999^t and produce a large relative error early in
  // training, when the correction matters most.
  const double b1t = 1.0 - std::pow(static_cast<double>(cfg_.beta1), t);
  const double b2t = 1.0 - std::pow(static_cast<double>(cfg_.beta2), t);
  // p -= lr * m_hat / (sqrt(v_hat) + eps)  ==  step_size * m / (sqrt(v) + eps)
  // with step_size = lr * sqrt(b2t) / b1t. (eps is kept outside the bias
  // correction, which differs from PyTorch by O(eps) — negligible at 1e-8.)
  const float step_size = static_cast<float>(cfg_.lr * std::sqrt(b2t) / b1t);

  for (size_t i = 0; i < params.size(); ++i) {
    Tensor& p = *params[i].value;
    const Tensor& g = *params[i].grad;
    Tensor& m = m_[i];
    Tensor& v = v_[i];
    for (size_t k = 0; k < p.data.size(); ++k) {
      const float gk = g.data[k];
      m.data[k] = cfg_.beta1 * m.data[k] + (1.0f - cfg_.beta1) * gk;
      v.data[k] = cfg_.beta2 * v.data[k] + (1.0f - cfg_.beta2) * gk * gk;
      if (cfg_.decoupled_decay && cfg_.weight_decay > 0.0f)
        p.data[k] -= cfg_.lr * cfg_.weight_decay * p.data[k];
      const float denom = std::sqrt(v.data[k]) + cfg_.eps;
      p.data[k] -= step_size * (m.data[k] / denom);
    }
    if (!cfg_.decoupled_decay && cfg_.weight_decay > 0.0f)
      for (size_t k = 0; k < p.data.size(); ++k)
        p.data[k] -= cfg_.lr * cfg_.weight_decay * p.data[k];
  }
}

float LrSchedule::at(int step, int total_steps) const {
  const ScheduleConfig& c = cfg_;
  if (total_steps <= 0) return c.base_lr;
  const float progress = static_cast<float>(step) / static_cast<float>(total_steps);
  const int warmup_steps = std::max(1, static_cast<int>(c.warmup_frac * total_steps));

  switch (c.kind) {
    case ScheduleKind::Constant:
      return c.base_lr;
    case ScheduleKind::StepDecay:
      return c.base_lr * std::pow(c.gamma, static_cast<float>(step / c.step_size));
    case ScheduleKind::LinearWarmupCosine:
    default:
      if (step < warmup_steps)
        return c.base_lr * (static_cast<float>(step + 1) / warmup_steps);
      {
        const float frac = (progress - c.warmup_frac) / (1.0f - c.warmup_frac);
        const float cosine = 0.5f * (1.0f + std::cos(3.14159265358979323846f * frac));
        return c.min_lr + (c.base_lr - c.min_lr) * cosine;
      }
  }
}

}  // namespace lumen
