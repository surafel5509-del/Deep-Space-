// PROJECT LUMEN AI — core/tests/test_gradients.cpp
// Gradient verification by central finite differences:
//
//     dL/dtheta ~= (L(theta + h) - L(theta - h)) / (2h)
//
// Central differences have truncation error O(h^2) and round-off error
// O(eps_machine / h); with float32 (eps ~ 1.2e-7) and h = 1e-2 or 1e-3 the
// total error is ~1e-4..1e-3, which sets the tolerance used below. This is
// the single most important correctness test in the engine: an incorrect
// backward pass is otherwise invisible, because training still "runs".
#include <cmath>
#include <functional>

#include "lumen/layers.h"
#include "lumen/optim.h"
#include "test_framework.h"

using namespace lumen;

namespace {

// Samples up to `n` elements of `param`, compares the analytic gradient in
// `grad` with a central difference of `loss_fn`.
void check_grad(Tensor& param, Tensor& grad, const std::function<float()>& loss_fn, int n,
                float h, double rtol, double atol, const char* label) {
  Pcg32 pick(2024, 3);
  n = std::min<int>(n, param.numel());
  double worst = 0.0;
  for (int k = 0; k < n; ++k) {
    const int i = pick.uniform_int(0, param.numel() - 1);
    const float orig = param.data[i];
    param.data[i] = orig + h;
    const float lp = loss_fn();
    param.data[i] = orig - h;
    const float lm = loss_fn();
    param.data[i] = orig;
    const double numeric = (static_cast<double>(lp) - lm) / (2.0 * h);
    const double analytic = grad.data[i];
    const double denom = std::max(1.0, std::fabs(numeric));
    const double rel_err = std::fabs(numeric - analytic) / denom;
    worst = std::max(worst, rel_err);
    ::testfw::report(std::fabs(numeric - analytic) <= atol + rtol * std::fabs(numeric),
                     label, __FILE__, __LINE__,
                     std::string("analytic ") + std::to_string(analytic) + " numeric " +
                         std::to_string(numeric));
  }
  std::printf("      %s: worst relative error %.2e over %d samples\n", label, worst, n);
}

}  // namespace

TEST(grad_dense_layer) {
  Pcg32 rng(1, 1);
  const int n = 4, in = 6, out = 5;
  Dense layer(in, out, rng);
  Tensor x({n, in});
  for (float& v : x.data) v = rng.normal();
  Tensor target({n, out});
  for (float& v : target.data) v = rng.normal();

  auto loss_fn = [&]() -> float {
    Tensor y = layer.forward(x);
    Tensor d;
    return mse_mean(y, target, d);
  };
  Tensor d;
  mse_mean(layer.forward(x), target, d);
  layer.zero_grad();
  layer.backward(d);

  check_grad(layer.W, layer.dW, loss_fn, 12, 1e-2f, 2e-3, 1e-4, "dense.W");
  check_grad(layer.b, layer.db, loss_fn, 4, 1e-2f, 2e-3, 1e-4, "dense.b");
}

TEST(grad_layernorm_params) {
  Pcg32 rng(2, 1);
  const int n = 3, d = 8;
  LayerNorm ln(d);
  Tensor x({n, d});
  for (float& v : x.data) v = rng.normal();
  for (float& v : ln.gamma.data) v = rng.normal(1.0f, 0.1f);

  Tensor dy({n, d});
  for (float& v : dy.data) v = rng.normal();

  auto loss_fn = [&]() -> float {
    Tensor y = ln.forward(x);
    double s = 0.0;
    for (size_t i = 0; i < y.data.size(); ++i) s += y.data[i] * dy.data[i];
    return static_cast<float>(s);
  };
  loss_fn();
  ln.zero_grad();
  ln.backward(dy);

  check_grad(ln.gamma, ln.dgamma, loss_fn, 6, 1e-2f, 2e-3, 1e-4, "ln.gamma");
  check_grad(ln.beta, ln.dbeta, loss_fn, 6, 1e-2f, 2e-3, 1e-4, "ln.beta");
}

TEST(grad_attention_projections) {
  Pcg32 rng(3, 1);
  const int B = 2, T = 3, D = 8, H = 2;
  MultiHeadAttention attn(D, H, rng);
  Tensor x({B * T, D});
  for (float& v : x.data) v = rng.normal();

  Tensor dy({B * T, D});
  for (float& v : dy.data) v = rng.normal();

  auto loss_fn = [&]() -> float {
    Tensor y = attn.forward(x, T);
    double s = 0.0;
    for (size_t i = 0; i < y.data.size(); ++i) s += y.data[i] * dy.data[i];
    return static_cast<float>(s);
  };
  loss_fn();
  attn.zero_grad();
  attn.backward(dy);

  check_grad(attn.wq.W, attn.wq.dW, loss_fn, 8, 1e-2f, 3e-3, 1e-4, "attn.wq.W");
  check_grad(attn.wo.W, attn.wo.dW, loss_fn, 8, 1e-2f, 3e-3, 1e-4, "attn.wo.W");
  check_grad(attn.wv.W, attn.wv.dW, loss_fn, 6, 1e-2f, 3e-3, 1e-4, "attn.wv.W");
}

TEST(grad_attention_softmax_path_is_exercised) {
  // With a uniform value projection every attention weight is averaged, so an
  // error in the softmax backward would cancel; this case uses distinct
  // values so each P element depends on its own logit.
  Pcg32 rng(4, 1);
  const int T = 4, D = 4, H = 1;
  MultiHeadAttention attn(D, H, rng);
  Tensor x({T, D});
  for (float& v : x.data) v = rng.normal();
  Tensor dy({T, D});
  for (float& v : dy.data) v = rng.normal();

  auto loss_fn = [&]() -> float {
    Tensor y = attn.forward(x, T);
    double s = 0.0;
    for (size_t i = 0; i < y.data.size(); ++i) s += y.data[i] * dy.data[i];
    return static_cast<float>(s);
  };
  loss_fn();
  attn.zero_grad();
  attn.backward(dy);
  check_grad(attn.wk.W, attn.wk.dW, loss_fn, 10, 1e-2f, 3e-3, 1e-4, "attn.wk.W");
}

TEST(grad_full_model_parameters) {
  LumenLiteConfig cfg;
  cfg.vocab_size = 17;
  cfg.d_model = 8;
  cfg.n_heads = 2;
  cfg.n_layers = 1;
  cfg.block_size = 4;
  cfg.tie_embeddings = false;  // tying overwrites lm_head.W from the table
  cfg.dropout = 0.0f;

  Pcg32 rng(5, 1);
  LumenLiteModel model(cfg, rng);
  model.set_training(false);

  const int B = 2, T = 4;
  std::vector<int> inputs(B * T), targets(B * T);
  for (int i = 0; i < B * T; ++i) {
    inputs[i] = rng.uniform_int(0, cfg.vocab_size - 1);
    targets[i] = rng.uniform_int(0, cfg.vocab_size - 1);
  }
  auto loss_fn = [&]() -> float {
    return model.loss(inputs, targets, B, T, nullptr, nullptr);
  };

  model.zero_grad();
  Tensor dlogits;
  model.loss(inputs, targets, B, T, &dlogits, nullptr);
  model.backward(dlogits);

  auto params = model.params();
  // A spread of parameter tensors across the architecture. Embedding rows get
  // a much smaller step: one embedding element feeds every layer through the
  // residual stream, so the loss is far more curved along that direction and
  // h = 1e-2 leaves the quadratic regime (measured 0.18 against an analytic
  // 35.1; at h = 3e-4 the two agree to 0.3%).
  for (const char* name : {"tok_emb.table", "pos_emb.table", "ln_f.gamma",
                           "blocks.0.attn.wq.W", "blocks.0.fc1.W", "lm_head.W"}) {
    bool found = false;
    for (const Param& p : params) {
      if (p.name == name) {
        found = true;
        const bool embedding = std::string(name).find("emb") != std::string::npos;
        if (embedding)
          check_grad(*p.value, *p.grad, loss_fn, 6, 3e-4f, 1e-2, 2e-3, p.name.c_str());
        else
          check_grad(*p.value, *p.grad, loss_fn, 6, 1e-2f, 5e-3, 2e-4, p.name.c_str());
        break;
      }
    }
    CHECK_MSG(found, std::string("parameter not found: ") + name);
  }
}

TEST(grad_cross_entropy_matches_finite_difference) {
  Pcg32 rng(6, 1);
  Pcg32 rng2(7, 1);
  Tensor logits({3, 5});
  for (float& v : logits.data) v = rng.normal();
  std::vector<int> targets{1, 3, 4};
  Tensor d;
  cross_entropy_mean(logits, targets, d, nullptr);

  auto loss_fn = [&]() -> float {
    Tensor tmp;
    return cross_entropy_mean(logits, targets, tmp, nullptr);
  };
  check_grad(logits, d, loss_fn, 8, 1e-2f, 1e-2, 1e-5, "xent.logits");
}

TEST(adam_matches_reference_quadratic_descent) {
  // Minimise f(w) = 0.5 * sum((w - c)^2). The optimum is w = c.
  Tensor w = Tensor::of({1, 3}, {5.0f, -3.0f, 0.0f});
  // Wrapped in a Param-like holder so it can be fed to the optimiser.
  Tensor g({1, 3});
  std::vector<Param> ps{{"w", &w, &g}};
  AdamConfig cfg;
  cfg.lr = 0.05f;
  Adam opt(cfg);
  for (int it = 0; it < 400; ++it) {
    for (int i = 0; i < 3; ++i) g.data[i] = w.data[i] - (i == 0 ? 1.0f : (i == 1 ? -2.0f : 3.0f));
    opt.step(ps);
  }
  CHECK_NEAR(w.data[0], 1.0f, 1e-2);
  CHECK_NEAR(w.data[1], -2.0f, 1e-2);
  CHECK_NEAR(w.data[2], 3.0f, 1e-2);
}

TEST(sgd_momentum_reaches_optimum) {
  Tensor w = Tensor::of({1, 1}, {10.0f});
  Tensor g({1, 1});
  std::vector<Param> ps{{"w", &w, &g}};
  SgdConfig cfg;
  cfg.lr = 0.1f;
  cfg.momentum = 0.9f;
  Sgd opt(cfg);
  for (int it = 0; it < 200; ++it) {
    g.data[0] = 2.0f * (w.data[0] - 4.0f);  // grad of (w-4)^2
    opt.step(ps);
  }
  CHECK_NEAR(w.data[0], 4.0f, 1e-3);
}

TEST(lr_schedule_shape) {
  ScheduleConfig c;
  c.kind = ScheduleKind::LinearWarmupCosine;
  c.base_lr = 1.0f;
  c.min_lr = 0.0f;
  c.warmup_frac = 0.1f;
  LrSchedule s(c);
  CHECK(s.at(0, 1000) < s.at(5, 1000));       // warmup increases
  CHECK(s.at(5, 1000) < s.at(90, 1000));
  CHECK_NEAR(s.at(1000, 1000), 0.0f, 1e-5);   // cosine ends at min_lr
  CHECK(s.at(500, 1000) > s.at(750, 1000));   // then decreases

  ScheduleConfig sd;
  sd.kind = ScheduleKind::StepDecay;
  sd.base_lr = 1.0f;
  sd.step_size = 10;
  sd.gamma = 0.5f;
  LrSchedule ds(sd);
  CHECK_NEAR(ds.at(0, 100), 1.0f, 1e-6);
  CHECK_NEAR(ds.at(10, 100), 0.5f, 1e-6);
  CHECK_NEAR(ds.at(20, 100), 0.25f, 1e-6);
}
