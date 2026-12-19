// PROJECT LUMEN AI — core/tests/test_ops.cpp
// Operator-level correctness: softmax, layer norm, activations, losses.
#include <cmath>

#include "lumen/ops.h"
#include "test_framework.h"

using namespace lumen;

TEST(softmax_rows_are_distributions) {
  Tensor x = Tensor::of({2, 3}, {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 1.0f});
  Tensor p = softmax_rows(x);
  for (int i = 0; i < 2; ++i) {
    double s = 0.0;
    for (int j = 0; j < 3; ++j) {
      CHECK(p.at(i, j) > 0.0f);
      s += p.at(i, j);
    }
    CHECK_NEAR(s, 1.0, 1e-6);
  }
  // Known value: softmax([1,2,3])_0 = e^1/(e^1+e^2+e^3) = 0.0900306
  CHECK_NEAR(p.at(0, 0), 0.09003057f, 1e-6);
}

TEST(softmax_is_numerically_stable) {
  // Without the max-subtraction trick, exp(1000) overflows to +inf and the
  // result becomes NaN. This is the exact failure mode we guard against.
  Tensor x = Tensor::of({1, 4}, {1000.0f, 1001.0f, 1002.0f, 1003.0f});
  Tensor p = softmax_rows(x);
  CHECK(p.finite());
  double s = 0.0;
  for (int j = 0; j < 4; ++j) s += p.at(0, j);
  CHECK_NEAR(s, 1.0, 1e-6);
  CHECK_NEAR(p.at(0, 3), 0.64391426f, 1e-5);  // e^0/(1+e^-1+e^-2+e^-3)
}

TEST(softmax_shift_invariance) {
  Tensor a = Tensor::of({1, 3}, {0.1f, 0.2f, -0.3f});
  Tensor b = a.clone();
  for (float& v : b.data) v += 50.0f;
  Tensor pa = softmax_rows(a), pb = softmax_rows(b);
  for (int j = 0; j < 3; ++j) CHECK_NEAR(pa.at(0, j), pb.at(0, j), 1e-5);
}

TEST(softmax_backward_satisfies_sum_zero) {
  // Since softmax output sums to 1, the gradient along the all-ones direction
  // is zero: sum_j dX_j = 0 up to rounding.
  Tensor x = Tensor::of({1, 4}, {0.5f, -1.0f, 2.0f, 0.0f});
  Tensor p = softmax_rows(x);
  Tensor dp = Tensor::of({1, 4}, {1.0f, -2.0f, 0.5f, 3.0f});
  Tensor dx = softmax_rows_backward(p, dp);
  double s = 0.0;
  for (int j = 0; j < 4; ++j) s += dx.at(0, j);
  CHECK_NEAR(s, 0.0, 1e-5);
}

TEST(layernorm_output_statistics) {
  Tensor x = Tensor::of({2, 4}, {1, 2, 3, 4, 10, 20, 30, 40});
  Tensor gamma({4}, 1.0f), beta({4}, 0.0f);
  Tensor y;
  LayerNormCache cache;
  layernorm_forward(x, gamma, beta, 1e-5f, y, cache);
  for (int i = 0; i < 2; ++i) {
    double mean = 0.0, var = 0.0;
    for (int j = 0; j < 4; ++j) mean += y.at(i, j);
    mean /= 4;
    for (int j = 0; j < 4; ++j) var += (y.at(i, j) - mean) * (y.at(i, j) - mean);
    var /= 4;
    CHECK_NEAR(mean, 0.0, 1e-6);
    CHECK_NEAR(var, 1.0, 1e-3);  // unit variance up to eps
  }
}

TEST(layernorm_affine_parameters) {
  Tensor x = Tensor::of({1, 2}, {1.0f, 3.0f});
  Tensor gamma = Tensor::of({2}, {2.0f, 2.0f});
  Tensor beta = Tensor::of({2}, {1.0f, 1.0f});
  Tensor y;
  LayerNormCache cache;
  layernorm_forward(x, gamma, beta, 1e-5f, y, cache);
  // x -> xhat = [-1, +1] (mean 2, var 1) -> y = [-2+1, 2+1]
  CHECK_NEAR(y.at(0, 0), -1.0f, 1e-4);
  CHECK_NEAR(y.at(0, 1), 3.0f, 1e-4);
}

TEST(gelu_matches_reference_values) {
  // Reference values computed from the exact GELU(x) = 0.5x(1+erf(x/sqrt(2))).
  // The tanh form used here deviates from exact GELU by at most ~1.5e-4 in
  // this range, which is why the tolerance is 5e-4.
  CHECK_NEAR(gelu_scalar(0.0f), 0.0f, 1e-6);
  CHECK_NEAR(gelu_scalar(1.0f), 0.8413447f, 5e-4);
  CHECK_NEAR(gelu_scalar(-1.0f), -0.1586553f, 5e-4);
  CHECK_NEAR(gelu_scalar(2.0f), 1.9544997f, 5e-4);
}

TEST(gelu_backward_matches_derivative) {
  const float x = 0.7f;
  const float h = 1e-4f;
  const float finite_diff = (gelu_scalar(x + h) - gelu_scalar(x - h)) / (2 * h);
  CHECK_NEAR(gelu_grad_scalar(x), finite_diff, 1e-3);
}

TEST(relu_forward_backward) {
  Tensor x = Tensor::of({1, 4}, {-2.0f, -0.5f, 0.5f, 3.0f});
  Tensor y = x.clone();
  relu_forward(y);
  CHECK_NEAR(y.at(0, 0), 0.0f, 1e-6);
  CHECK_NEAR(y.at(0, 3), 3.0f, 1e-6);
  Tensor dy = Tensor::full({1, 4}, 1.0f);
  Tensor dx;
  relu_backward(x, dy, dx);
  CHECK_NEAR(dx.at(0, 0), 0.0f, 1e-6);
  CHECK_NEAR(dx.at(0, 2), 1.0f, 1e-6);
}

TEST(cross_entropy_uniform_logits) {
  // With all logits equal the loss is exactly log(V), and the gradient is
  // (softmax - onehot)/B: +1/V everywhere except -1 + 1/V at the target.
  const int V = 5;
  Tensor logits({1, V}, 0.0f);
  std::vector<int> target{2};
  Tensor dlogits;
  const float loss = cross_entropy_mean(logits, target, dlogits, nullptr);
  CHECK_NEAR(loss, std::log(static_cast<float>(V)), 1e-6);
  for (int j = 0; j < V; ++j) {
    const float expected = (j == 2) ? (1.0f / V - 1.0f) : (1.0f / V);
    CHECK_NEAR(dlogits.at(0, j), expected, 1e-6);
  }
  double gsum = 0.0;
  for (int j = 0; j < V; ++j) gsum += dlogits.at(0, j);
  CHECK_NEAR(gsum, 0.0, 1e-6);  // gradients of a softmax-CE sum to zero
}

TEST(cross_entropy_confidence_and_gradient) {
  // Confident correct prediction: loss near 0.
  Tensor logits = Tensor::of({1, 3}, {10.0f, 0.0f, 0.0f});
  std::vector<int> target{0};
  Tensor d;
  const float loss = cross_entropy_mean(logits, target, d, nullptr);
  CHECK(loss < 1e-4f);
  // Wrong prediction: gradient on the target is negative, on the max is positive.
  Tensor logits2 = Tensor::of({1, 3}, {10.0f, 0.0f, 0.0f});
  std::vector<int> target2{1};
  const float loss2 = cross_entropy_mean(logits2, target2, d, nullptr);
  CHECK_NEAR(loss2, 10.0f, 1e-3);  // -log(e^0/(e^10+2)) ~ 10
  CHECK(d.at(0, 1) < 0.0f);
  CHECK(d.at(0, 0) > 0.0f);
}

TEST(cross_entropy_accuracy_counts_top1) {
  Tensor logits = Tensor::of({3, 2}, {1, 5, 5, 1, 2, 2});
  std::vector<int> targets{1, 0, 1};
  Tensor d;
  float acc = 0;
  cross_entropy_mean(logits, targets, d, &acc);
  CHECK_NEAR(acc, 2.0f / 3.0f, 1e-6);
}

TEST(mse_loss_and_gradient) {
  Tensor pred = Tensor::of({1, 2}, {1.0f, 3.0f});
  Tensor target = Tensor::of({1, 2}, {1.0f, 1.0f});
  Tensor dp;
  const float loss = mse_mean(pred, target, dp);
  CHECK_NEAR(loss, 2.0f, 1e-6);  // ((0)^2 + (2)^2)/2
  CHECK_NEAR(dp.at(0, 1), 2.0f, 1e-6);  // 2*(3-1)/2
}

TEST(dropout_masks_and_scales) {
  Pcg32 rng(5, 1);
  Tensor x = Tensor::full({8, 64}, 1.0f);
  std::vector<std::uint8_t> mask;
  dropout_forward(x, 0.5f, rng, mask);
  int kept = 0;
  for (size_t i = 0; i < x.data.size(); ++i) {
    if (mask[i]) {
      ++kept;
      CHECK_NEAR(x.data[i], 2.0f, 1e-6);  // 1/(1-p)
    } else {
      CHECK_NEAR(x.data[i], 0.0f, 1e-6);
    }
  }
  // Expect roughly half kept; allow a generous interval on 512 samples.
  CHECK(kept > 180 && kept < 340);
}

TEST(grad_norm_clipping) {
  Tensor g1 = Tensor::of({1, 2}, {3.0f, 4.0f});  // norm 5
  std::vector<Tensor*> gs{&g1};
  const double before = clip_grad_norm(gs, 1.0);
  CHECK_NEAR(before, 5.0, 1e-6);
  CHECK_NEAR(g1.l2(), 1.0, 1e-6);
  // No-op when already inside the budget.
  const double again = clip_grad_norm(gs, 10.0);
  CHECK_NEAR(again, 1.0, 1e-6);
  CHECK_NEAR(g1.l2(), 1.0, 1e-6);
}
