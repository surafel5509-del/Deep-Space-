// PROJECT LUMEN AI — core/tests/test_quantize.cpp
#include <cmath>

#include "lumen/quantize.h"
#include "test_framework.h"

using namespace lumen;

namespace {
LumenLiteConfig qcfg() {
  LumenLiteConfig c;
  c.vocab_size = 23;
  c.d_model = 8;
  c.n_heads = 2;
  c.n_layers = 1;
  c.block_size = 4;
  return c;
}
}  // namespace

TEST(quantize_int8_error_bounded_by_half_step) {
  Pcg32 rng(21, 1);
  Tensor W({4, 16});
  for (float& v : W.data) v = rng.normal(0.0f, 0.5f);
  QuantizedMatrix Q = quantize_rows(W);
  // Per-row bound: |w - q*s| <= s/2, and s = max|row|/127.
  for (int r = 0; r < W.rows(); ++r) {
    const float half_step = Q.scales[r] * 0.5f;
    for (int c = 0; c < W.cols(); ++c) {
      const float recon = (float)Q.q[(size_t)r * Q.cols + c] * Q.scales[r];
      CHECK(std::fabs(recon - W.at(r, c)) <= half_step + 1e-6f);
    }
  }
}

TEST(quantize_preserves_zero_rows) {
  Tensor W({2, 4});
  for (int c = 0; c < 4; ++c) W.at(0, c) = 1.0f;
  QuantizedMatrix Q = quantize_rows(W);
  CHECK_NEAR(Q.scales[1], 0.0f, 1e-9);
  for (int c = 0; c < 4; ++c) CHECK(Q.q[4 + c] == 0);
}

TEST(quantize_relative_error_is_small) {
  Pcg32 rng(22, 1);
  Tensor W({8, 32});
  for (float& v : W.data) v = rng.normal();
  const QuantError e = quant_error(W, quantize_rows(W));
  // 8-bit symmetric: expected ~0.2-0.6% relative Frobenius error.
  CHECK(e.rel_frobenius < 0.01);
  std::printf("      int8 rel. Frobenius error %.4f%%\n", e.rel_frobenius * 100);
}

TEST(quantize_reduced_bits_increases_error_monotonically) {
  Pcg32 rng(23, 1);
  Tensor W({8, 32});
  for (float& v : W.data) v = rng.normal();
  double prev = 0.0;
  for (int bits : {8, 6, 4, 3}) {
    const double err = quant_error(W, quantize_rows_reduced_bits(W, bits)).rel_frobenius;
    CHECK_MSG(err > prev, "error must grow as bits shrink (bits=" + std::to_string(bits) + ")");
    prev = err;
    std::printf("      %d bits -> %.4f%%\n", bits, err * 100);
  }
}

TEST(quantized_matmul_matches_float_within_error) {
  Pcg32 rng(24, 1);
  Tensor W({6, 10}), x({3, 10});
  for (float& v : W.data) v = rng.normal();
  for (float& v : x.data) v = rng.normal();
  Tensor ref = matmul_nt(x, W);
  Tensor got = matmul_q8_nt(x, quantize_rows(W));
  // Norm-relative error, not per-element: individual outputs can sit near
  // zero by cancellation, where a relative test is meaningless.
  double diff2 = 0.0, ref2 = 0.0;
  for (size_t i = 0; i < ref.data.size(); ++i) {
    diff2 += (ref.data[i] - got.data[i]) * (ref.data[i] - got.data[i]);
    ref2 += ref.data[i] * ref.data[i];
  }
  const double rel = std::sqrt(diff2 / ref2);
  CHECK(rel < 0.01);
  std::printf("      int8 matmul output rel. error %.4f%%\n", rel * 100);
}

TEST(quantize_whole_model_reports_and_bounds_error) {
  Pcg32 rng(25, 1);
  LumenLiteModel model(qcfg(), rng);
  const ModelQuantReport rep = quantize_model_inplace(model, 8);
  CHECK(rep.matrices == 6);  // one block: wq/wk/wv/wo + fc1/fc2 (lm head tied)
  CHECK(rep.mean_rel_frobenius < 0.01);
  CHECK(rep.int8_weight_mb < rep.f32_weight_mb);
}
