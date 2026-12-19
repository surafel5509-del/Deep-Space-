// PROJECT LUMEN AI — core/src/quantize.cpp
#include "lumen/quantize.h"

#include <algorithm>
#include <cmath>

namespace lumen {
namespace {
// Symmetric grid {-qmax, ..., 0, ..., qmax} inside the int8 range, i.e. the
// effective precision is (qmax + 1) levels per sign and one unused code.
QuantizedMatrix quantize_rows_levels(const Tensor& W, int qmax) {
  LUMEN_CHECK(W.rank() == 2, "quantize expects a 2-D weight matrix");
  LUMEN_CHECK(qmax >= 1 && qmax <= 254, "qmax out of range");
  QuantizedMatrix Q;
  Q.rows = W.rows();
  Q.cols = W.cols();
  Q.scales.assign(Q.rows, 0.0f);
  Q.q.assign(static_cast<size_t>(Q.rows) * Q.cols, 0);
  for (int r = 0; r < Q.rows; ++r) {
    const float* w = W.row(r);
    float amax = 0.0f;
    for (int c = 0; c < Q.cols; ++c) amax = std::max(amax, std::fabs(w[c]));
    // A zero row (possible for a dead unit) maps to all zeros with scale 0.
    const float s = amax > 0.0f ? amax / static_cast<float>(qmax) : 0.0f;
    Q.scales[r] = s;
    if (s == 0.0f) continue;
    std::int8_t* qr = Q.q.data() + static_cast<size_t>(r) * Q.cols;
    const float inv = 1.0f / s;
    for (int c = 0; c < Q.cols; ++c) {
      int v = static_cast<int>(std::lround(w[c] * inv));
      v = std::max(-qmax, std::min(qmax, v));
      qr[c] = static_cast<std::int8_t>(v);
    }
  }
  return Q;
}
}  // namespace

QuantizedMatrix quantize_rows(const Tensor& W) { return quantize_rows_levels(W, 127); }

QuantizedMatrix quantize_rows_reduced_bits(const Tensor& W, int bits) {
  LUMEN_CHECK(bits >= 2 && bits <= 8, "bits must be within [2,8]");
  return quantize_rows_levels(W, (1 << (bits - 1)) - 1);
}

Tensor dequantize(const QuantizedMatrix& Q) {
  Tensor W({Q.rows, Q.cols});
  for (int r = 0; r < Q.rows; ++r) {
    const std::int8_t* qr = Q.q.data() + static_cast<size_t>(r) * Q.cols;
    const float s = Q.scales[r];
    float* wr = W.row(r);
    for (int c = 0; c < Q.cols; ++c) wr[c] = static_cast<float>(qr[c]) * s;
  }
  return W;
}

Tensor matmul_q8_nt(const Tensor& x, const QuantizedMatrix& Q) {
  LUMEN_CHECK(x.rank() == 2 && x.cols() == Q.cols, "int8 matmul shape mismatch");
  Tensor y({x.rows(), Q.rows});
  for (int r = 0; r < Q.rows; ++r) {
    const std::int8_t* qr = Q.q.data() + static_cast<size_t>(r) * Q.cols;
    const float s = Q.scales[r];
    for (int i = 0; i < x.rows(); ++i) {
      const float* xr = x.row(i);
      // Activations stay float32 in this version: the scale is applied once
      // per output row, so the accumulation order matches the float path and
      // only the weight rounding contributes error. Integer int8 x int8 ->
      // int32 accumulation is the Phase-10 extension and is not claimed here.
      double acc = 0.0;
      for (int c = 0; c < Q.cols; ++c) acc += static_cast<double>(xr[c]) * qr[c];
      y.at(i, r) = static_cast<float>(acc) * s;
    }
  }
  return y;
}

QuantError quant_error(const Tensor& W, const QuantizedMatrix& Q) {
  LUMEN_CHECK(W.rows() == Q.rows && W.cols() == Q.cols, "quant_error shape mismatch");
  Tensor Wq = dequantize(Q);
  double diff2 = 0.0, ref2 = 0.0, max_abs = 0.0;
  for (size_t i = 0; i < W.data.size(); ++i) {
    const double d = static_cast<double>(W.data[i]) - Wq.data[i];
    diff2 += d * d;
    ref2 += static_cast<double>(W.data[i]) * W.data[i];
    max_abs = std::max(max_abs, std::fabs(d));
  }
  QuantError e;
  e.rel_frobenius = ref2 > 0 ? std::sqrt(diff2 / ref2) : 0.0;
  e.max_abs = max_abs;
  return e;
}

ModelQuantReport quantize_model_inplace(LumenLiteModel& model, int bits) {
  ModelQuantReport rep;
  std::vector<Tensor*> mats;
  for (auto* blk : model.blocks) {
    mats.push_back(&blk->attn.wq.W);
    mats.push_back(&blk->attn.wk.W);
    mats.push_back(&blk->attn.wv.W);
    mats.push_back(&blk->attn.wo.W);
    mats.push_back(&blk->fc1.W);
    mats.push_back(&blk->fc2.W);
  }
  if (!model.cfg.tie_embeddings) mats.push_back(&model.lm_head.W);

  double total_rel = 0.0;
  for (Tensor* W : mats) {
    QuantizedMatrix Q = quantize_rows_reduced_bits(*W, bits);
    const QuantError e = quant_error(*W, Q);
    total_rel += e.rel_frobenius;
    rep.max_rel_frobenius = std::max(rep.max_rel_frobenius, e.rel_frobenius);
    rep.f32_weight_mb += static_cast<double>(W->numel()) * 4.0 / (1024.0 * 1024.0);
    rep.int8_weight_mb += static_cast<double>(W->numel()) * (bits / 8.0) / (1024.0 * 1024.0);
    *W = dequantize(Q);
  }
  rep.matrices = static_cast<int>(mats.size());
  rep.mean_rel_frobenius = mats.empty() ? 0.0 : total_rel / mats.size();
  return rep;
}

}  // namespace lumen
