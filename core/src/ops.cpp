// PROJECT LUMEN AI — core/src/ops.cpp
#include "lumen/ops.h"

#include <algorithm>
#include <cmath>

namespace lumen {

// ---------------------------------------------------------------------------
// softmax
// ---------------------------------------------------------------------------
void softmax_rows_inplace(Tensor& X) {
  LUMEN_CHECK(X.rank() == 2, "softmax expects a 2-D tensor");
  const int rows = X.rows(), cols = X.cols();
  for (int i = 0; i < rows; ++i) {
    float* r = X.row(i);
    float m = r[0];
    for (int j = 1; j < cols; ++j) m = r[j] > m ? r[j] : m;
    double s = 0.0;
    for (int j = 0; j < cols; ++j) {
      const float e = std::exp(r[j] - m);
      r[j] = e;
      s += e;
    }
    const float inv = static_cast<float>(1.0 / s);
    for (int j = 0; j < cols; ++j) r[j] *= inv;
  }
}

Tensor softmax_rows(const Tensor& X) {
  Tensor Y = X.clone();
  softmax_rows_inplace(Y);
  return Y;
}

Tensor softmax_rows_backward(const Tensor& P, const Tensor& dP) {
  LUMEN_CHECK(P.same_shape(dP), "softmax backward shape mismatch");
  Tensor dX(P.shape);
  const int rows = P.rows(), cols = P.cols();
  for (int i = 0; i < rows; ++i) {
    const float* p = P.row(i);
    const float* dp = dP.row(i);
    double dot = 0.0;
    for (int j = 0; j < cols; ++j) dot += static_cast<double>(dp[j]) * p[j];
    float* dx = dX.row(i);
    for (int j = 0; j < cols; ++j)
      dx[j] = p[j] * static_cast<float>(dp[j] - dot);
  }
  return dX;
}

// ---------------------------------------------------------------------------
// layer normalisation
// ---------------------------------------------------------------------------
void layernorm_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta,
                       float eps, Tensor& Y, LayerNormCache& cache) {
  LUMEN_CHECK(X.rank() == 2, "layernorm expects a 2-D tensor");
  const int rows = X.rows(), cols = X.cols();
  LUMEN_CHECK(gamma.numel() == cols && beta.numel() == cols, "layernorm affine size mismatch");
  Y = Tensor({rows, cols});
  cache.xhat = Tensor({rows, cols});
  cache.inv_std = Tensor({rows, 1});
  for (int i = 0; i < rows; ++i) {
    const float* x = X.row(i);
    double mu = 0.0;
    for (int j = 0; j < cols; ++j) mu += x[j];
    mu /= cols;
    double var = 0.0;
    for (int j = 0; j < cols; ++j) {
      const double d = x[j] - mu;
      var += d * d;
    }
    var /= cols;
    const float inv = static_cast<float>(1.0 / std::sqrt(var + eps));
    cache.inv_std.at(i, 0) = inv;
    float* y = Y.row(i);
    float* xh = cache.xhat.row(i);
    for (int j = 0; j < cols; ++j) {
      const float xhat = static_cast<float>(x[j] - mu) * inv;
      xh[j] = xhat;
      y[j] = xhat * gamma.data[j] + beta.data[j];
    }
  }
}

void layernorm_backward(const Tensor& dY, const Tensor& X, const Tensor& gamma,
                        const LayerNormCache& cache, Tensor& dX, Tensor& dgamma,
                        Tensor& dbeta) {
  const int rows = X.rows(), cols = X.cols();
  dX = Tensor({rows, cols});
  if (dgamma.numel() != cols) dgamma = Tensor({cols}, 0.0f);
  if (dbeta.numel() != cols) dbeta = Tensor({cols}, 0.0f);
  for (int i = 0; i < rows; ++i) {
    const float* x = X.row(i);
    const float* dy = dY.row(i);
    const float* xh = cache.xhat.row(i);
    const float inv = cache.inv_std.at(i, 0);

    double mu = 0.0;
    for (int j = 0; j < cols; ++j) mu += x[j];
    mu /= cols;

    // dxhat = dy * gamma
    double sum_dxhat = 0.0, sum_dxhat_xmu = 0.0, mean_shift = 0.0;
    for (int j = 0; j < cols; ++j) {
      const double dxhat = static_cast<double>(dy[j]) * gamma.data[j];
      sum_dxhat += dxhat;
      sum_dxhat_xmu += dxhat * (x[j] - mu);
      mean_shift += x[j] - mu;
    }
    mean_shift /= cols;
    const double var_grad = sum_dxhat_xmu * -0.5 * std::pow(inv, 3.0);
    const double mu_grad = -sum_dxhat * inv + var_grad * (-2.0 * mean_shift);

    float* dx = dX.row(i);
    for (int j = 0; j < cols; ++j) {
      const double dxhat = static_cast<double>(dy[j]) * gamma.data[j];
      dx[j] = static_cast<float>(dxhat * inv + var_grad * 2.0 * (x[j] - mu) / cols +
                                 mu_grad / cols);
      dgamma.data[j] += dy[j] * xh[j];
      dbeta.data[j] += dy[j];
    }
  }
}

// ---------------------------------------------------------------------------
// activations
// ---------------------------------------------------------------------------
void relu_forward(Tensor& X) {
  for (float& v : X.data) v = v > 0.0f ? v : 0.0f;
}

void relu_backward(const Tensor& X, const Tensor& dY, Tensor& dX) {
  LUMEN_CHECK(X.same_shape(dY), "relu backward shape mismatch");
  dX = Tensor(X.shape);
  for (size_t i = 0; i < X.data.size(); ++i) dX.data[i] = X.data[i] > 0.0f ? dY.data[i] : 0.0f;
}

namespace {
constexpr float kGeluC = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluA = 0.044715f;
}  // namespace

float gelu_scalar(float x) {
  const float inner = kGeluC * (x + kGeluA * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

float gelu_grad_scalar(float x) {
  const float x3 = x * x * x;
  const float inner = kGeluC * (x + kGeluA * x3);
  const float t = std::tanh(inner);
  const float dinner = kGeluC * (1.0f + 3.0f * kGeluA * x * x);
  return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * dinner;
}

void gelu_forward(Tensor& X) {
  for (float& v : X.data) v = gelu_scalar(v);
}

void gelu_backward(const Tensor& X, const Tensor& dY, Tensor& dX) {
  LUMEN_CHECK(X.same_shape(dY), "gelu backward shape mismatch");
  dX = Tensor(X.shape);
  for (size_t i = 0; i < X.data.size(); ++i)
    dX.data[i] = dY.data[i] * gelu_grad_scalar(X.data[i]);
}

void tanh_forward(Tensor& X) {
  for (float& v : X.data) v = std::tanh(v);
}

void tanh_backward(const Tensor& Y, const Tensor& dY, Tensor& dX) {
  dX = Tensor(Y.shape);
  for (size_t i = 0; i < Y.data.size(); ++i)
    dX.data[i] = dY.data[i] * (1.0f - Y.data[i] * Y.data[i]);
}

void sigmoid_forward(Tensor& X) {
  for (float& v : X.data) v = 1.0f / (1.0f + std::exp(-v));
}

void sigmoid_backward(const Tensor& Y, const Tensor& dY, Tensor& dX) {
  dX = Tensor(Y.shape);
  for (size_t i = 0; i < Y.data.size(); ++i)
    dX.data[i] = dY.data[i] * Y.data[i] * (1.0f - Y.data[i]);
}

// ---------------------------------------------------------------------------
// dropout
// ---------------------------------------------------------------------------
void dropout_forward(Tensor& X, float p, Pcg32& rng, std::vector<std::uint8_t>& mask) {
  if (p <= 0.0f) {
    mask.clear();
    return;
  }
  LUMEN_CHECK(p < 1.0f, "dropout probability must be in [0,1)");
  mask.assign(X.data.size(), 1);
  const float keep_scale = 1.0f / (1.0f - p);
  for (size_t i = 0; i < X.data.size(); ++i) {
    if (rng.uniform() < p) {
      mask[i] = 0;
      X.data[i] = 0.0f;
    } else {
      X.data[i] *= keep_scale;
    }
  }
}

void dropout_backward(Tensor& dX, const std::vector<std::uint8_t>& mask, float p) {
  if (p <= 0.0f || mask.empty()) return;
  LUMEN_CHECK(mask.size() == dX.data.size(), "dropout backward mask mismatch");
  const float keep_scale = 1.0f / (1.0f - p);
  for (size_t i = 0; i < dX.data.size(); ++i)
    if (!mask[i]) dX.data[i] = 0.0f;
    else dX.data[i] *= keep_scale;
}

// ---------------------------------------------------------------------------
// losses
// ---------------------------------------------------------------------------
float cross_entropy_mean(const Tensor& logits, const std::vector<int>& targets,
                         Tensor& dlogits, float* accuracy_out) {
  LUMEN_CHECK(logits.rank() == 2, "cross entropy expects logits [B,V]");
  const int B = logits.rows(), V = logits.cols();
  LUMEN_CHECK(static_cast<int>(targets.size()) == B, "target count != batch size");
  dlogits = Tensor({B, V});
  double total = 0.0;
  int correct = 0;
  for (int b = 0; b < B; ++b) {
    const float* z = logits.row(b);
    const int t = targets[b];
    LUMEN_CHECK(t >= 0 && t < V, "target index out of vocabulary range");
    const float lse = logsumexp(z, V);
    total += static_cast<double>(lse) - z[t];

    int argmax = 0;
    for (int j = 1; j < V; ++j)
      if (z[j] > z[argmax]) argmax = j;
    if (argmax == t) ++correct;

    // dL/dz = (softmax(z) - onehot(t)) / B   for the *mean* loss.
    float* g = dlogits.row(b);
    double s = 0.0;
    for (int j = 0; j < V; ++j) {
      const float e = std::exp(z[j] - lse);
      g[j] = e;
      s += e;
    }
    const float inv_s = static_cast<float>(1.0 / s);
    for (int j = 0; j < V; ++j) g[j] *= inv_s;
    g[t] -= 1.0f;
    const float inv_b = 1.0f / static_cast<float>(B);
    for (int j = 0; j < V; ++j) g[j] *= inv_b;
  }
  if (accuracy_out) *accuracy_out = B ? static_cast<float>(correct) / B : 0.0f;
  return static_cast<float>(total / std::max(1, B));
}

float mse_mean(const Tensor& pred, const Tensor& target, Tensor& dpred) {
  LUMEN_CHECK(pred.same_shape(target), "mse shape mismatch");
  const size_t n = pred.data.size();
  double total = 0.0;
  dpred = Tensor(pred.shape);
  for (size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(pred.data[i]) - target.data[i];
    total += d * d;
    dpred.data[i] = static_cast<float>(2.0 * d / n);
  }
  return static_cast<float>(total / n);
}

// ---------------------------------------------------------------------------
// gradient clipping
// ---------------------------------------------------------------------------
double clip_grad_norm(const std::vector<Tensor*>& grads, double max_norm) {
  double sq = 0.0;
  for (const Tensor* g : grads)
    for (float v : g->data) sq += static_cast<double>(v) * v;
  const double norm = std::sqrt(sq);
  if (norm <= max_norm || norm == 0.0) return norm;
  const float s = static_cast<float>(max_norm / norm);
  for (Tensor* g : grads)
    for (float& v : g->data) v *= s;
  return norm;
}

}  // namespace lumen
