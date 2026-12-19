// PROJECT LUMEN AI — core/ops.h
// Neural-network operators with analytic backward passes.
//
// Every backward here is hand-derived and verified against central finite
// differences in core/tests/test_gradients.cpp (tolerance ~1e-3 relative,
// limited by float32 cancellation in the numerical estimate itself).
#pragma once

#include <cstdint>
#include <vector>

#include "lumen/rng.h"
#include "lumen/tensor.h"

namespace lumen {

// ---- softmax --------------------------------------------------------------
// Numerically stable row-wise softmax: subtract the row max before exp so the
// largest exponent is 0. Cost O(rows*cols), no allocation for the in-place form.
void softmax_rows_inplace(Tensor& X);
Tensor softmax_rows(const Tensor& X);
// Given P = softmax(X) and upstream dP, writes dX = P * (dP - rowsum(dP*P)).
Tensor softmax_rows_backward(const Tensor& P, const Tensor& dP);

// ---- layer normalisation (Ba, Kiros & Hinton 2016) ------------------------
struct LayerNormCache {
  Tensor xhat;    // [rows, cols]
  Tensor inv_std; // [rows, 1]
};

void layernorm_forward(const Tensor& X, const Tensor& gamma, const Tensor& beta,
                       float eps, Tensor& Y, LayerNormCache& cache);
void layernorm_backward(const Tensor& dY, const Tensor& X, const Tensor& gamma,
                        const LayerNormCache& cache, Tensor& dX, Tensor& dgamma,
                        Tensor& dbeta);

// ---- activations ----------------------------------------------------------
void relu_forward(Tensor& X);
void relu_backward(const Tensor& X, const Tensor& dY, Tensor& dX);
// GELU, tanh approximation (Hendrycks & Gimpel 2016).
float gelu_scalar(float x);
float gelu_grad_scalar(float x);
void gelu_forward(Tensor& X);
void gelu_backward(const Tensor& X, const Tensor& dY, Tensor& dX);
void tanh_forward(Tensor& X);
void tanh_backward(const Tensor& Y, const Tensor& dY, Tensor& dX);
void sigmoid_forward(Tensor& X);
void sigmoid_backward(const Tensor& Y, const Tensor& dY, Tensor& dX);

// ---- regularisation -------------------------------------------------------
// Inverted dropout: surviving units are scaled by 1/(1-p) at train time, so
// inference is the identity. `mask` is 1 for kept elements, 0 for dropped.
void dropout_forward(Tensor& X, float p, Pcg32& rng, std::vector<std::uint8_t>& mask);
void dropout_backward(Tensor& dX, const std::vector<std::uint8_t>& mask, float p);

// ---- losses ---------------------------------------------------------------
// Mean cross-entropy over a batch of logits [B,V] with integer targets [B].
// Returns the loss; writes dlogits (already divided by B) and, if non-null,
// the top-1 accuracy of the batch.
float cross_entropy_mean(const Tensor& logits, const std::vector<int>& targets,
                         Tensor& dlogits, float* accuracy_out);
// Mean squared error, for regression/sanity experiments.
float mse_mean(const Tensor& pred, const Tensor& target, Tensor& dpred);

// ---- gradient utilities ---------------------------------------------------
// Rescales all gradients in place so their joint L2 norm is at most max_norm.
// Returns the norm *before* clipping (0 if there is nothing to clip).
double clip_grad_norm(const std::vector<Tensor*>& grads, double max_norm);

}  // namespace lumen
