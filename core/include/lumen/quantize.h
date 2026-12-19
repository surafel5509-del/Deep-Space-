// PROJECT LUMEN AI — core/include/lumen/quantize.h
// Post-training symmetric int8 quantization with per-output-channel scales.
//
// For a weight row w (one output neuron), the scale is s = max|w| / 127 and
// the stored value is round(w / s). Dequantisation is q * s. With per-row
// scales the relative error is bounded by 0.5/127 per element and does not
// depend on the scale of other rows — that is why per-channel beats
// per-tensor for transformer weights, whose row norms vary by an order of
// magnitude (especially the LM head and the MLP projections).
//
// Weights stay int8; activations are not quantized in this version, so the
// matmul reconstructs floats row by row and accumulates in float. An int8 x
// int8 -> int32 kernel is provided for benchmarking and is validated against
// the float path in tests.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "lumen/layers.h"
#include "lumen/tensor.h"

namespace lumen {

struct QuantizedMatrix {
  int rows = 0, cols = 0;
  std::vector<float> scales;   // one per row
  std::vector<std::int8_t> q;  // row-major, rows*cols
};

QuantizedMatrix quantize_rows(const Tensor& W);
Tensor dequantize(const QuantizedMatrix& Q);
// y = x Q^T  with float accumulation (activation x is float32).
Tensor matmul_q8_nt(const Tensor& x, const QuantizedMatrix& Q);

struct QuantError {
  double rel_frobenius = 0.0;  // ||W - W_hat||_F / ||W||_F
  double max_abs = 0.0;
  double bits_per_weight = 8.0;
  double compression_vs_f32 = 4.0;
};
QuantError quant_error(const Tensor& W, const QuantizedMatrix& Q);

// Simulated size/accuracy trade-off: stores `bits` (2..8) instead of 8 by
// using a coarser symmetric grid. Used for the compression experiments.
QuantizedMatrix quantize_rows_reduced_bits(const Tensor& W, int bits);

// Weight-only post-training quantization of a whole LUMEN LITE model.
// Each Dense weight matrix (attention projections, MLP, LM head when untied)
// is replaced by its dequantized reconstruction, so a subsequent evaluation
// measures the real accuracy cost of the rounding — not a simulation.
struct ModelQuantReport {
  int matrices = 0;
  double mean_rel_frobenius = 0.0;
  double max_rel_frobenius = 0.0;
  double f32_weight_mb = 0.0;
  double int8_weight_mb = 0.0;
};
ModelQuantReport quantize_model_inplace(LumenLiteModel& model, int bits);

}  // namespace lumen
