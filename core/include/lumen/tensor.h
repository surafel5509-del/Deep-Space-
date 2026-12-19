// PROJECT LUMEN AI — core/tensor.h
// Dense n-dimensional float32 tensor plus the linear-algebra primitives that
// every other module is built from.
//
// Layout: row-major, contiguous, owning std::vector<float>. Rationale:
//   * A single contiguous buffer is what mmap-based model loading and
//     quantization need; no strides means no aliasing bugs in backward
//     passes, which is the main source of silent gradient errors.
//   * For the shapes LUMEN LITE uses (<= 2M parameters) the copy cost of
//     contiguous storage is dominated by arithmetic anyway.
// All matrix kernels here are 2-D. Higher-rank tensors are used as batched
// containers and are unpacked into 2-D views by the module that needs them.
#pragma once

#include <string>
#include <vector>

#include "lumen/common.h"

namespace lumen {

class Tensor {
 public:
  std::vector<int> shape;
  std::vector<float> data;

  Tensor() = default;
  explicit Tensor(std::vector<int> s) : shape(std::move(s)) {
    data.assign(numel(), 0.0f);
  }
  Tensor(std::vector<int> s, float fill) : shape(std::move(s)) {
    data.assign(numel(), fill);
  }

  static Tensor zeros(std::vector<int> s) { return Tensor(std::move(s)); }
  static Tensor full(std::vector<int> s, float v) { return Tensor(std::move(s), v); }
  static Tensor of(std::vector<int> s, std::vector<float> d) {
    Tensor t(std::move(s));
    LUMEN_CHECK(static_cast<int>(d.size()) == t.numel(), "Tensor::of size mismatch");
    t.data = std::move(d);
    return t;
  }

  int rank() const { return static_cast<int>(shape.size()); }
  int numel() const {
    int n = 1;
    for (int s : shape) n *= s;
    return n;
  }
  int rows() const {
    LUMEN_CHECK(rank() == 2, "rows() needs a 2-D tensor");
    return shape[0];
  }
  int cols() const {
    LUMEN_CHECK(rank() == 2, "cols() needs a 2-D tensor");
    return shape[1];
  }
  int dim(int i) const {
    if (i < 0) i += rank();
    LUMEN_CHECK(i >= 0 && i < rank(), "dim index out of range");
    return shape[i];
  }

  float& at(int i, int j) { return data[static_cast<size_t>(i) * shape[1] + j]; }
  float at(int i, int j) const { return data[static_cast<size_t>(i) * shape[1] + j]; }
  const float* row(int i) const { return data.data() + static_cast<size_t>(i) * shape[1]; }
  float* row(int i) { return data.data() + static_cast<size_t>(i) * shape[1]; }

  bool same_shape(const Tensor& o) const { return shape == o.shape; }
  void zero_() { std::fill(data.begin(), data.end(), 0.0f); }
  void fill_(float v) { std::fill(data.begin(), data.end(), v); }
  Tensor clone() const { return *this; }

  // A view that shares no storage (we never alias), reinterpreting the flat
  // buffer. The element count must match.
  Tensor reshape(std::vector<int> s) const {
    Tensor t(std::move(s));
    LUMEN_CHECK(t.numel() == numel(), "reshape element count mismatch");
    t.data = data;
    return t;
  }

  bool finite() const { return all_finite(data); }

  // L2 norm, used by gradient clipping and norm-based diagnostics.
  double l2() const {
    double s = 0.0;
    for (float v : data) s += static_cast<double>(v) * v;
    return std::sqrt(s);
  }
  double mean() const {
    double s = 0.0;
    for (float v : data) s += v;
    return numel() ? s / numel() : 0.0;
  }
  float max() const {
    float m = -std::numeric_limits<float>::infinity();
    for (float v : data) m = v > m ? v : m;
    return m;
  }
};

// ---------------------------------------------------------------------------
// Linear algebra kernels (2-D only)
// ---------------------------------------------------------------------------
// C[M,N] = sum_k A[M,K] * B[K,N]
Tensor matmul(const Tensor& A, const Tensor& B);
// C[M,N] += sum_k A[M,K] * B[K,N]
void matmul_accum(const Tensor& A, const Tensor& B, Tensor& C);
// C[M,N] = sum_k A[M,K] * B[N,K]     (A * B^T)
Tensor matmul_nt(const Tensor& A, const Tensor& B);
void matmul_nt_accum(const Tensor& A, const Tensor& B, Tensor& C);
// C[M,N] = sum_k A[K,M] * B[K,N]     (A^T * B)
Tensor matmul_tn(const Tensor& A, const Tensor& B);
void matmul_tn_accum(const Tensor& A, const Tensor& B, Tensor& C);

Tensor transpose2d(const Tensor& A);
Tensor add(const Tensor& A, const Tensor& B);
Tensor scale(const Tensor& A, float s);
// dst += alpha * src (shapes must match)
void add_into(Tensor& dst, const Tensor& src, float alpha = 1.0f);
// dst = alpha * dst
void scale_inplace(Tensor& dst, float alpha);
// Y[i, :] += b for a [rows, cols] matrix and a [1, cols] or [cols] vector.
void add_row_vector(Tensor& Y, const Tensor& b);
// db[j] += sum_i dY[i, j]
void add_row_vector_grad(const Tensor& dY, Tensor& db);
// y[i] = sum_j X[i, j]
Tensor row_sum(const Tensor& X);

// Global L2 norm over all parameters (for clipping / reporting).
double global_l2(const std::vector<Tensor*>& tensors);

}  // namespace lumen
