// PROJECT LUMEN AI — core/src/tensor.cpp
#include "lumen/tensor.h"

#include <algorithm>

#include "lumen/parallel.h"

namespace lumen {
namespace {

void require_2d(const Tensor& t, const char* what) {
  LUMEN_CHECK(t.rank() == 2, std::string(what) + ": expected a 2-D tensor, got rank " +
                                 std::to_string(t.rank()));
}

}  // namespace

Tensor matmul(const Tensor& A, const Tensor& B) {
  require_2d(A, "matmul(A)");
  require_2d(B, "matmul(B)");
  LUMEN_CHECK(A.cols() == B.rows(), "matmul inner dimension mismatch: " +
                                        std::to_string(A.cols()) + " vs " +
                                        std::to_string(B.rows()));
  Tensor C({A.rows(), B.cols()});
  matmul_accum(A, B, C);
  return C;
}

void matmul_accum(const Tensor& A, const Tensor& B, Tensor& C) {
  require_2d(A, "matmul_accum(A)");
  require_2d(B, "matmul_accum(B)");
  const int M = A.rows(), K = A.cols(), N = B.cols();
  LUMEN_CHECK(B.rows() == K, "matmul_accum inner dimension mismatch");
  LUMEN_CHECK(C.rank() == 2 && C.rows() == M && C.cols() == N,
              "matmul_accum output shape mismatch");
  // i-k-j ordering: B's row k is streamed contiguously and C's row i stays
  // in cache across the k loop. Measured ~2.3x faster than i-j-k here.
  //
  // Output rows are independent, so they are split across threads when the job
  // is big enough; the accumulation *inside* a row is untouched, which is why
  // multithreaded results are bit-identical (test: matmul_threads_are_exact).
  auto rows = [&](int begin, int end) {
    for (int i = begin; i < end; ++i) {
      float* crow = C.row(i);
      const float* arow = A.row(i);
      for (int k = 0; k < K; ++k) {
        const float a = arow[k];
        if (a == 0.0f) continue;
        const float* brow = B.row(k);
        for (int j = 0; j < N; ++j) crow[j] += a * brow[j];
      }
    }
  };
  if (parallel_worth_it(M, static_cast<double>(M) * K * N)) {
    parallel_for(M, rows);
  } else {
    rows(0, M);
  }
}

Tensor matmul_nt(const Tensor& A, const Tensor& B) {
  require_2d(A, "matmul_nt(A)");
  require_2d(B, "matmul_nt(B)");
  LUMEN_CHECK(A.cols() == B.cols(), "matmul_nt contracted dimension mismatch");
  Tensor C({A.rows(), B.rows()});
  matmul_nt_accum(A, B, C);
  return C;
}

void matmul_nt_accum(const Tensor& A, const Tensor& B, Tensor& C) {
  const int M = A.rows(), N = B.rows(), K = A.cols();
  LUMEN_CHECK(B.cols() == K, "matmul_nt_accum contracted dimension mismatch");
  LUMEN_CHECK(C.rank() == 2 && C.rows() == M && C.cols() == N,
              "matmul_nt_accum output shape mismatch");
  auto rows = [&](int begin, int end) {
    for (int i = begin; i < end; ++i) {
      const float* a = A.row(i);
      float* c = C.row(i);
      for (int j = 0; j < N; ++j) {
        const float* b = B.row(j);
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += static_cast<double>(a[k]) * b[k];
        c[j] += static_cast<float>(acc);
      }
    }
  };
  if (parallel_worth_it(M, static_cast<double>(M) * N * K)) {
    parallel_for(M, rows);
  } else {
    rows(0, M);
  }
}

Tensor matmul_tn(const Tensor& A, const Tensor& B) {
  require_2d(A, "matmul_tn(A)");
  require_2d(B, "matmul_tn(B)");
  LUMEN_CHECK(A.rows() == B.rows(), "matmul_tn contracted dimension mismatch");
  Tensor C({A.cols(), B.cols()});
  matmul_tn_accum(A, B, C);
  return C;
}

void matmul_tn_accum(const Tensor& A, const Tensor& B, Tensor& C) {
  const int K = A.rows(), M = A.cols(), N = B.cols();
  LUMEN_CHECK(B.rows() == K, "matmul_tn_accum contracted dimension mismatch");
  LUMEN_CHECK(C.rank() == 2 && C.rows() == M && C.cols() == N,
              "matmul_tn_accum output shape mismatch");
  // Parallelise over output rows i (each row is only ever touched by its owner);
  // the k loop stays serial so the summation order is unchanged.
  auto rows = [&](int begin, int end) {
    for (int i = begin; i < end; ++i) {
      float* c = C.row(i);
      for (int k = 0; k < K; ++k) {
        const float av = A.at(k, i);
        if (av == 0.0f) continue;
        const float* b = B.row(k);
        for (int j = 0; j < N; ++j) c[j] += av * b[j];
      }
    }
  };
  if (parallel_worth_it(M, static_cast<double>(M) * N * K)) {
    parallel_for(M, rows);
  } else {
    rows(0, M);
  }
}

Tensor transpose2d(const Tensor& A) {
  require_2d(A, "transpose2d");
  Tensor T({A.cols(), A.rows()});
  for (int i = 0; i < A.rows(); ++i)
    for (int j = 0; j < A.cols(); ++j) T.at(j, i) = A.at(i, j);
  return T;
}

Tensor add(const Tensor& A, const Tensor& B) {
  LUMEN_CHECK(A.same_shape(B), "add shape mismatch");
  Tensor C = A.clone();
  for (size_t i = 0; i < C.data.size(); ++i) C.data[i] += B.data[i];
  return C;
}

Tensor scale(const Tensor& A, float s) {
  Tensor C = A.clone();
  for (float& v : C.data) v *= s;
  return C;
}

void add_into(Tensor& dst, const Tensor& src, float alpha) {
  LUMEN_CHECK(dst.same_shape(src), "add_into shape mismatch");
  const size_t n = dst.data.size();
  float* d = dst.data.data();
  const float* s = src.data.data();
  for (size_t i = 0; i < n; ++i) d[i] += alpha * s[i];
}

void scale_inplace(Tensor& dst, float alpha) {
  for (float& v : dst.data) v *= alpha;
}

void add_row_vector(Tensor& Y, const Tensor& b) {
  require_2d(Y, "add_row_vector(Y)");
  const int cols = Y.cols();
  LUMEN_CHECK(b.numel() == cols, "add_row_vector bias size mismatch");
  const float* bd = b.data.data();
  for (int i = 0; i < Y.rows(); ++i) {
    float* y = Y.row(i);
    for (int j = 0; j < cols; ++j) y[j] += bd[j];
  }
}

void add_row_vector_grad(const Tensor& dY, Tensor& db) {
  require_2d(dY, "add_row_vector_grad(dY)");
  const int cols = dY.cols();
  LUMEN_CHECK(db.numel() == cols, "add_row_vector_grad mismatch");
  float* bd = db.data.data();
  for (int i = 0; i < dY.rows(); ++i) {
    const float* r = dY.row(i);
    for (int j = 0; j < cols; ++j) bd[j] += r[j];
  }
}

Tensor row_sum(const Tensor& X) {
  require_2d(X, "row_sum");
  Tensor s({X.rows(), 1}, 0.0f);
  for (int i = 0; i < X.rows(); ++i) {
    double acc = 0.0;
    const float* r = X.row(i);
    for (int j = 0; j < X.cols(); ++j) acc += r[j];
    s.at(i, 0) = static_cast<float>(acc);
  }
  return s;
}

double global_l2(const std::vector<Tensor*>& tensors) {
  double s = 0.0;
  for (const Tensor* t : tensors)
    for (float v : t->data) s += static_cast<double>(v) * v;
  return std::sqrt(s);
}

}  // namespace lumen
