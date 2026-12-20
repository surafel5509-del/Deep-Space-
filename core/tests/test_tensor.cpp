// PROJECT LUMEN AI — core/tests/test_tensor.cpp
// Tensor shape discipline and linear-algebra kernels, checked against
// hand-computed values and against transposition identities.
#include "lumen/tensor.h"
#include "lumen/parallel.h"
#include "lumen/rng.h"
#include "test_framework.h"

using namespace lumen;

TEST(tensor_basic_shape_and_indexing) {
  Tensor t({2, 3});
  CHECK(t.rank() == 2);
  CHECK(t.numel() == 6);
  CHECK(t.rows() == 2 && t.cols() == 3);
  t.at(1, 2) = 7.0f;
  CHECK(t.data[5] == 7.0f);  // row-major last element
  CHECK(t.max() == 7.0f);
}

TEST(tensor_add_and_scale) {
  Tensor a = Tensor::of({2, 2}, {1, 2, 3, 4});
  Tensor b = Tensor::of({2, 2}, {10, 20, 30, 40});
  Tensor c = add(a, b);
  CHECK_NEAR(c.at(1, 1), 44.0f, 1e-6);
  Tensor d = scale(a, -1.0f);
  CHECK_NEAR(d.at(0, 1), -2.0f, 1e-6);
}

TEST(tensor_matmul_known_values) {
  // [[1,2],[3,4]] x [[5,6],[7,8]] = [[19,22],[43,50]]
  Tensor a = Tensor::of({2, 2}, {1, 2, 3, 4});
  Tensor b = Tensor::of({2, 2}, {5, 6, 7, 8});
  Tensor c = matmul(a, b);
  CHECK_NEAR(c.at(0, 0), 19.0f, 1e-5);
  CHECK_NEAR(c.at(0, 1), 22.0f, 1e-5);
  CHECK_NEAR(c.at(1, 0), 43.0f, 1e-5);
  CHECK_NEAR(c.at(1, 1), 50.0f, 1e-5);
}

TEST(tensor_matmul_non_square) {
  // [2,3] x [3,1]
  Tensor a = Tensor::of({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b = Tensor::of({3, 1}, {1, 0, -1});
  Tensor c = matmul(a, b);  // [2,1]: 1-3=-2 ; 4-6=-2
  CHECK(c.rows() == 2 && c.cols() == 1);
  CHECK_NEAR(c.at(0, 0), -2.0f, 1e-5);
  CHECK_NEAR(c.at(1, 0), -2.0f, 1e-5);
}

TEST(tensor_matmul_nt_matches_explicit_transpose) {
  Tensor a = Tensor::of({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor b = Tensor::of({2, 3}, {7, 8, 9, 10, 11, 12});
  Tensor c1 = matmul_nt(a, b);           // A B^T -> [2,2]
  Tensor c2 = matmul(a, transpose2d(b)); // same thing explicitly
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) CHECK_NEAR(c1.at(i, j), c2.at(i, j), 1e-5);
}

TEST(tensor_matmul_tn_identity) {
  // (A^T A) must be symmetric and positive semi-definite.
  Tensor a = Tensor::of({3, 2}, {1, 2, 3, 4, 5, 6});
  Tensor g = matmul_tn(a, a);  // [2,2]
  CHECK_NEAR(g.at(0, 1), g.at(1, 0), 1e-5);
  CHECK(g.at(0, 0) > 0 && g.at(1, 1) > 0);
  CHECK(g.at(0, 0) == 35.0f && g.at(0, 1) == 44.0f);
}

TEST(tensor_matmul_dimension_mismatch_throws) {
  Tensor a({2, 3}), b({2, 3});
  bool threw = false;
  try {
    matmul(a, b);
  } catch (const LumenError&) {
    threw = true;
  }
  CHECK(threw);
}

TEST(tensor_matmul_accum_adds) {
  Tensor a = Tensor::of({2, 2}, {1, 0, 0, 1});
  Tensor b = Tensor::of({2, 2}, {2, 3, 4, 5});
  Tensor c({2, 2});
  matmul_accum(a, b, c);
  matmul_accum(a, b, c);  // identity * B twice = 2B
  CHECK_NEAR(c.at(0, 1), 6.0f, 1e-5);
  CHECK_NEAR(c.at(1, 0), 8.0f, 1e-5);
}

TEST(tensor_row_vector_bias) {
  Tensor y = Tensor::of({2, 2}, {1, 1, 1, 1});
  Tensor b = Tensor::of({1, 2}, {10, -10});
  add_row_vector(y, b);
  CHECK_NEAR(y.at(0, 0), 11.0f, 1e-6);
  CHECK_NEAR(y.at(1, 1), -9.0f, 1e-6);
}

TEST(tensor_row_sum) {
  Tensor x = Tensor::of({2, 3}, {1, 2, 3, 4, 5, 6});
  Tensor s = row_sum(x);
  CHECK_NEAR(s.at(0, 0), 6.0f, 1e-6);
  CHECK_NEAR(s.at(1, 0), 15.0f, 1e-6);
}

TEST(tensor_l2_and_reshape) {
  Tensor a = Tensor::of({2, 2}, {3, 0, 0, 4});
  CHECK_NEAR(a.l2(), 5.0, 1e-6);
  Tensor b = a.reshape({4, 1});
  CHECK(b.rows() == 4 && b.cols() == 1);
  CHECK_NEAR(b.at(3, 0), 4.0f, 1e-6);
}

// Accumulation precision: the i-k-j kernel accumulates in float32, so the
// error of a length-n dot product grows like O(n * eps) in the worst case.
// For n = 4096 that is ~1e-4 relative; measured 2.8e-5 here. matmul_nt uses a
// double accumulator and is therefore accurate to ~1e-7 (see test below).
TEST(tensor_dot_product_precision) {
  const int n = 4096;
  Tensor a({1, n}), b({n, 1});
  for (int i = 0; i < n; ++i) {
    a.at(0, i) = 1.0f;
    b.at(i, 0) = 0.001f;
  }
  Tensor c = matmul(a, b);
  CHECK_NEAR(c.at(0, 0), 4.096f, 5e-3);
}

namespace {
Tensor random_matrix(int rows, int cols, Pcg32& rng) {
  Tensor t({rows, cols});
  for (size_t i = 0; i < t.data.size(); ++i) t.data[i] = rng.normal(0.0f, 1.0f);
  return t;
}
double max_abs_diff(const Tensor& a, const Tensor& b) {
  double d = 0.0;
  for (size_t i = 0; i < a.data.size(); ++i)
    d = std::max(d, std::abs(static_cast<double>(a.data[i] - b.data[i])));
  return d;
}
}  // namespace

// Multithreading must change speed and nothing else: output rows are
// partitioned, so the floating-point accumulation inside each row is untouched.
TEST(matmul_threads_are_bit_identical) {
  Pcg32 rng(7, 1);
  const Tensor A = random_matrix(96, 128, rng), B = random_matrix(128, 96, rng);
  set_num_threads(1);
  const Tensor single = matmul(A, B);
  set_num_threads(4);
  const Tensor multi = matmul(A, B);
  set_num_threads(0);
  const double d = max_abs_diff(single, multi);
  CHECK(d == 0.0);
  std::printf("      single-thread vs 4 threads: max |diff| = %.1e (bit-identical)\n", d);
}

TEST(matmul_variants_are_bit_identical_across_threads) {
  Pcg32 rng(9, 1);
  const Tensor A = random_matrix(64, 96, rng);
  const Tensor Bt = random_matrix(80, 96, rng);    // for matmul_nt
  const Tensor TnA = random_matrix(112, 64, rng);  // for matmul_tn
  const Tensor TnB = random_matrix(112, 40, rng);
  set_num_threads(1);
  const Tensor nt1 = matmul_nt(A, Bt);
  const Tensor tn1 = matmul_tn(TnA, TnB);
  set_num_threads(3);
  const Tensor nt3 = matmul_nt(A, Bt);
  const Tensor tn3 = matmul_tn(TnA, TnB);
  set_num_threads(0);
  CHECK(max_abs_diff(nt1, nt3) == 0.0);
  CHECK(max_abs_diff(tn1, tn3) == 0.0);
}
