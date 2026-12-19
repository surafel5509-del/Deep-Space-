// PROJECT LUMEN AI — core/common.h
// Shared definitions, error handling and small numerical utilities.
//
// Numerical policy:
//   * Storage and arithmetic are IEEE-754 binary32 (float) by default.
//   * Reductions (dot products, sums over a row) accumulate in double
//     internally where it is cheap to do so, then round back to float.
//     This keeps relative error near 1e-7 for the small sizes we run,
//     without the 2x memory cost of a float64 tensor type.
//   * No fast-math is used: it would allow the compiler to reassociate
//     reductions and to flush denormals, which breaks gradient checking.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace lumen {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------
class LumenError : public std::runtime_error {
 public:
  explicit LumenError(const std::string& what) : std::runtime_error(what) {}
};

[[noreturn]] inline void fail(const std::string& msg) { throw LumenError(msg); }

#define LUMEN_CHECK(cond, msg)                              \
  do {                                                      \
    if (!(cond)) ::lumen::fail(std::string(__FILE__) + ":" + \
                               std::to_string(__LINE__) + " " + (msg)); \
  } while (0)

// ---------------------------------------------------------------------------
// Floating point helpers
// ---------------------------------------------------------------------------
constexpr float kF32Eps = 1.1920929e-7f;

inline float clampf(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// Stable log-sum-exp for a row of `n` values.
inline float logsumexp(const float* x, int n) {
  float m = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < n; ++i) m = x[i] > m ? x[i] : m;
  if (!std::isfinite(m)) return m;  // all -inf
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += std::exp(static_cast<double>(x[i] - m));
  return m + static_cast<float>(std::log(s));
}

// Check that every element is finite. Used by tests and by the trainer to
// abort early on divergence instead of writing an unusable checkpoint.
inline bool all_finite(const std::vector<float>& v) {
  for (float x : v)
    if (!std::isfinite(x)) return false;
  return true;
}

}  // namespace lumen
