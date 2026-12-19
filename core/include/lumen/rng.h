// PROJECT LUMEN AI — core/rng.h
// Deterministic pseudo-random number generation.
//
// Why PCG32 (O'Neill, 2014) instead of std::mt19937 / std::rand:
//   * Explicit, documented state -> experiments are reproducible across
//     platforms and standard-library versions (std::normal_distribution is
//     *not* required to produce identical sequences across implementations).
//   * 64 bits of state, 32 bits of output, passes statistical test suites,
//     and is ~3x cheaper than mt19937 on ARM.
//   * Independent streams via a per-stream increment make it safe to give
//     each module (init, shuffling, sampling) its own generator.
#pragma once

#include <cmath>
#include <cstdint>

#include "lumen/common.h"

namespace lumen {

class Pcg32 {
 public:
  explicit Pcg32(u64 seed = 0x853c49e6748fea9bULL, u64 stream = 1)
      : state_(0), inc_((stream << 1u) | 1u) {
    next_u32();
    state_ += seed;
    next_u32();
  }

  u32 next_u32() {
    u64 old = state_;
    state_ = old * 6364136223846793005ULL + inc_;
    u32 xorshifted = static_cast<u32>(((old >> 18u) ^ old) >> 27u);
    u32 rot = static_cast<u32>(old >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
  }

  // Uniform in [0, 1). 24-bit mantissa: exact, and never returns 1.0.
  float uniform() { return static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f); }

  float uniform(float lo, float hi) { return lo + (hi - lo) * uniform(); }

  int uniform_int(int lo, int hi_inclusive) {
    u32 span = static_cast<u32>(hi_inclusive - lo + 1);
    // Debiased modulo via rejection (span is tiny here, so this is cheap).
    u32 limit = 0xFFFFFFFFu - (0xFFFFFFFFu % span);
    u32 r;
    do {
      r = next_u32();
    } while (r >= limit);
    return lo + static_cast<int>(r % span);
  }

  // Standard normal via Box-Muller (polar form, Marsaglia 1964).
  // Rejected samples are re-drawn so the result is exact to float precision.
  float normal() {
    float u, v, s;
    do {
      u = uniform() * 2.0f - 1.0f;
      v = uniform() * 2.0f - 1.0f;
      s = u * u + v * v;
    } while (s >= 1.0f || s == 0.0f);
    return u * std::sqrt(-2.0f * std::log(s) / s);
  }

  float normal(float mean, float std) { return mean + std * normal(); }

  void shuffle(int* idx, int n) {
    for (int i = n - 1; i > 0; --i) {
      int j = uniform_int(0, i);
      int t = idx[i];
      idx[i] = idx[j];
      idx[j] = t;
    }
  }

  u64 state() const { return state_; }
  void set_state(u64 s) { state_ = s; }

 private:
  u64 state_;
  u64 inc_;
};

// Weight initialisation schemes. Both are documented in docs/MATH_FOUNDATIONS.md.
namespace init {
// He et al. (2015): Var[w] = 2 / fan_in, for ReLU-family non-linearities.
inline float he_std(int fan_in) { return std::sqrt(2.0f / static_cast<float>(fan_in)); }
// Glorot & Bengio (2010): Var[w] = 2 / (fan_in + fan_out), for tanh/softmax paths.
inline float glorot_std(int fan_in, int fan_out) {
  return std::sqrt(2.0f / static_cast<float>(fan_in + fan_out));
}
}  // namespace init

}  // namespace lumen
