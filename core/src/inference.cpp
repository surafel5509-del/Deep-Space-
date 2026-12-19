// PROJECT LUMEN AI — core/src/inference.cpp
// Autoregressive sampling.
//
// This is the *correct but naive* implementation: every new token re-runs the
// whole prefix. That is O(T^2) per generated token in the attention term.
// A KV cache (Phase 7 optimisation) makes it O(T) and is tracked in
// docs/ROADMAP.md. We keep the naive path as the reference implementation
// that the KV-cached version must match numerically.
#include <algorithm>
#include <cmath>

#include "lumen/layers.h"

namespace lumen {
namespace {

// Samples one token from a logits row. temperature <= 0 means greedy.
int sample_from_logits(const float* last, int V, float temperature, int top_k, Pcg32& rng) {
  if (temperature <= 1e-6f) {
    int best = 0;
    for (int v = 1; v < V; ++v)
      if (last[v] > last[best]) best = v;
    return best;
  }
  // Temperature scaling: logits / T. Higher T -> flatter distribution.
  std::vector<std::pair<float, int>> scored(V);
  const float inv_t = 1.0f / temperature;
  for (int v = 0; v < V; ++v) scored[v] = {last[v] * inv_t, v};
  const int keep = std::min(V, top_k > 0 ? top_k : V);
  std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });
  float m = scored[0].first;
  double sum = 0.0;
  std::vector<float> p(keep);
  for (int k = 0; k < keep; ++k) {
    p[k] = std::exp(scored[k].first - m);
    sum += p[k];
  }
  float u = rng.uniform() * static_cast<float>(sum);
  int pick = keep - 1;
  for (int k = 0; k < keep; ++k) {
    u -= p[k];
    if (u <= 0.0f) {
      pick = k;
      break;
    }
  }
  return scored[pick].second;
}

}  // namespace

std::vector<int> LumenLiteModel::generate(const std::vector<int>& prompt, int max_new_tokens,
                                          float temperature, int top_k, Pcg32& rng) {
  LUMEN_CHECK(!prompt.empty(), "prompt cannot be empty");
  LUMEN_CHECK(temperature >= 0.0f, "temperature must be non-negative");
  std::vector<int> seq = prompt;
  if (static_cast<int>(seq.size()) > cfg.block_size) {
    seq.erase(seq.begin(), seq.end() - cfg.block_size);
  }
  set_training(false);

  for (int i = 0; i < max_new_tokens; ++i) {
    // Feed the last <= block_size tokens; only the final position is used.
    std::vector<int> window(seq.end() - std::min<size_t>(seq.size(), cfg.block_size), seq.end());
    const int T = static_cast<int>(window.size());
    Tensor logits = forward_ids(window, 1, T);
    const float* last = logits.row(T - 1);
    const int V = logits.cols();

    int next = 0;
    if (temperature <= 1e-6f) {
      next = 0;
      for (int v = 1; v < V; ++v)
        if (last[v] > last[next]) next = v;
    } else {
      // Temperature scaling: logits / T. Higher T -> flatter distribution.
      std::vector<std::pair<float, int>> scored(V);
      const float inv_t = 1.0f / temperature;
      for (int v = 0; v < V; ++v) scored[v] = {last[v] * inv_t, v};
      const int keep = std::min(V, top_k > 0 ? top_k : V);
      std::partial_sort(scored.begin(), scored.begin() + keep, scored.end(),
                        [](const auto& a, const auto& b) { return a.first > b.first; });
      // softmax over the kept set
      float m = scored[0].first;
      double sum = 0.0;
      std::vector<float> p(keep);
      for (int k = 0; k < keep; ++k) {
        p[k] = std::exp(scored[k].first - m);
        sum += p[k];
      }
      float u = rng.uniform() * static_cast<float>(sum);
      int pick = keep - 1;
      for (int k = 0; k < keep; ++k) {
        u -= p[k];
        if (u <= 0.0f) {
          pick = k;
          break;
        }
      }
      next = scored[pick].second;
    }
    seq.push_back(next);
  }
  return seq;
}

std::vector<int> LumenLiteModel::generate_cached(const std::vector<int>& prompt,
                                                 int max_new_tokens, float temperature,
                                                 int top_k, Pcg32& rng) {
  LUMEN_CHECK(!prompt.empty(), "prompt cannot be empty");
  LUMEN_CHECK(temperature >= 0.0f, "temperature must be non-negative");
  set_training(false);

  const int cap = cfg.block_size;
  KvCache cache;
  init_kv_cache(cache, cfg, cap);

  // The absolute positional table only covers `block_size` slots, so the
  // context is a sliding window. Cache rows are the positions *within* the
  // current window*, which is exactly how the naive generator labels them.
  std::vector<int> out(prompt.end() - std::min<size_t>(prompt.size(), cap), prompt.end());
  int pos = 0;
  Tensor logits;
  for (int tok : out) logits = forward_token(tok, pos++, cache);

  const int V = logits.cols();
  for (int i = 0; i < max_new_tokens; ++i) {
    if (pos == cap) {
      // The window is full. A learned-absolute-position model cannot keep using
      // the cache past this point (see the note in layers.h): every stored key
      // was computed with pos_emb[p], and after a shift p changes for all of
      // them, so they have to be recomputed.
      //
      // Recompute them with ONE batched forward over the window per step rather
      // than `cap` single-token steps. Same arithmetic, different loop shape:
      // the logits agree with the naive path to ~1e-7 and the emitted tokens
      // are identical (see test_kv_cache).
      for (; i < max_new_tokens; ++i) {
        const std::vector<int> window(out.end() - cap, out.end());
        const Tensor logits_w = forward_ids(window, 1, cap);  // (1, cap, V)
        const int next = sample_from_logits(logits_w.row(cap - 1), V, temperature, top_k, rng);
        out.push_back(next);
      }
      return out;
    }
    const int next = sample_from_logits(logits.row(0), V, temperature, top_k, rng);
    out.push_back(next);
    logits = forward_token(next, pos++, cache);
  }
  return out;
}

}  // namespace lumen
