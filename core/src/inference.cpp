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

}  // namespace lumen
