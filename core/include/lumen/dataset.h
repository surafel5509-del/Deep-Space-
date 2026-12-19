// PROJECT LUMEN AI — core/include/lumen/dataset.h
// Token streams, deterministic batching, and train/validation splits.
//
// A language-modelling sample is a window of `seq_len + 1` tokens; the first
// `seq_len` are inputs and the same window shifted by one is the target.
#pragma once

#include <string>
#include <vector>

#include "lumen/rng.h"

namespace lumen {

struct Batch {
  std::vector<int> inputs;   // [batch * seq]
  std::vector<int> targets;  // [batch * seq]
  int batch = 0;
  int seq = 0;
  int tokens() const { return batch * seq; }
};

std::string read_file(const std::string& path);
void write_file(const std::string& path, const std::string& contents);

class TokenDataset {
 public:
  TokenDataset() = default;
  explicit TokenDataset(std::vector<int> tokens) : tokens_(std::move(tokens)) {}

  const std::vector<int>& tokens() const { return tokens_; }
  int size() const { return static_cast<int>(tokens_.size()); }
  // Windows available at a given sequence length (drop-last semantics).
  int num_windows(int seq_len) const { return size() > seq_len ? (size() - 1) / seq_len : 0; }

  // Deterministic split: the first (1 - val_frac) of tokens train, the rest
  // validate. Chronological splitting avoids validation leakage from
  // overlapping windows, which random splitting would introduce.
  void split(float val_frac, TokenDataset& train, TokenDataset& val) const;

  // Random window sampler with replacement (uniform over window starts).
  Batch random_batch(int batch_size, int seq_len, Pcg32& rng) const;
  // Sequential iterator over all windows in order: used for validation so
  // the metric is comparable across steps and runs.
  std::vector<Batch> sequential_batches(int batch_size, int seq_len) const;

 private:
  std::vector<int> tokens_;
};

}  // namespace lumen
