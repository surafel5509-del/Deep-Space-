// PROJECT LUMEN AI — core/src/dataset.cpp
#include "lumen/dataset.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

#include "lumen/common.h"

namespace lumen {

std::string read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  LUMEN_CHECK(f.good(), "cannot open file: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

void write_file(const std::string& path, const std::string& contents) {
  std::ofstream f(path, std::ios::binary);
  LUMEN_CHECK(f.good(), "cannot write file: " + path);
  f.write(contents.data(), static_cast<std::streamsize>(contents.size()));
}

void TokenDataset::split(float val_frac, TokenDataset& train, TokenDataset& val) const {
  LUMEN_CHECK(val_frac >= 0.0f && val_frac < 1.0f, "val_frac must be in [0,1)");
  // Round the validation *count* rather than truncating the train fraction:
  // 10 tokens with val_frac 0.3f must give 3 validation tokens, and the naive
  // `int(n * (1 - 0.3f))` truncates 6.99999988 to 6.
  const int n_val = std::max(1, static_cast<int>(std::lround(tokens_.size() * val_frac)));
  const int cut = static_cast<int>(tokens_.size()) - n_val;
  train = TokenDataset(std::vector<int>(tokens_.begin(), tokens_.begin() + cut));
  val = TokenDataset(std::vector<int>(tokens_.begin() + cut, tokens_.end()));
}

Batch TokenDataset::random_batch(int batch_size, int seq_len, Pcg32& rng) const {
  LUMEN_CHECK(size() > seq_len + 1, "dataset too small for requested sequence length");
  const int max_start = size() - seq_len - 1;
  Batch b;
  b.batch = batch_size;
  b.seq = seq_len;
  b.inputs.resize(static_cast<size_t>(batch_size) * seq_len);
  b.targets.resize(static_cast<size_t>(batch_size) * seq_len);
  for (int i = 0; i < batch_size; ++i) {
    const int start = rng.uniform_int(0, max_start);
    for (int t = 0; t < seq_len; ++t) {
      b.inputs[static_cast<size_t>(i) * seq_len + t] = tokens_[start + t];
      b.targets[static_cast<size_t>(i) * seq_len + t] = tokens_[start + t + 1];
    }
  }
  return b;
}

std::vector<Batch> TokenDataset::sequential_batches(int batch_size, int seq_len) const {
  std::vector<Batch> out;
  const int stride = seq_len;  // non-overlapping windows
  const int max_start = size() - seq_len - 1;
  if (max_start <= 0) return out;
  int starts_per_batch = batch_size;
  for (int base = 0; base + seq_len + 1 <= size(); base += stride * starts_per_batch) {
    Batch b;
    b.seq = seq_len;
    for (int i = 0; i < batch_size; ++i) {
      const int start = base + i * stride;
      if (start + seq_len + 1 > size()) break;
      for (int t = 0; t < seq_len; ++t) {
        b.inputs.push_back(tokens_[start + t]);
        b.targets.push_back(tokens_[start + t + 1]);
      }
      ++b.batch;
    }
    if (b.batch > 0) out.push_back(std::move(b));
  }
  return out;
}

}  // namespace lumen
