// PROJECT LUMEN AI — core/include/lumen/cognition.h
// Phase 8: memory and reasoning *mechanisms*, with measurements attached.
//
// What this module is:
//   * an external long-term memory with cosine retrieval (a vector index),
//   * a bounded working memory with hybrid recency/similarity recall,
//   * a knowledge graph with forward chaining over declared transitive rules,
//   * uncertainty estimators (entropy, margin, ECE, AUROC) and temperature
//     scaling fitted on held-out data,
//   * a retrieval-augmented evaluation harness that measures whether retrieved
//     context actually reduces next-token loss.
//
// What this module is NOT:
//   * not semantic memory. The embedder is the mean of the model's *token*
//     embeddings, so it represents lexical co-occurrence, not meaning; word
//     order and negation are invisible to it. `Embedder` documents this and the
//     retrieval experiment reports self-retrieval accuracy so the limitation is
//     visible in numbers rather than hidden in prose.
//   * not reasoning in the human sense. The knowledge graph is a small datalog
//     subset: it derives facts that are logically entailed by transitive rules,
//     which is verifiable and useful, but it is a rule engine, not a thinker.
#pragma once

#include <array>
#include <unordered_map>
#include <cstdint>
#include <string>
#include <vector>

#include "lumen/dataset.h"
#include "lumen/layers.h"
#include "lumen/tokenizer.h"

namespace lumen {

// ---------------------------------------------------------------------------
// Embedding: mean of token embeddings, L2-normalised.
// ---------------------------------------------------------------------------
class Embedder {
 public:
  Embedder(const LumenLiteModel& model, const ByteBpeTokenizer& tok)
      : model_(model), tok_(tok) {}

  // Mean-pooled embedding of `text`. Empty text yields the zero vector.
  std::vector<float> embed(const std::string& text) const;
  // Same, from token ids (avoids re-tokenising when the caller has them).
  std::vector<float> embed_ids(const std::vector<int>& ids) const;
  int dim() const { return model_.cfg.d_model; }

 private:
  const LumenLiteModel& model_;
  const ByteBpeTokenizer& tok_;
};

double cosine(const std::vector<float>& a, const std::vector<float>& b);

// ---------------------------------------------------------------------------
// Long-term memory
// ---------------------------------------------------------------------------
struct MemoryHit {
  int id = -1;
  double score = 0.0;
  std::string payload;
  std::string tag;
};

class VectorMemory {
 public:
  int add(std::vector<float> vec, std::string payload, std::string tag = "");
  // Brute-force cosine search, O(N * d). Documented as such: an ANN index is a
  // roadmap item, and at a few thousand entries the brute-force path is faster
  // than maintaining an index on a phone.
  std::vector<MemoryHit> search(const std::vector<float>& query, int k) const;
  int size() const { return static_cast<int>(items_.size()); }
  int dim() const { return dim_; }
  void clear();
  void save(const std::string& path) const;
  void load(const std::string& path);

 private:
  struct Item {
    std::vector<float> vec;
    std::string payload;
    std::string tag;
  };
  std::vector<Item> items_;
  int dim_ = 0;
};

// ---------------------------------------------------------------------------
// Lexical retrieval (BM25) over token unigrams and bigrams.
//
// A dense mean-pooled embedding cannot see word order or rare terms; BM25 can,
// because it scores exact term matches weighted by inverse document frequency.
// Having both lets the retrieval experiment compare them on the same data
// instead of assuming the neural-looking option is better.
class LexicalIndex {
 public:
  void build(const TokenDataset& corpus, int chunk_len);
  std::vector<MemoryHit> search(const std::vector<int>& query, int k) const;
  int size() const { return static_cast<int>(docs_.size()); }
  int chunk_len() const { return chunk_len_; }

 private:
  struct Doc {
    std::vector<std::pair<u64, int>> tf;  // (term, count), sorted by term
    int length = 0;
  };
  std::vector<Doc> docs_;
  std::unordered_map<u64, int> df_;
  int chunk_len_ = 0;
  double avg_len_ = 0.0;
};

// ---------------------------------------------------------------------------
// Working memory: small, bounded, recency-aware.
// ---------------------------------------------------------------------------
class WorkingMemory {
 public:
  explicit WorkingMemory(int capacity) : capacity_(capacity) {
    LUMEN_CHECK(capacity > 0, "working memory capacity must be positive");
  }
  // Inserts an item; evicts the least-recently-used slot when full.
  int push(std::vector<float> vec, std::string payload);
  // score = similarity_weight * cosine + recency_weight * exp(-age/decay)
  // Recalling counts as a use: returned slots have their recency timestamp
  // bumped, which is what makes LRU eviction meaningful (non-const on purpose).
  std::vector<MemoryHit> recall(const std::vector<float>& query, int k,
                                double similarity_weight = 0.7,
                                double recency_decay = 8.0);
  int size() const { return static_cast<int>(slots_.size()); }
  int capacity() const { return capacity_; }
  u64 pushes() const { return pushes_; }
  u64 evictions() const { return evictions_; }

 private:
  struct Slot {
    std::vector<float> vec;
    std::string payload;
    u64 last_used = 0;
    u64 created = 0;
  };
  int capacity_;
  std::vector<Slot> slots_;
  u64 clock_ = 0;
  u64 pushes_ = 0;
  u64 evictions_ = 0;
};

// ---------------------------------------------------------------------------
// Knowledge graph + forward chaining
// ---------------------------------------------------------------------------
class KnowledgeGraph {
 public:
  void add(const std::string& subject, const std::string& relation, const std::string& object);
  void declare_transitive(const std::string& relation);
  // Saturates the graph under the declared transitive rules.
  // Returns the number of newly derived facts.
  int infer();
  bool holds(const std::string& s, const std::string& r, const std::string& o) const;
  std::vector<std::string> objects(const std::string& s, const std::string& r) const;
  std::vector<std::array<std::string, 3>> facts() const;
  int fact_count() const { return static_cast<int>(facts_.size()); }
  bool is_transitive(const std::string& r) const;

 private:
  bool has(const std::string& s, const std::string& r, const std::string& o) const;
  std::vector<std::array<std::string, 3>> facts_;
  std::vector<std::string> transitive_;
};

// ---------------------------------------------------------------------------
// Uncertainty and calibration
// ---------------------------------------------------------------------------
struct PredictionStat {
  double confidence = 0.0;  // max softmax probability
  bool correct = false;
  double loss = 0.0;        // negative log-likelihood of the true token
};

double entropy_nats(const float* logits, int n);
double top1_margin(const float* logits, int n);  // p1 - p2
// Expected calibration error over `bins` equal-width confidence bins.
double expected_calibration_error(const std::vector<PredictionStat>& stats, int bins = 10);
// AUROC of confidence as a predictor of correctness (0.5 = no information).
double auroc(const std::vector<PredictionStat>& stats);
// Grid search for a temperature that minimises NLL on held-out logits.
double fit_temperature(const std::vector<std::vector<float>>& logits,
                       const std::vector<int>& targets, double lo = 0.5, double hi = 5.0,
                       int steps = 46);

// ---------------------------------------------------------------------------
// Retrieval-augmented evaluation
// ---------------------------------------------------------------------------
// Cross-entropy (nats/token) on `window` tokens given `context` tokens, using
// only the predictions for the window span. `window` must include the target
// for the last position (length = span + 1).
double window_loss(LumenLiteModel& model, const std::vector<int>& context,
                   const std::vector<int>& window);

enum class Retriever { Dense, Lexical };

struct RetrievalExperiment {
  Retriever retriever = Retriever::Dense;
  int trials = 0;
  int context_tokens = 0;
  int window_tokens = 0;
  double mean_loss_with_retrieval = 0.0;
  double mean_loss_with_random = 0.0;
  // Baseline: the true preceding text (i.e. ordinary next-token evaluation).
  // Without this arm there is no scale for "did retrieval help?": a random
  // passage and a relevant passage can both be worse than the real local text.
  double mean_loss_with_local = 0.0;
  double mean_delta = 0.0;        // random - retrieved (positive = retrieval helps)
  double stderr_delta = 0.0;
  double self_retrieval_top1 = 0.0;           // raw mean-pooled embeddings
  double self_retrieval_top1_centered = 0.0;  // after mean-centering (see below)
  int memory_size = 0;
};

// Builds memory from `chunks` (each `chunk_len` tokens), then for `trials`
// held-out windows compares loss with a retrieved context against a randomly
// chosen context of identical length (the control).
RetrievalExperiment retrieval_experiment(LumenLiteModel& model, const ByteBpeTokenizer& tok,
                                         const TokenDataset& memory_source,
                                         const TokenDataset& eval_source, int chunk_len,
                                         int window_len, int trials, u64 seed,
                                         Retriever retriever = Retriever::Dense);

}  // namespace lumen
