// PROJECT LUMEN AI — core/src/cognition.cpp
#include "lumen/cognition.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "lumen/ops.h"

namespace lumen {
namespace {
constexpr const char* kMemoryHeader = "lumen-memory 1";
}

// ---------------------------------------------------------------------------
// Embedder
// ---------------------------------------------------------------------------
std::vector<float> Embedder::embed_ids(const std::vector<int>& ids) const {
  const int d = model_.cfg.d_model;
  std::vector<float> v(static_cast<size_t>(d), 0.0f);
  if (ids.empty()) return v;
  const Tensor& table = model_.tok_emb.table;
  for (int id : ids) {
    if (id < 0 || id >= table.rows()) continue;
    const float* row = table.row(id);
    for (int j = 0; j < d; ++j) v[j] += row[j];
  }
  double norm = 0.0;
  for (float x : v) norm += static_cast<double>(x) * x;
  norm = std::sqrt(norm);
  if (norm > 0)
    for (float& x : v) x = static_cast<float>(x / norm);
  return v;
}

std::vector<float> Embedder::embed(const std::string& text) const {
  return embed_ids(tok_.encode(text));
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) return 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (na <= 0 || nb <= 0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

// ---------------------------------------------------------------------------
// VectorMemory
// ---------------------------------------------------------------------------
int VectorMemory::add(std::vector<float> vec, std::string payload, std::string tag) {
  LUMEN_CHECK(!vec.empty(), "cannot store an empty embedding");
  if (dim_ == 0) dim_ = static_cast<int>(vec.size());
  LUMEN_CHECK(static_cast<int>(vec.size()) == dim_, "embedding dimension mismatch");
  items_.push_back({std::move(vec), std::move(payload), std::move(tag)});
  return static_cast<int>(items_.size()) - 1;
}

std::vector<MemoryHit> VectorMemory::search(const std::vector<float>& query, int k) const {
  std::vector<MemoryHit> hits;
  hits.reserve(items_.size());
  for (size_t i = 0; i < items_.size(); ++i) {
    MemoryHit h;
    h.id = static_cast<int>(i);
    h.score = cosine(query, items_[i].vec);
    h.payload = items_[i].payload;
    h.tag = items_[i].tag;
    hits.push_back(std::move(h));
  }
  const int keep = std::max(0, std::min<int>(k, static_cast<int>(hits.size())));
  std::partial_sort(hits.begin(), hits.begin() + keep, hits.end(),
                    [](const MemoryHit& a, const MemoryHit& b) { return a.score > b.score; });
  hits.resize(keep);
  return hits;
}

void VectorMemory::clear() {
  items_.clear();
  dim_ = 0;
}

void VectorMemory::save(const std::string& path) const {
  std::ofstream f(path);
  LUMEN_CHECK(f.good(), "cannot write memory: " + path);
  f << kMemoryHeader << ' ' << dim_ << ' ' << items_.size() << '\n';
  for (const Item& it : items_) {
    f << it.vec.size();
    for (float v : it.vec) f << ' ' << v;
    f << '\t' << it.tag << '\t' << it.payload << '\n';
  }
}

void VectorMemory::load(const std::string& path) {
  std::ifstream f(path);
  LUMEN_CHECK(f.good(), "cannot read memory: " + path);
  std::string header;
  int dim = 0, count = 0;
  std::getline(f, header);
  {
    std::istringstream hs(header);
    std::string magic;
    hs >> magic >> dim >> count;
    LUMEN_CHECK(magic == "lumen-memory", "not a LUMEN memory file");
  }
  clear();
  dim_ = dim;
  std::string line;
  while (std::getline(f, line) && static_cast<int>(items_.size()) < count) {
    const size_t tab1 = line.find('\t');
    const size_t tab2 = line.find('\t', tab1 + 1);
    LUMEN_CHECK(tab1 != std::string::npos && tab2 != std::string::npos, "corrupt memory line");
    Item it;
    it.tag = line.substr(tab1 + 1, tab2 - tab1 - 1);
    it.payload = line.substr(tab2 + 1);
    std::istringstream vs(line.substr(0, tab1));
    int n = 0;
    vs >> n;
    it.vec.resize(n);
    for (int i = 0; i < n; ++i) vs >> it.vec[i];
    items_.push_back(std::move(it));
  }
}

// ---------------------------------------------------------------------------
// LexicalIndex (BM25)
// ---------------------------------------------------------------------------
namespace {
u64 term_of(int a) { return static_cast<u64>(a) | (1ULL << 63); }  // unigram tag
u64 term_of(int a, int b) {
  return (static_cast<u64>(static_cast<u32>(a)) << 32) | static_cast<u32>(b);
}
}  // namespace

void LexicalIndex::build(const TokenDataset& corpus, int chunk_len) {
  LUMEN_CHECK(chunk_len > 0, "chunk_len must be positive");
  docs_.clear();
  df_.clear();
  chunk_len_ = chunk_len;
  const std::vector<int>& t = corpus.tokens();
  size_t total_len = 0;
  for (size_t start = 0; start + static_cast<size_t>(chunk_len) <= t.size();
       start += static_cast<size_t>(chunk_len)) {
    std::unordered_map<u64, int> counts;
    for (int i = 0; i < chunk_len; ++i) {
      const int tok = t[start + static_cast<size_t>(i)];
      counts[term_of(tok)] += 1;
      if (i + 1 < chunk_len) counts[term_of(tok, t[start + static_cast<size_t>(i) + 1])] += 1;
    }
    Doc d;
    d.length = chunk_len;
    d.tf.assign(counts.begin(), counts.end());
    std::sort(d.tf.begin(), d.tf.end());
    for (const auto& kv : d.tf) df_[kv.first] += 1;
    total_len += static_cast<size_t>(chunk_len);
    docs_.push_back(std::move(d));
  }
  avg_len_ = docs_.empty() ? 0.0 : static_cast<double>(total_len) / docs_.size();
}

std::vector<MemoryHit> LexicalIndex::search(const std::vector<int>& query, int k) const {
  std::vector<MemoryHit> hits;
  if (docs_.empty() || query.empty()) return hits;
  // Query terms, deduplicated (BM25 ranks a document by distinct query terms).
  std::vector<u64> terms;
  for (size_t i = 0; i < query.size(); ++i) {
    terms.push_back(term_of(query[i]));
    if (i + 1 < query.size()) terms.push_back(term_of(query[i], query[i + 1]));
  }
  std::sort(terms.begin(), terms.end());
  terms.erase(std::unique(terms.begin(), terms.end()), terms.end());

  const double k1 = 1.2, b = 0.75;
  const double N = static_cast<double>(docs_.size());
  std::vector<double> idf(terms.size(), 0.0);
  for (size_t i = 0; i < terms.size(); ++i) {
    auto it = df_.find(terms[i]);
    const double df = it == df_.end() ? 0.0 : it->second;
    idf[i] = std::log(1.0 + (N - df + 0.5) / (df + 0.5));
  }

  for (size_t d = 0; d < docs_.size(); ++d) {
    const Doc& doc = docs_[d];
    double score = 0.0;
    for (size_t i = 0; i < terms.size(); ++i) {
      // binary search the sorted (term, tf) list
      auto lo = std::lower_bound(doc.tf.begin(), doc.tf.end(), terms[i],
                                 [](const std::pair<u64, int>& e, u64 v) { return e.first < v; });
      if (lo == doc.tf.end() || lo->first != terms[i]) continue;
      const double f = lo->second;
      const double denom = f + k1 * (1.0 - b + b * doc.length / avg_len_);
      score += idf[i] * (f * (k1 + 1.0)) / denom;
    }
    if (score <= 0.0) continue;
    MemoryHit h;
    h.id = static_cast<int>(d);
    h.score = score;
    h.tag = std::to_string(static_cast<size_t>(d) * static_cast<size_t>(chunk_len_));
    hits.push_back(std::move(h));
  }
  const int keep = std::max(0, std::min<int>(k, static_cast<int>(hits.size())));
  std::partial_sort(hits.begin(), hits.begin() + keep, hits.end(),
                    [](const MemoryHit& a, const MemoryHit& b) { return a.score > b.score; });
  hits.resize(keep);
  return hits;
}

// ---------------------------------------------------------------------------
// WorkingMemory
// ---------------------------------------------------------------------------
int WorkingMemory::push(std::vector<float> vec, std::string payload) {
  ++pushes_;
  ++clock_;
  if (static_cast<int>(slots_.size()) < capacity_) {
    slots_.push_back({std::move(vec), std::move(payload), clock_, clock_});
    return static_cast<int>(slots_.size()) - 1;
  }
  // Evict least-recently-used: this is what bounds the memory, and it is the
  // reason a working memory is useful at all on a 4 GB device.
  size_t victim = 0;
  for (size_t i = 1; i < slots_.size(); ++i)
    if (slots_[i].last_used < slots_[victim].last_used) victim = i;
  slots_[victim] = {std::move(vec), std::move(payload), clock_, clock_};
  ++evictions_;
  return static_cast<int>(victim);
}

std::vector<MemoryHit> WorkingMemory::recall(const std::vector<float>& query, int k,
                                             double similarity_weight, double recency_decay) {
  LUMEN_CHECK(similarity_weight >= 0.0 && similarity_weight <= 1.0,
              "similarity_weight must be in [0,1]");
  std::vector<MemoryHit> hits;
  hits.reserve(slots_.size());
  for (size_t i = 0; i < slots_.size(); ++i) {
    const double sim = cosine(query, slots_[i].vec);
    const double age = static_cast<double>(clock_ - slots_[i].last_used);
    const double rec = std::exp(-age / std::max(1e-6, recency_decay));
    MemoryHit h;
    h.id = static_cast<int>(i);
    h.score = similarity_weight * sim + (1.0 - similarity_weight) * rec;
    h.payload = slots_[i].payload;
    hits.push_back(std::move(h));
  }
  const int keep = std::max(0, std::min<int>(k, static_cast<int>(hits.size())));
  std::partial_sort(hits.begin(), hits.begin() + keep, hits.end(),
                    [](const MemoryHit& a, const MemoryHit& b) { return a.score > b.score; });
  hits.resize(keep);
  ++clock_;
  for (const MemoryHit& h : hits) slots_[static_cast<size_t>(h.id)].last_used = clock_;
  return hits;
}

// ---------------------------------------------------------------------------
// KnowledgeGraph
// ---------------------------------------------------------------------------
void KnowledgeGraph::add(const std::string& s, const std::string& r, const std::string& o) {
  if (!has(s, r, o)) facts_.push_back({s, r, o});
}

void KnowledgeGraph::declare_transitive(const std::string& relation) {
  if (std::find(transitive_.begin(), transitive_.end(), relation) == transitive_.end())
    transitive_.push_back(relation);
}

bool KnowledgeGraph::is_transitive(const std::string& r) const {
  return std::find(transitive_.begin(), transitive_.end(), r) != transitive_.end();
}

bool KnowledgeGraph::holds(const std::string& s, const std::string& r,
                           const std::string& o) const {
  return has(s, r, o);
}

bool KnowledgeGraph::has(const std::string& s, const std::string& r,
                         const std::string& o) const {
  for (const auto& f : facts_)
    if (f[0] == s && f[1] == r && f[2] == o) return true;
  return false;
}

std::vector<std::string> KnowledgeGraph::objects(const std::string& s,
                                                 const std::string& r) const {
  std::vector<std::string> out;
  for (const auto& f : facts_)
    if (f[0] == s && f[1] == r) out.push_back(f[2]);
  return out;
}

std::vector<std::array<std::string, 3>> KnowledgeGraph::facts() const { return facts_; }

int KnowledgeGraph::infer() {
  // Semi-naive forward chaining: repeat until no new fact is derived.
  //   P(a,c) :- P(a,b), P(b,c)      for every relation declared transitive
  // The fixpoint terminates because each round must add at least one fact;
  // the number of derivable facts is bounded by |E|^2 * |relations|.
  const int before = fact_count();
  bool changed = true;
  int rounds = 0;
  while (changed) {
    changed = false;
    ++rounds;
    LUMEN_CHECK(rounds < 64, "inference did not converge (cycle in rules?)");
    std::vector<std::array<std::string, 3>> derived;
    for (const std::string& rel : transitive_) {
      std::vector<std::array<std::string, 3>> edges;
      for (const auto& f : facts_)
        if (f[1] == rel) edges.push_back(f);
      // join on the object of one edge and the subject of another
      std::unordered_map<std::string, std::vector<std::string>> from;  // subject -> objects
      std::unordered_map<std::string, std::vector<std::string>> into;  // object -> subjects
      for (const auto& e : edges) {
        from[e[0]].push_back(e[2]);
        into[e[2]].push_back(e[0]);
      }
      for (const auto& kv : from) {
        for (const std::string& mid : kv.second) {
          auto it = from.find(mid);
          if (it == from.end()) continue;
          for (const std::string& target : it->second) {
            if (target == kv.first) continue;  // no self-loops from transitivity here
            if (!has(kv.first, rel, target)) derived.push_back({kv.first, rel, target});
          }
        }
      }
    }
    for (auto& d : derived)
      if (!has(d[0], d[1], d[2])) {
        facts_.push_back(std::move(d));
        changed = true;
      }
  }
  return fact_count() - before;
}

// ---------------------------------------------------------------------------
// Uncertainty
// ---------------------------------------------------------------------------
double entropy_nats(const float* logits, int n) {
  const float lse = logsumexp(logits, n);
  double h = 0.0;
  for (int i = 0; i < n; ++i) {
    const double p = std::exp(static_cast<double>(logits[i]) - lse);
    if (p > 0) h -= p * std::log(p);
  }
  return h;
}

double top1_margin(const float* logits, int n) {
  float first = -std::numeric_limits<float>::infinity();
  float second = first;
  for (int i = 0; i < n; ++i) {
    if (logits[i] > first) {
      second = first;
      first = logits[i];
    } else if (logits[i] > second) {
      second = logits[i];
    }
  }
  const float lse = logsumexp(logits, n);
  return std::exp(first - lse) - std::exp(second - lse);
}

double expected_calibration_error(const std::vector<PredictionStat>& stats, int bins) {
  if (stats.empty() || bins <= 0) return 0.0;
  std::vector<int> count(bins, 0);
  std::vector<double> conf_sum(bins, 0.0), correct_sum(bins, 0.0);
  for (const auto& s : stats) {
    int b = static_cast<int>(s.confidence * bins);
    b = std::max(0, std::min(bins - 1, b));
    count[b] += 1;
    conf_sum[b] += s.confidence;
    correct_sum[b] += s.correct ? 1.0 : 0.0;
  }
  double ece = 0.0;
  for (int b = 0; b < bins; ++b) {
    if (!count[b]) continue;
    const double acc = correct_sum[b] / count[b];
    const double conf = conf_sum[b] / count[b];
    ece += (static_cast<double>(count[b]) / stats.size()) * std::fabs(acc - conf);
  }
  return ece;
}

double auroc(const std::vector<PredictionStat>& stats) {
  // Rank-based AUROC with ties handled by average ranks.
  int pos = 0;
  for (const auto& s : stats) pos += s.correct ? 1 : 0;
  const int neg = static_cast<int>(stats.size()) - pos;
  if (pos == 0 || neg == 0) return 0.5;

  std::vector<size_t> order(stats.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return stats[a].confidence < stats[b].confidence;
  });
  std::vector<double> rank(stats.size());
  size_t i = 0;
  while (i < order.size()) {
    size_t j = i;
    while (j + 1 < order.size() &&
           stats[order[j + 1]].confidence == stats[order[i]].confidence)
      ++j;
    const double avg = (static_cast<double>(i) + static_cast<double>(j)) / 2.0 + 1.0;
    for (size_t k = i; k <= j; ++k) rank[order[k]] = avg;
    i = j + 1;
  }
  double rank_sum_pos = 0.0;
  for (size_t k = 0; k < stats.size(); ++k)
    if (stats[k].correct) rank_sum_pos += rank[k];
  return (rank_sum_pos - pos * (pos + 1) / 2.0) / (static_cast<double>(pos) * neg);
}

double fit_temperature(const std::vector<std::vector<float>>& logits,
                       const std::vector<int>& targets, double lo, double hi, int steps) {
  LUMEN_CHECK(logits.size() == targets.size(), "logits/targets size mismatch");
  if (logits.empty()) return 1.0;
  double best_t = 1.0;
  double best_nll = std::numeric_limits<double>::infinity();
  for (int s = 0; s < steps; ++s) {
    const double t = lo + (hi - lo) * s / std::max(1, steps - 1);
    double nll = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
      const auto& row = logits[i];
      // log-sum-exp of row/T, computed stably
      double m = -std::numeric_limits<double>::infinity();
      for (float v : row) m = std::max(m, static_cast<double>(v) / t);
      double sum = 0.0;
      for (float v : row) sum += std::exp(static_cast<double>(v) / t - m);
      nll += m + std::log(sum) - static_cast<double>(row[targets[i]]) / t;
    }
    nll /= logits.size();
    if (nll < best_nll) {
      best_nll = nll;
      best_t = t;
    }
  }
  return best_t;
}

// ---------------------------------------------------------------------------
// Retrieval experiment
// ---------------------------------------------------------------------------
double window_loss(LumenLiteModel& model, const std::vector<int>& context,
                   const std::vector<int>& window) {
  LUMEN_CHECK(window.size() >= 2, "window must contain at least one prediction");
  std::vector<int> ids = context;
  ids.insert(ids.end(), window.begin(), window.end() - 1);
  LUMEN_CHECK(static_cast<int>(ids.size()) <= model.cfg.block_size,
              "context + window exceeds the model's block size");
  const Tensor logits = model.forward_ids(ids, 1, static_cast<int>(ids.size()));
  const int V = logits.cols();
  double total = 0.0;
  int n = 0;
  for (size_t i = 0; i < window.size() - 1; ++i) {
    const int row = static_cast<int>(context.size() + i);
    const float* z = logits.row(row);
    total += static_cast<double>(logsumexp(z, V)) - z[window[i + 1]];
    ++n;
  }
  return n ? total / n : 0.0;
}

RetrievalExperiment retrieval_experiment(LumenLiteModel& model, const ByteBpeTokenizer& tok,
                                         const TokenDataset& memory_source,
                                         const TokenDataset& eval_source, int chunk_len,
                                         int window_len, int trials, u64 seed,
                                         Retriever retriever) {
  (void)tok;
  LUMEN_CHECK(chunk_len + window_len <= model.cfg.block_size,
              "context + window must fit in block_size");
  RetrievalExperiment r;
  r.retriever = retriever;
  r.context_tokens = chunk_len;
  r.window_tokens = window_len;

  const std::vector<int>& mem_tokens = memory_source.tokens();
  const std::vector<int>& eval_tokens = eval_source.tokens();

  // 1. Build the index from the *training* split only.
  Embedder emb(model, tok);
  VectorMemory mem;
  LexicalIndex lex;
  if (retriever == Retriever::Dense) {
    for (size_t start = 0; start + chunk_len <= mem_tokens.size(); start += chunk_len) {
      std::vector<int> chunk(mem_tokens.begin() + start, mem_tokens.begin() + start + chunk_len);
      mem.add(emb.embed_ids(chunk), "", std::to_string(start));
    }
    r.memory_size = mem.size();
  } else {
    lex.build(memory_source, chunk_len);
    r.memory_size = lex.size();
  }

  // 2. Sanity check on the embedder: query each of the first 50 chunks with its
  //    own first half and see whether it retrieves itself. This number bounds
  //    what retrieval *could* do, and it is reported rather than assumed.
  //
  //    Mean-pooled embeddings share a large common component (every token
  //    embedding drifts in the same direction), which inflates every cosine and
  //    hides the differences between passages. Subtracting the mean embedding
  //    is the standard remedy; both numbers are reported so the effect is
  //    measured rather than asserted.
  int probe = std::min(50, r.memory_size);
  int self_hits = 0, self_hits_centered = 0;
  if (retriever == Retriever::Lexical) {
    for (int i = 0; i < probe; ++i) {
      const std::vector<int> half(mem_tokens.begin() + static_cast<size_t>(i) * chunk_len,
                                  mem_tokens.begin() + static_cast<size_t>(i) * chunk_len +
                                      chunk_len / 2);
      const auto hits = lex.search(half, 1);
      if (!hits.empty() && hits[0].id == i) ++self_hits;
    }
    r.self_retrieval_top1 = probe ? static_cast<double>(self_hits) / probe : 0.0;
    r.self_retrieval_top1_centered = r.self_retrieval_top1;
  } else if (probe > 0) {
    // Re-embed every stored chunk once to get the mean vector, then keep the
    // centered copies for the retrieval comparison.
    std::vector<std::vector<float>> centered;
    centered.reserve(mem.size());
    std::vector<float> mean_vec(static_cast<size_t>(emb.dim()), 0.0f);
    for (int i = 0; i < mem.size(); ++i) {
      const std::vector<int> c(mem_tokens.begin() + static_cast<size_t>(i) * chunk_len,
                               mem_tokens.begin() + static_cast<size_t>(i) * chunk_len + chunk_len);
      std::vector<float> v = emb.embed_ids(c);
      for (int j = 0; j < emb.dim(); ++j) mean_vec[j] += v[j] / mem.size();
      centered.push_back(std::move(v));
    }
    for (auto& v : centered)
      for (int j = 0; j < emb.dim(); ++j) v[j] -= mean_vec[j];

    for (int i = 0; i < probe; ++i) {
      const std::vector<int> half(mem_tokens.begin() + static_cast<size_t>(i) * chunk_len,
                                  mem_tokens.begin() + static_cast<size_t>(i) * chunk_len +
                                      chunk_len / 2);
      const std::vector<float> q = emb.embed_ids(half);
      const auto raw = mem.search(q, 1);
      if (!raw.empty() && raw[0].id == i) ++self_hits;

      std::vector<float> qc = q;
      for (int j = 0; j < emb.dim(); ++j) qc[j] -= mean_vec[j];
      double best = -1e9;
      int best_id = -1;
      for (int j = 0; j < static_cast<int>(centered.size()); ++j) {
        const double score = cosine(qc, centered[static_cast<size_t>(j)]);
        if (score > best) {
          best = score;
          best_id = j;
        }
      }
      if (best_id == i) ++self_hits_centered;
    }
  }
  r.self_retrieval_top1 = probe ? static_cast<double>(self_hits) / probe : 0.0;
  r.self_retrieval_top1_centered = probe ? static_cast<double>(self_hits_centered) / probe : 0.0;

  // 3. Trial loop: identical target window, different context.
  Pcg32 rng(seed, 17);
  model.set_training(false);
  double sum_delta = 0.0, sum_delta_sq = 0.0, sum_ret = 0.0, sum_rand = 0.0, sum_local = 0.0;
  int used = 0;
  const int need = chunk_len + window_len + 1;
  if (static_cast<int>(eval_tokens.size()) < need) return r;

  for (int t = 0; t < trials; ++t) {
    const int start = rng.uniform_int(0, static_cast<int>(eval_tokens.size()) - need);
    std::vector<int> window(eval_tokens.begin() + start + chunk_len,
                            eval_tokens.begin() + start + chunk_len + window_len + 1);
    // The query is the *preceding* text — the situation a real system is in.
    std::vector<int> query(eval_tokens.begin() + start, eval_tokens.begin() + start + chunk_len);
    int rid = -1;
    if (retriever == Retriever::Lexical) {
      const auto hits = lex.search(query, 1);
      if (hits.empty()) continue;
      rid = std::stoi(hits[0].tag);
    } else {
      const std::vector<float> q = emb.embed_ids(query);
      const auto hits = mem.search(q, 1);
      if (hits.empty()) continue;
      rid = std::stoi(hits[0].tag);
    }
    std::vector<int> retrieved(mem_tokens.begin() + rid, mem_tokens.begin() + rid + chunk_len);

    // Control: a random chunk, same length, so the only difference is content.
    const int rnd_start = rng.uniform_int(0, static_cast<int>(mem_tokens.size()) - chunk_len);
    std::vector<int> random_ctx(mem_tokens.begin() + rnd_start,
                                mem_tokens.begin() + rnd_start + chunk_len);

    const double l_ret = window_loss(model, retrieved, window);
    const double l_rand = window_loss(model, random_ctx, window);
    const double l_local = window_loss(model, query, window);
    const double delta = l_rand - l_ret;  // positive => retrieval helped
    sum_ret += l_ret;
    sum_rand += l_rand;
    sum_local += l_local;
    sum_delta += delta;
    sum_delta_sq += delta * delta;
    ++used;
  }

  r.trials = used;
  if (used > 0) {
    r.mean_loss_with_retrieval = sum_ret / used;
    r.mean_loss_with_random = sum_rand / used;
    r.mean_loss_with_local = sum_local / used;
    r.mean_delta = sum_delta / used;
    if (used > 1) {
      const double var = (sum_delta_sq - used * r.mean_delta * r.mean_delta) / (used - 1);
      r.stderr_delta = std::sqrt(std::max(0.0, var) / used);
    }
  }
  return r;
}

}  // namespace lumen
