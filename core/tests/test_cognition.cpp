// PROJECT LUMEN AI — core/tests/test_cognition.cpp
// The cognitive modules are mechanisms; these tests pin down exactly what they
// guarantee, and the retrieval test asserts the *honest* outcome (an experiment
// with a control), not a flattering one.
#include <cmath>

#include "lumen/cognition.h"
#include "lumen/ops.h"
#include "test_framework.h"

using namespace lumen;

namespace {
LumenLiteConfig cog_cfg() {
  LumenLiteConfig c;
  c.vocab_size = 64;
  c.d_model = 16;
  c.n_heads = 2;
  c.n_layers = 1;
  c.block_size = 16;
  c.dropout = 0.0f;
  return c;
}
}  // namespace

// ---------------------------------------------------------------- embeddings
TEST(embedder_is_l2_normalised_and_order_insensitive) {
  LumenLiteConfig cfg = cog_cfg();
  Pcg32 rng(61, 1);
  LumenLiteModel model(cfg, rng);
  ByteBpeTokenizer tok;
  tok.train("the quick brown fox jumps over the lazy dog and the cat", 300);
  Embedder emb(model, tok);

  const auto v = emb.embed("the quick brown fox");
  double norm = 0.0;
  for (float x : v) norm += static_cast<double>(x) * x;
  CHECK_NEAR(std::sqrt(norm), 1.0, 1e-5);
  CHECK(static_cast<int>(v.size()) == cfg.d_model);

  // Mean pooling is order-blind. This is a documented limitation, asserted here
  // so it can never be silently "fixed" into a claim of semantic embedding.
  const auto a = emb.embed("the quick brown fox");
  const auto b = emb.embed("fox brown quick the");
  CHECK_NEAR(cosine(a, b), 1.0, 1e-5);
}

TEST(cosine_handles_degenerate_inputs) {
  CHECK_NEAR(cosine({1, 0}, {1, 0}), 1.0, 1e-6);
  CHECK_NEAR(cosine({1, 0}, {0, 1}), 0.0, 1e-6);
  CHECK_NEAR(cosine({1, 0}, {-1, 0}), -1.0, 1e-6);
  CHECK_NEAR(cosine({0, 0}, {1, 0}), 0.0, 1e-6);   // zero vector: no direction
  CHECK_NEAR(cosine({1}, {1, 2}), 0.0, 1e-6);      // dim mismatch
}

// ------------------------------------------------------------- vector memory
TEST(vector_memory_retrieves_nearest_neighbour) {
  VectorMemory mem;
  mem.add({1.0f, 0.0f, 0.0f}, "north", "a");
  mem.add({0.0f, 1.0f, 0.0f}, "east", "b");
  mem.add({0.9f, 0.1f, 0.0f}, "north-ish", "c");
  const auto hits = mem.search({1.0f, 0.05f, 0.0f}, 2);
  CHECK(hits.size() == 2);
  CHECK(hits[0].payload == "north" || hits[0].payload == "north-ish");
  CHECK(hits[0].score >= hits[1].score);
  CHECK(mem.size() == 3);
}

TEST(vector_memory_save_load_roundtrip) {
  VectorMemory mem;
  mem.add({0.5f, -0.5f}, "first", "t1");
  mem.add({0.25f, 0.75f}, "second", "t2");
  const std::string path = "test_memory_tmp.txt";
  mem.save(path);
  VectorMemory loaded;
  loaded.load(path);
  CHECK(loaded.size() == 2);
  const auto hits = loaded.search({0.5f, -0.5f}, 1);
  CHECK(hits.size() == 1 && hits[0].payload == "first" && hits[0].tag == "t1");
  std::remove(path.c_str());
}

// ---------------------------------------------------------- working memory
TEST(working_memory_is_bounded_and_evicts_lru) {
  WorkingMemory wm(3);
  wm.push({1, 0, 0}, "one");
  wm.push({0, 1, 0}, "two");
  wm.push({0, 0, 1}, "three");
  CHECK(wm.size() == 3);
  // Touch "one" so "two" becomes the least recently used.
  wm.recall({1, 0, 0}, 1);
  wm.push({1, 1, 1}, "four");
  CHECK(wm.size() == 3);
  CHECK(wm.evictions() == 1);
  const auto hits = wm.recall({0, 1, 0}, 3);  // "two" should be gone
  for (const auto& h : hits) CHECK(h.payload != "two");
}

TEST(working_memory_recall_prefers_similarity) {
  WorkingMemory wm(8);
  wm.push({1, 0}, "similar");
  for (int i = 0; i < 5; ++i) wm.push({0, 1}, "recent-different");
  // Similarity weight is high, so the older but similar item should win.
  const auto hits = wm.recall({1, 0}, 1, /*similarity_weight=*/0.9);
  CHECK(hits.size() == 1 && hits[0].payload == "similar");
}

// ------------------------------------------------------------ knowledge graph
TEST(knowledge_graph_transitive_inference) {
  KnowledgeGraph kg;
  kg.declare_transitive("part_of");
  kg.add("finger", "part_of", "hand");
  kg.add("hand", "part_of", "arm");
  kg.add("arm", "part_of", "body");
  CHECK(!kg.holds("finger", "part_of", "arm"));
  const int derived = kg.infer();
  CHECK(derived == 3);  // finger->arm, hand->body, finger->body
  CHECK(kg.holds("finger", "part_of", "arm"));
  CHECK(kg.holds("finger", "part_of", "body"));
  CHECK(kg.holds("hand", "part_of", "body"));
  // Non-transitive relations must not be chained.
  kg.add("alice", "knows", "bob");
  kg.add("bob", "knows", "carol");
  kg.infer();
  CHECK(!kg.holds("alice", "knows", "carol"));
}

TEST(knowledge_graph_inference_is_idempotent) {
  KnowledgeGraph kg;
  kg.declare_transitive("part_of");
  kg.add("a", "part_of", "b");
  kg.add("b", "part_of", "c");
  kg.infer();
  const int after_first = kg.fact_count();
  CHECK(kg.infer() == 0);  // nothing new the second time
  CHECK(kg.fact_count() == after_first);
}

TEST(knowledge_graph_handles_cycles_without_diverging) {
  KnowledgeGraph kg;
  kg.declare_transitive("next_to");
  kg.add("a", "next_to", "b");
  kg.add("b", "next_to", "c");
  kg.add("c", "next_to", "a");
  kg.infer();
  CHECK(kg.holds("a", "next_to", "c"));
  CHECK(kg.fact_count() <= 9);  // 3 nodes -> at most 9 directed facts
}

// --------------------------------------------------------------- uncertainty
TEST(entropy_is_zero_for_a_certain_prediction) {
  const std::vector<float> peaked{100.0f, -100.0f, -100.0f};
  CHECK_NEAR(entropy_nats(peaked.data(), 3), 0.0, 1e-6);
  const std::vector<float> uniform{0.0f, 0.0f, 0.0f, 0.0f};
  CHECK_NEAR(entropy_nats(uniform.data(), 4), std::log(4.0), 1e-6);
}

TEST(auroc_detects_confidence_ordering) {
  // Perfectly ordered: confident predictions are right, unsure ones are wrong.
  std::vector<PredictionStat> good;
  for (int i = 0; i < 10; ++i) good.push_back({0.5 + 0.05 * i, i >= 5, 0.0});
  CHECK_NEAR(auroc(good), 1.0, 1e-6);

  // Inverted: the model is confidently wrong.
  std::vector<PredictionStat> bad;
  for (int i = 0; i < 10; ++i) bad.push_back({0.5 + 0.05 * i, i < 5, 0.0});
  CHECK_NEAR(auroc(bad), 0.0, 1e-6);

  // Uninformative: all confidences equal.
  std::vector<PredictionStat> flat(10, {0.8, true, 0.0});
  CHECK_NEAR(auroc(flat), 0.5, 1e-6);
}

TEST(expected_calibration_error_is_zero_when_perfectly_calibrated) {
  std::vector<PredictionStat> stats;
  // 10 items at confidence 0.7, exactly 7 correct -> ECE 0.
  for (int i = 0; i < 10; ++i) stats.push_back({0.7, i < 7, 0.0});
  CHECK_NEAR(expected_calibration_error(stats, 10), 0.0, 1e-6);
  // All confident, all wrong -> ECE ~ confidence.
  std::vector<PredictionStat> over;
  for (int i = 0; i < 10; ++i) over.push_back({0.9, false, 0.0});
  CHECK_NEAR(expected_calibration_error(over, 10), 0.9, 1e-6);
}

TEST(temperature_scaling_recovers_a_known_temperature) {
  // Construct data whose *true* temperature is 2: targets are drawn from
  // softmax(z / 2), so the maximum-likelihood temperature is 2. Fitting a
  // temperature on data generated with a different temperature must recover it,
  // otherwise the calibration numbers reported elsewhere would be meaningless.
  Pcg32 rng(62, 1);
  const double t_true = 2.0;
  std::vector<std::vector<float>> logits;
  std::vector<int> targets;
  for (int trial = 0; trial < 3000; ++trial) {
    std::vector<float> row(4);
    for (float& v : row) v = rng.normal();
    // sample from softmax(z / t_true)
    double sum = 0.0;
    std::vector<double> p(4);
    for (int i = 0; i < 4; ++i) {
      p[i] = std::exp(row[i] / t_true);
      sum += p[i];
    }
    double u = rng.uniform() * sum;
    int y = 3;
    for (int i = 0; i < 4; ++i) {
      u -= p[i];
      if (u <= 0.0) {
        y = i;
        break;
      }
    }
    logits.push_back(row);
    targets.push_back(y);
  }
  const double t = fit_temperature(logits, targets, 0.5, 5.0, 46);
  std::printf("      fitted temperature %.2f for data generated at T=%.0f\n", t, t_true);
  CHECK_NEAR(t, t_true, 0.35);
}

// ------------------------------------------------------- retrieval experiment
TEST(retrieval_experiment_runs_with_a_control) {
  ByteBpeTokenizer tok;
  // A corpus with repeated structure, so retrieval has something to find.
  std::string text;
  for (int i = 0; i < 40; ++i) text += "alpha beta gamma delta epsilon zeta eta theta ";
  tok.train(text, 300);

  // The model's vocabulary must cover the tokenizer's: build it afterwards.
  LumenLiteConfig cfg = cog_cfg();
  cfg.vocab_size = tok.vocab_size();
  Pcg32 rng(63, 1);
  LumenLiteModel model(cfg, rng);
  TokenDataset full(tok.encode(text));
  TokenDataset mem, ev;
  full.split(0.5f, mem, ev);

  const auto r = retrieval_experiment(model, tok, mem, ev, /*chunk=*/4, /*window=*/4,
                                      /*trials=*/8, /*seed=*/7);
  CHECK(r.trials > 0);
  CHECK(r.memory_size > 0);
  CHECK(r.self_retrieval_top1 >= 0.0 && r.self_retrieval_top1 <= 1.0);
  // The experiment must report finite numbers on both arms; it makes no claim
  // that retrieval helps on an untrained model.
  CHECK(std::isfinite(r.mean_loss_with_retrieval));
  CHECK(std::isfinite(r.mean_loss_with_random));
  CHECK(std::isfinite(r.mean_delta));
  std::printf("      retrieval delta %+.4f nats (se %.4f), self-retrieval %.0f%%\n",
              r.mean_delta, r.stderr_delta, 100 * r.self_retrieval_top1);
}

TEST(window_loss_matches_full_sequence_loss_without_context) {
  LumenLiteConfig cfg = cog_cfg();
  Pcg32 rng(64, 1);
  LumenLiteModel model(cfg, rng);
  model.set_training(false);
  const std::vector<int> ids{3, 5, 7, 9, 11, 13};  // 6 tokens -> 5 predictions
  // With empty context, window_loss must equal a hand-computed per-position
  // cross entropy over the same span.
  const double a = window_loss(model, {}, ids);
  const Tensor logits = model.forward_ids(ids, 1, static_cast<int>(ids.size()));
  double total = 0.0;
  for (int i = 0; i < 5; ++i) {
    const float* z = logits.row(i);
    total += static_cast<double>(logsumexp(z, logits.cols())) - z[ids[i + 1]];
  }
  const double b = total / 5.0;
  CHECK_NEAR(a, b, 1e-5);
}
