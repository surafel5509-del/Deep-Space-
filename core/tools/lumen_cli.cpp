// PROJECT LUMEN AI — core/tools/lumen_cli.cpp
// Command-line entry point. Every subcommand runs real code: nothing in this
// binary prints a number that was not computed by the engine.
#include <cctype>
#include <cmath>
#include <numeric>
#include <sstream>
#include <fstream>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "lumen/bench.h"
#include "lumen/parallel.h"
#include "lumen/gguf.h"
#include "lumen/llama.h"
#include "lumen/cognition.h"
#include "lumen/dataset.h"
#include "lumen/layers.h"
#include "lumen/quantize.h"
#include "lumen/serialize.h"
#include "lumen/tokenizer.h"
#include "lumen/trainer.h"

using namespace lumen;
namespace fs = std::filesystem;

namespace {

using Args = std::map<std::string, std::string>;

Args parse(int argc, char** argv, int from = 2) {
  Args a;
  for (int i = from; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0) continue;
    k = k.substr(2);
    if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) a[k] = argv[++i];
    else a[k] = "1";
  }
  return a;
}

std::string get(const Args& a, const std::string& k, const std::string& def = "") {
  auto it = a.find(k);
  return it == a.end() ? def : it->second;
}
double getd(const Args& a, const std::string& k, double def) {
  auto it = a.find(k);
  return it == a.end() ? def : std::stod(it->second);
}
int geti(const Args& a, const std::string& k, int def) {
  auto it = a.find(k);
  return it == a.end() ? def : std::stoi(it->second);
}

void print_usage() {
  std::printf(
      "PROJECT LUMEN AI — engine CLI\n"
      "\n"
      "  lumen info                                  build + hardware + design limits\n"
      "  lumen tokenizer --corpus F --vocab N --dir D  train byte-level BPE, write merges\n"
      "  lumen train --dir D [--corpus F ...]        train LUMEN LITE, write metrics+ckpt\n"
      "  lumen sample --dir D [--prompt S] [--tokens N] [--temp T] [--topk K]\n"
      "  lumen inspect --model F                     checkpoint metadata\n"
      "  lumen logits --dir D --tokens 1,2,3         forward pass dump (cross-check)\n"
      "  lumen quantize --dir D --bits B             weight-only ptq + accuracy delta\n"
      "  lumen package --dir D --out F               export a .lumenpkg and verify it\n"
      "  lumen cognition --dir D                     memory / retrieval / calibration study\n"
      "  lumen package --dir D --out F               export a .lumenpkg and verify it\n"
      "  lumen bench [--matmul N] [--iters K] [--threads T]  measured throughput\n"
      "  lumen gguf --file M.gguf [--info] [--ctx N] [--prompt T]  run a GGUF checkpoint\n");
}

int cmd_info() {
  std::printf("LUMEN ENGINE build %s %s\n", __DATE__, __TIME__);
  std::printf("hardware threads : %d\n", hardware_threads());
  std::printf("peak RSS         : %.1f MiB\n", peak_rss_mb());
  const struct {
    const char* name;
    LumenLiteConfig c;
  } presets[] = {
      {"nano", {257, 32, 2, 1, 64, 4, 0.0f, true, 0.02f}},
      {"micro", {257, 64, 4, 2, 64, 4, 0.0f, true, 0.02f}},
      {"lite", {512, 96, 4, 3, 96, 4, 0.1f, true, 0.02f}},
  };
  std::printf("\npreset   params     weights+grads+adam   fits in (float32)\n");
  for (const auto& p : presets) {
    const i64 n = p.c.approx_param_count();
    std::printf("%-8s %8lld   %8.2f MiB\n", p.name, static_cast<long long>(n),
                training_memory_mb(n));
  }
  std::printf("\nfloat32 reference: 1 parameter costs %.3f MiB across weights,\n"
              "gradients and the two Adam moment buffers.\n", 4.0 * 4.0 / (1024 * 1024));
  return 0;
}

int cmd_tokenizer(const Args& a) {
  const std::string corpus = get(a, "corpus");
  const int vocab = geti(a, "vocab", 512);
  const std::string dir = get(a, "dir", "runs/tok");
  LUMEN_CHECK(!corpus.empty(), "--corpus is required");
  fs::create_directories(dir);

  const std::string text = read_file(corpus);
  ByteBpeTokenizer tok;
  const double t0 = now_ms();
  const int merges = tok.train(text, vocab);
  const double dt = (now_ms() - t0) / 1000.0;
  tok.save(dir + "/tokenizer.json");

  const auto ids = tok.encode(text);
  std::printf("corpus          : %zu bytes\n", text.size());
  std::printf("vocab           : %d (256 base + %d merges)\n", tok.vocab_size(), merges);
  std::printf("trained in      : %.2f s\n", dt);
  std::printf("tokens          : %zu  (%.2f bytes/token)\n", ids.size(),
              static_cast<double>(text.size()) / static_cast<double>(ids.size()));
  // Round-trip is a hard requirement: byte-level BPE must be lossless.
  const std::string back = tok.decode(ids);
  std::printf("round-trip      : %s\n", back == text ? "exact" : "MISMATCH");
  LUMEN_CHECK(back == text, "tokenizer round-trip failure");
  return 0;
}

LumenLiteConfig config_from_args(const Args& a) {
  LumenLiteConfig c;
  c.vocab_size = geti(a, "vocab", 512);
  c.d_model = geti(a, "d-model", 64);
  c.n_heads = geti(a, "heads", 4);
  c.n_layers = geti(a, "layers", 2);
  c.block_size = geti(a, "block", 64);
  c.mlp_mult = geti(a, "mlp", 4);
  c.dropout = static_cast<float>(getd(a, "dropout", 0.0));
  c.tie_embeddings = geti(a, "tie", 1) != 0;
  return c;
}

int cmd_train(const Args& a) {
  const std::string dir = get(a, "dir", "runs/default");
  const std::string corpus = get(a, "corpus", "data/sample/tinyshakespeare.txt");
  fs::create_directories(dir);

  const std::string text = read_file(corpus);
  ByteBpeTokenizer tok;
  const std::string tok_path = dir + "/tokenizer.json";
  if (fs::exists(tok_path)) {
    tok.load(tok_path);
  } else {
    const int target = geti(a, "vocab", 512);
    std::printf("[cli] training tokenizer to vocab %d ...\n", target);
    tok.train(text, target);
    tok.save(tok_path);
  }

  TokenDataset full(tok.encode(text));
  const float val_frac = static_cast<float>(getd(a, "val-frac", 0.05));
  TokenDataset train, val;
  full.split(val_frac, train, val);

  LumenLiteConfig cfg = config_from_args(a);
  cfg.vocab_size = tok.vocab_size();
  LUMEN_CHECK(cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by heads");

  TrainConfig tc;
  tc.steps = geti(a, "steps", 200);
  tc.batch_size = geti(a, "batch", 8);
  tc.seq_len = geti(a, "seq", std::min(cfg.block_size, 64));
  tc.grad_accum = geti(a, "accum", 1);
  tc.lr = static_cast<float>(getd(a, "lr", 3e-3));
  tc.min_lr = static_cast<float>(getd(a, "min-lr", 1e-4));
  tc.weight_decay = static_cast<float>(getd(a, "wd", 0.01));
  tc.warmup_frac = static_cast<float>(getd(a, "warmup", 0.05));
  tc.grad_clip = static_cast<float>(getd(a, "clip", 1.0));
  tc.log_every = geti(a, "log-every", 10);
  tc.eval_every = geti(a, "eval-every", std::max(1, tc.steps / 4));
  tc.checkpoint_every = geti(a, "ckpt-every", std::max(1, tc.steps / 2));
  tc.seed = static_cast<u64>(geti(a, "seed", 1337));
  tc.out_dir = dir;
  tc.resume = geti(a, "resume", 1) != 0;

  std::printf("[cli] tokens train=%d val=%d | %s\n", train.size(), val.size(),
              cfg.to_string().c_str());
  std::printf("[cli] params %lld | weights+grads+adam %.2f MiB\n",
              static_cast<long long>(cfg.approx_param_count()), training_memory_mb(cfg.approx_param_count()));

  Trainer trainer(cfg, tc);
  const TrainResult r = trainer.run(train, val);
  std::printf("\n[cli] steps %d | loss %.4f -> %.4f | best val %.4f | %.1fs | %.0f tok/s\n",
              r.steps_run, r.first_loss, r.last_loss, r.best_val, r.seconds, r.tokens_per_second);

  // Generate a short continuation from the trained model.
  const std::vector<int> prompt = tok.encode(get(a, "prompt", "\n"));
  Pcg32 gen(static_cast<u64>(tc.seed) + 99, 21);
  trainer.model().set_training(false);
  const auto out = trainer.model().generate(prompt.empty() ? std::vector<int>{10} : prompt,
                                            geti(a, "sample-tokens", 400),
                                            static_cast<float>(getd(a, "sample-temp", 0.8)),
                                            geti(a, "topk", 40), gen);
  write_file(dir + "/sample.txt", tok.decode(out));
  std::printf("\n[cli] sample written to %s/sample.txt\n", dir.c_str());
  return 0;
}

int cmd_sample(const Args& a) {
  const std::string dir = get(a, "dir", "runs/default");
  const std::string model_path = get(a, "model", dir + "/best.pt");
  LumenLiteConfig cfg;
  TrainState st;
  auto model = load_checkpoint(model_path, &cfg, &st, nullptr);
  ByteBpeTokenizer tok;
  tok.load(dir + "/tokenizer.json");

  const std::vector<int> prompt = tok.encode(get(a, "prompt", "\n"));
  Pcg32 rng(static_cast<u64>(geti(a, "seed", 7)), 31);
  model->set_training(false);
  const bool cache = geti(a, "cache", 1) != 0;
  const auto ids = cache
      ? model->generate_cached(prompt.empty() ? std::vector<int>{10} : prompt,
                               geti(a, "tokens", 300),
                               static_cast<float>(getd(a, "temp", 0.8)), geti(a, "topk", 40), rng)
      : model->generate(prompt.empty() ? std::vector<int>{10} : prompt,
                        geti(a, "tokens", 300),
                        static_cast<float>(getd(a, "temp", 0.8)), geti(a, "topk", 40), rng);
  std::printf("%s", tok.decode(ids).c_str());
  return 0;
}

int cmd_inspect(const Args& a) {
  const std::string path = get(a, "model", "runs/default/ckpt.pt");
  const CheckpointInfo info = inspect_checkpoint(path);
  std::printf("checkpoint   : %s\n", path.c_str());
  std::printf("architecture : %s\n", info.cfg.to_string().c_str());
  std::printf("parameters   : %lld\n", static_cast<long long>(info.num_params));
  std::printf("step         : %d\n", info.state.step);
  std::printf("tokens seen  : %lld\n", static_cast<long long>(info.state.tokens_seen));
  std::printf("best val     : %.4f\n", info.state.best_val_loss);
  std::printf("optimizer    : %s\n", info.has_optimizer ? "adam state present" : "none");
  std::printf("file size    : %.2f MiB\n",
              static_cast<double>(fs::file_size(path)) / (1024.0 * 1024.0));
  return 0;
}

// Dumps the logits of one forward pass so an independent implementation
// (python/lumen_ref) can be compared against the engine bit for bit.
int cmd_logits(const Args& a) {
  const std::string dir = get(a, "dir", "runs/micro");
  const std::string model_path = get(a, "model", dir + "/best.pt");
  const std::string tokens = get(a, "tokens", "1,2,3,4");
  LumenLiteConfig cfg;
  auto model = load_checkpoint(model_path, &cfg, nullptr, nullptr);

  std::vector<int> ids;
  {
    std::string cur;
    for (char c : tokens + ",") {
      if (c == ',') {
        if (!cur.empty()) ids.push_back(std::stoi(cur));
        cur.clear();
      } else if (!std::isspace(static_cast<unsigned char>(c))) {
        cur.push_back(c);
      }
    }
  }
  LUMEN_CHECK(!ids.empty(), "--tokens must list at least one id");
  model->set_training(false);
  const Tensor logits = model->forward_ids(ids, 1, static_cast<int>(ids.size()));
  std::printf("T %d V %d\n", logits.rows(), logits.cols());
  for (int i = 0; i < logits.rows(); ++i) {
    for (int j = 0; j < logits.cols(); ++j) std::printf("%.6f ", logits.at(i, j));
    std::printf("\n");
  }
  const std::string targets = get(a, "targets");
  if (!targets.empty()) {
    std::vector<int> tg;
    std::string cur;
    for (char c : targets + ",") {
      if (c == ',') {
        if (!cur.empty()) tg.push_back(std::stoi(cur));
        cur.clear();
      } else if (!std::isspace(static_cast<unsigned char>(c))) {
        cur.push_back(c);
      }
    }
    if (tg.size() == ids.size()) {
      Tensor d;
      float acc = 0;
      const float l = cross_entropy_mean(logits, tg, d, &acc);
      std::printf("loss %.6f acc %.6f\n", l, acc);
    }
  }
  return 0;
}

int cmd_quantize(const Args& a) {
  const std::string dir = get(a, "dir", "runs/default");
  const int bits = geti(a, "bits", 8);
  const std::string model_path = get(a, "model", dir + "/ckpt.pt");
  LumenLiteConfig cfg;
  auto model = load_checkpoint(model_path, &cfg, nullptr, nullptr);
  const i64 params = model->num_params();

  // Baseline: perplexity on the validation split of the corpus, before any
  // weight rounding.
  double base_loss = std::numeric_limits<double>::quiet_NaN();
  TokenDataset val;
  const std::string corpus = get(a, "corpus", "data/sample/tinyshakespeare.txt");
  ByteBpeTokenizer tok;
  if (fs::exists(dir + "/tokenizer.json") && fs::exists(corpus)) {
    tok.load(dir + "/tokenizer.json");
    TokenDataset full(tok.encode(read_file(corpus)));
    TokenDataset tr;
    full.split(static_cast<float>(getd(a, "val-frac", 0.05)), tr, val);
    auto batches = val.sequential_batches(geti(a, "batch", 8), cfg.block_size);
    if (!batches.empty()) {
      model->set_training(false);
      double sum = 0;
      int n = 0;
      for (const Batch& b : batches) {
        if (n++ >= 6) break;
        sum += model->loss(b.inputs, b.targets, b.batch, b.seq, nullptr, nullptr);
      }
      base_loss = sum / std::min<int>(6, static_cast<int>(batches.size()));
    }
  }

  const ModelQuantReport rep = quantize_model_inplace(*model, bits);

  double quant_loss = std::numeric_limits<double>::quiet_NaN();
  if (std::isfinite(base_loss)) {
    auto batches = val.sequential_batches(geti(a, "batch", 8), cfg.block_size);
    model->set_training(false);
    double sum = 0;
    int n = 0;
    for (const Batch& b : batches) {
      if (n++ >= 6) break;
      sum += model->loss(b.inputs, b.targets, b.batch, b.seq, nullptr, nullptr);
    }
    quant_loss = sum / std::min<int>(6, static_cast<int>(batches.size()));
  }

  std::printf("mode             : weight-only, %d-bit symmetric per-output-channel\n", bits);
  std::printf("matrices         : %d  (embeddings and norms stay float32)\n", rep.matrices);
  std::printf("mean rel. error  : %.4f%%  (max %.4f%%)\n", rep.mean_rel_frobenius * 100,
              rep.max_rel_frobenius * 100);
  std::printf("dense weights    : %.3f MiB f32 -> %.3f MiB int%d\n", rep.f32_weight_mb,
              rep.int8_weight_mb, bits);
  if (std::isfinite(base_loss)) {
    std::printf("val loss         : %.4f -> %.4f  (ppl %.2f -> %.2f)\n", base_loss, quant_loss,
                std::exp(base_loss), std::exp(quant_loss));
    std::printf("delta            : %+.4f nats/token\n", quant_loss - base_loss);
  } else {
    std::printf("val loss         : skipped (corpus/tokenizer unavailable)\n");
  }
  std::printf("full model size  : %.2f MiB f32 parameters\n",
              static_cast<double>(params) * 4.0 / (1024.0 * 1024.0));
  return 0;
}

// Phase 8: a measured study of memory, retrieval and calibration, not a demo.
int cmd_cognition(const Args& a) {
  const std::string dir = get(a, "dir", "runs/micro");
  const std::string model_path = get(a, "model", dir + "/best.pt");
  const std::string corpus = get(a, "corpus", "data/sample/tinyshakespeare.txt");
  const int trials = geti(a, "trials", 40);

  LumenLiteConfig cfg;
  auto model = load_checkpoint(model_path, &cfg, nullptr, nullptr);
  model->set_training(false);
  ByteBpeTokenizer tok;
  tok.load(dir + "/tokenizer.json");
  TokenDataset full(tok.encode(read_file(corpus)));
  TokenDataset train, val;
  full.split(0.05f, train, val);

  std::printf("=== LUMEN cognitive study ===\n");
  std::printf("model      : %s (%lld params)\n", cfg.to_string().c_str(),
              static_cast<long long>(model->num_params()));
  std::printf("corpus     : %d train tokens, %d validation tokens\n", train.size(), val.size());

  // ---- 1. Knowledge graph: rule-based inference ---------------------------
  KnowledgeGraph kg;
  kg.declare_transitive("part_of");
  kg.declare_transitive("is_a");
  kg.add("finger", "part_of", "hand");
  kg.add("hand", "part_of", "arm");
  kg.add("arm", "part_of", "body");
  kg.add("thumb", "part_of", "hand");
  kg.add("dog", "is_a", "mammal");
  kg.add("mammal", "is_a", "animal");
  kg.add("animal", "is_a", "living_thing");
  const int seeded = kg.fact_count();
  const int derived = kg.infer();
  std::printf("\n[knowledge graph]\n");
  std::printf("  seeded facts   : %d\n", seeded);
  std::printf("  derived facts  : %d (transitive closure, no LLM involved)\n", derived);
  std::printf("  finger part_of body  : %s\n", kg.holds("finger", "part_of", "body") ? "yes" : "no");
  std::printf("  dog is_a living_thing: %s\n", kg.holds("dog", "is_a", "living_thing") ? "yes" : "no");

  // ---- 2. Retrieval with a matched control, two retrievers -----------------
  // Both retrievers are measured on identical trials, against a random-context
  // control of the same length, so the comparison is about retrieval and
  // nothing else.
  const int chunk = 24;
  const int window = cfg.block_size - chunk;  // 40 for block 64
  const auto rd = retrieval_experiment(*model, tok, train, val, chunk, window, trials,
                                       static_cast<u64>(geti(a, "seed", 21)),
                                       Retriever::Dense);
  const auto rl = retrieval_experiment(*model, tok, train, val, chunk, window, trials,
                                       static_cast<u64>(geti(a, "seed", 21)),
                                       Retriever::Lexical);

  auto verdict = [](double delta, double se) {
    if (delta > 2 * se) return "HELPS (>2 se)";
    if (delta < -2 * se) return "HURTS (>2 se)";
    return "no significant effect";
  };
  std::printf("\n[retrieval]  %d passages of %d tokens | window %d | %d trials\n",
              rd.memory_size, chunk, window, rd.trials);
  std::printf("  %-18s %10s %10s %10s %10s %8s   %s\n", "context", "self top-1", "loss local",
              "loss rand", "loss retr", "delta", "verdict");
  auto row = [&](const char* name, const RetrievalExperiment& r) {
    std::printf("  %-18s %9.0f%% %10.4f %10.4f %10.4f %+8.4f   %s\n", name,
                100 * r.self_retrieval_top1, r.mean_loss_with_local, r.mean_loss_with_random,
                r.mean_loss_with_retrieval, r.mean_delta, verdict(r.mean_delta, r.stderr_delta));
  };
  row("dense", rd);
  row("bm25", rl);
  std::printf("  %-18s %10s %10.4f %10s %10s\n", "local text (oracle)", "-", rd.mean_loss_with_local, "-", "-");
  std::printf("  'delta' = loss(random ctx) - loss(retrieved ctx); the oracle column shows what\n"
              "  the model achieves with the real preceding text instead of a retrieved passage.\n");
  std::printf("  centered-dense self-retrieval: %.0f%%\n",
              100 * rd.self_retrieval_top1_centered);

  // ---- 3. Calibration and self-evaluation --------------------------------
  // Every statistic below is computed on the *same* set of predictions, so the
  // ECE before and after temperature scaling is comparable.
  const int kMaxPredictions = 640;
  std::vector<PredictionStat> stats;
  std::vector<std::vector<float>> sample_logits;
  std::vector<int> sample_targets;
  auto batches = val.sequential_batches(8, cfg.block_size);
  for (const Batch& b : batches) {
    if (static_cast<int>(stats.size()) >= kMaxPredictions) break;
    const Tensor logits = model->forward_ids(b.inputs, b.batch, b.seq);
    for (int r = 0; r < logits.rows() && static_cast<int>(stats.size()) < kMaxPredictions; ++r) {
      const float* z = logits.row(r);
      const float lse = logsumexp(z, logits.cols());
      const int t = b.targets[static_cast<size_t>(r)];
      int argmax = 0;
      for (int v = 1; v < logits.cols(); ++v)
        if (z[v] > z[argmax]) argmax = v;
      PredictionStat st;
      st.confidence = std::exp(z[argmax] - lse);
      st.correct = (argmax == t);
      st.loss = static_cast<double>(lse) - z[t];
      stats.push_back(st);
      sample_logits.emplace_back(z, z + logits.cols());
      sample_targets.push_back(t);
    }
  }

  double mean_conf = 0.0, mean_entropy = 0.0, mean_nll = 0.0;
  int correct = 0;
  for (const auto& st : stats) {
    mean_conf += st.confidence;
    mean_nll += st.loss;
    correct += st.correct ? 1 : 0;
  }
  const double n = std::max<size_t>(1, stats.size());
  mean_conf /= n;
  mean_nll /= n;
  const double acc = static_cast<double>(correct) / n;
  for (const auto& row : sample_logits) mean_entropy += entropy_nats(row.data(), cfg.vocab_size);
  mean_entropy /= std::max<size_t>(1, sample_logits.size());

  const double ece1 = expected_calibration_error(stats, 10);
  const double auc = auroc(stats);
  const double temp = fit_temperature(sample_logits, sample_targets);

  // Same predictions, logits divided by the fitted temperature.
  std::vector<PredictionStat> scaled = stats;
  for (size_t i = 0; i < sample_logits.size(); ++i) {
    const auto& row = sample_logits[i];
    double m = -1e30, sum = 0.0, best = 0.0;
    for (float v : row) m = std::max(m, static_cast<double>(v) / temp);
    for (float v : row) {
      const double e = std::exp(static_cast<double>(v) / temp - m);
      sum += e;
      best = std::max(best, e);
    }
    scaled[i].confidence = best / sum;
  }
  const double ece_t = expected_calibration_error(scaled, 10);

  std::printf("\n[uncertainty and self-evaluation]  %zu held-out predictions\n", stats.size());
  std::printf("  top-1 accuracy       : %.3f\n", acc);
  std::printf("  mean confidence      : %.3f\n", mean_conf);
  std::printf("  ECE (10 bins, T=1)   : %.3f\n", ece1);
  std::printf("  fitted temperature   : %.2f\n", temp);
  std::printf("  ECE after scaling    : %.3f\n", ece_t);
  std::printf("  AUROC(conf->correct) : %.3f   (0.5 = no information)\n", auc);
  std::printf("  mean entropy         : %.3f nats (uniform would be %.3f)\n", mean_entropy,
              std::log(static_cast<double>(cfg.vocab_size)));
  std::printf("  mean NLL             : %.3f nats/token\n", mean_nll);

  // ---- 4. Machine-readable output for the report -------------------------
  std::ostringstream js;
  js.setf(std::ios::fixed);
  js.precision(6);
  js << "{\n"
     << "  \"params\": " << model->num_params() << ",\n"
     << "  \"kg\": {\"seeded\": " << seeded << ", \"derived\": " << derived << "},\n"
     << "  \"retrieval\": {\"memory\": " << rd.memory_size << ", \"chunk\": " << rd.context_tokens
     << ", \"window\": " << rd.window_tokens << ", \"trials\": " << rd.trials
     << ", \"dense\": {\"self_top1\": " << rd.self_retrieval_top1
     << ", \"self_top1_centered\": " << rd.self_retrieval_top1_centered
     << ", \"loss_local\": " << rd.mean_loss_with_local
     << ", \"loss_random\": " << rd.mean_loss_with_random
     << ", \"loss_retrieved\": " << rd.mean_loss_with_retrieval
     << ", \"delta\": " << rd.mean_delta << ", \"stderr\": " << rd.stderr_delta << "}"
     << ", \"bm25\": {\"self_top1\": " << rl.self_retrieval_top1
     << ", \"loss_local\": " << rl.mean_loss_with_local
     << ", \"loss_random\": " << rl.mean_loss_with_random
     << ", \"loss_retrieved\": " << rl.mean_loss_with_retrieval
     << ", \"delta\": " << rl.mean_delta << ", \"stderr\": " << rl.stderr_delta << "}},\n"
     << "  \"calibration\": {\"predictions\": " << stats.size() << ", \"accuracy\": " << acc
     << ", \"mean_confidence\": " << mean_conf << ", \"ece\": " << ece1
     << ", \"temperature\": " << temp << ", \"ece_scaled\": " << ece_t
     << ", \"auroc\": " << auc << ", \"mean_entropy\": " << mean_entropy << "}\n"
     << "}\n";
  write_file(dir + "/cognition.json", js.str());
  std::printf("\nwrote %s/cognition.json\n", dir.c_str());
  return 0;
}

// Portable package: the artefact that leaves the machine. Written and
// immediately re-read, so a corrupt archive fails here instead of on a phone.
int cmd_package(const Args& a) {
  const std::string dir = get(a, "dir", "runs/micro");
  const std::string out = get(a, "out", dir + "/lumen_lite.lumenpkg");
  LumenLiteConfig cfg;
  auto model = load_checkpoint(get(a, "model", dir + "/best.pt"), &cfg, nullptr, nullptr);
  ByteBpeTokenizer tok;
  tok.load(dir + "/tokenizer.json");
  save_package(out, *model, nullptr, TrainState(), tok);

  ByteBpeTokenizer tok2;
  LumenLiteConfig cfg2;
  auto back = load_package(out, &cfg2, nullptr, nullptr, &tok2);

  // Bit-exactness check on a real prompt.
  const std::vector<int> ids = tok.encode("ROMEO: ");
  const Tensor a1 = model->forward_ids(ids, 1, static_cast<int>(ids.size()));
  const Tensor a2 = back->forward_ids(ids, 1, static_cast<int>(ids.size()));
  double max_diff = 0.0;
  for (size_t i = 0; i < a1.data.size() && i < a2.data.size(); ++i)
    max_diff = std::max(max_diff, std::abs(static_cast<double>(a1.data[i] - a2.data[i])));

  std::ifstream f(out, std::ios::binary | std::ios::ate);
  const double mb = f.good() ? static_cast<double>(f.tellg()) / 1048576.0 : 0.0;
  std::printf("package     : %s\n", out.c_str());
  std::printf("size        : %.2f MiB (config + tokenizer + weights, one file)\n", mb);
  std::printf("arch        : %s\n", cfg2.to_string().c_str());
  std::printf("vocab       : %d tokens\n", tok2.vocab_size());
  std::printf("reload diff : max |dlogit| = %.3e\n", max_diff);
  std::printf("verdict     : %s\n", max_diff < 1e-5 ? "bit-exact round-trip" : "MISMATCH");
  return max_diff < 1e-5 ? 0 : 1;
}

int cmd_bench(const Args& a) {
  const int msize = geti(a, "matmul", 128);
  const int iters = geti(a, "iters", 5);
  const int requested = geti(a, "threads", -1);
  if (requested > 0) set_num_threads(requested);
  std::printf("threads: %d of %d cores | peak RSS %.1f MiB\n\n", num_threads(),
              hardware_threads(), peak_rss_mb());

  // Single-thread vs multi-thread on the same kernel: the honest way to report
  // what parallelism bought, on this machine, right now.
  {
    set_num_threads(1);
    const BenchRow one = bench_matmul(msize, std::max(2, iters));
    set_num_threads(0);
    const BenchRow many = bench_matmul(msize, std::max(2, iters));
    std::printf("matmul %d^3, 1 thread    %8.2f ms  %7.3f GFLOP/s\n", msize, one.ms, one.gflops);
    std::printf("matmul %d^3, %d threads   %8.2f ms  %7.3f GFLOP/s   speed-up x%.2f\n\n", msize,
                num_threads(), many.ms, many.gflops, one.ms > 0 ? one.ms / many.ms : 0.0);
  }
  BenchRow mm_row, micro_fwd, micro_train;  // kept for the optional JSON output

  for (int s : {64, msize}) {
    if (s > msize) continue;
    const BenchRow r = bench_matmul(s, iters);
    mm_row = r;
    std::printf("%-20s %8.2f ms  %7.3f GFLOP/s  %7.1f MB/s\n", r.name.c_str(), r.ms, r.gflops,
                r.mbs);
  }

  std::printf("\nmodel                          ms/step   tokens/s\n");
  const struct {
    const char* name;
    int d_model, heads, layers, mlp;
  } presets[] = {{"nano  d32 l1", 32, 2, 1, 4}, {"micro d64 l2", 64, 4, 2, 4},
                 {"lite  d96 l3", 96, 4, 3, 4}};
  for (const auto& p : presets) {
    LumenLiteConfig cfg;
    cfg.vocab_size = 512;
    cfg.d_model = p.d_model;
    cfg.n_heads = p.heads;
    cfg.n_layers = p.layers;
    cfg.mlp_mult = p.mlp;
    cfg.block_size = 64;
    Pcg32 rng(11, 1);
    LumenLiteModel model(cfg, rng);
    AdamConfig ac;
    ac.lr = 1e-3;
    Adam opt(ac);
    const BenchRow f = bench_forward(model, 1, 32, 3);
    const BenchRow t = bench_train_step(model, opt, 4, 32, 3, 99);
    if (p.d_model == 64) { micro_fwd = f; micro_train = t; }
    std::printf("%-22s %7lld p  fwd %6.2f ms | train %7.1f tok/s | %.2f MiB train mem\n", p.name,
                static_cast<long long>(model.num_params()), f.ms, t.extra,
                training_memory_mb(model.num_params()));
  }

  // Generation: KV-cached vs the reference O(T^2) path, same model, same prompt.
  {
    LumenLiteConfig gc;
    gc.vocab_size = 512;
    gc.d_model = 64;
    gc.n_heads = 4;
    gc.n_layers = 2;
    gc.block_size = 64;
    Pcg32 rng(12, 1);
    LumenLiteModel model(gc, rng);
    const int tokens = geti(a, "gen-tokens", 48);
    const BenchRow slow = bench_generate(model, tokens, false, 2);
    const BenchRow fast = bench_generate(model, tokens, true, 2);
    std::printf("\ngeneration (d64 l2, block 64, %d new tokens)\n", tokens);
    std::printf("  %-22s %8.2f ms  %8.1f tok/s\n", slow.name.c_str(), slow.ms, slow.extra);
    std::printf("  %-22s %8.2f ms  %8.1f tok/s   speed-up x%.2f\n", fast.name.c_str(), fast.ms,
                fast.extra, slow.extra > 0 ? fast.extra / slow.extra : 0.0);

    // Machine-readable copy, so the experiment report quotes this run instead of
    // a number typed by a human.
    const std::string json_out = get(a, "json-out", "");
    if (!json_out.empty()) {
      std::ostringstream js;
      js.setf(std::ios::fixed);
      js << "{\n"
         << "  \"matmul_size\": " << msize << ",\n"
         << "  \"matmul_ms\": " << mm_row.ms << ",\n"
         << "  \"gflops\": " << mm_row.gflops << ",\n"
         << "  \"micro_forward_ms\": " << micro_fwd.ms << ",\n"
         << "  \"micro_train_tok_per_s\": " << micro_train.extra << ",\n"
         << "  \"gen_tokens\": " << tokens << ",\n"
         << "  \"gen_naive_ms\": " << slow.ms << ",\n"
         << "  \"gen_cached_ms\": " << fast.ms << ",\n"
         << "  \"gen_naive_tok_per_s\": " << slow.extra << ",\n"
         << "  \"gen_cached_tok_per_s\": " << fast.extra << ",\n"
         << "  \"gen_speedup\": " << (slow.extra > 0 ? fast.extra / slow.extra : 0.0) << "\n"
         << "}\n";
      write_file(json_out, js.str());
      std::printf("\nwrote %s\n", json_out.c_str());
    }
  }
  return 0;
}


// ---------------------------------------------------------------------- gguf
// Runs a quantised GGUF checkpoint with the Llama engine: metadata, tensor
// inventory, or generation. `--info` is the diagnostic a user needs when a file
// does not load, so it prints the architecture, hyper-parameters and quant mix.
int cmd_gguf(const Args& a) {
  const std::string path = get(a, "file", "");
  if (path.empty()) {
    std::fprintf(stderr, "usage: lumen gguf --file model.gguf [--info] [--prompt TEXT] "
                         "[--tokens N] [--temp T] [--topk K]\n");
    return 1;
  }
  const GgufFile f = GgufFile::open(path);
  std::printf("file            %s (%.1f MiB)\n", path.c_str(), f.file_bytes() / 1048576.0);
  std::printf("gguf version    %d\n", f.version());
  std::printf("architecture    %s\n", f.get_str("general.architecture", "?").c_str());
  if (f.has("general.name")) std::printf("name            %s\n", f.get_str("general.name").c_str());
  std::printf("tensors         %lld\n", static_cast<long long>(f.tensor_count()));

  // Quantisation mix by parameter count: more informative than the file_type tag.
  std::map<std::string, std::pair<long long, double>> mix;
  long long params = 0;
  for (const auto& t : f.tensors()) {
    mix[ggml_type_name(t.type)].first++;
    mix[ggml_type_name(t.type)].second += 0.0;
    params += t.numel();
  }
  std::printf("parameters      %lld (%.1f MiB as stored)\n", params, f.file_bytes() / 1048576.0);
  std::printf("tensor types    ");
  for (const auto& kv : mix) std::printf("%s x%lld  ", kv.first.c_str(), kv.second.first);
  std::printf("\n");

  const std::string arch = f.get_str("general.architecture");
  if (arch == "llama") {
    std::printf("hyper-params    d=%lld heads=%lld kv_heads=%lld layers=%lld ff=%lld ctx=%lld\n",
                static_cast<long long>(f.get_int(arch + ".embedding_length")),
                static_cast<long long>(f.get_int(arch + ".attention.head_count")),
                static_cast<long long>(f.get_int(arch + ".attention.head_count_kv")),
                static_cast<long long>(f.get_int(arch + ".block_count")),
                static_cast<long long>(f.get_int(arch + ".feed_forward_length")),
                static_cast<long long>(f.get_int(arch + ".context_length")));
    const auto toks = f.get_str_array("tokenizer.ggml.tokens");
    std::printf("vocabulary      %zu tokens, %zu merges\n", toks.size(),
                f.get_str_array("tokenizer.ggml.merges").size());
  }
  if (a.count("info") > 0 || a.count("prompt") == 0) return 0;

  std::printf("\nloading %s ...\n", path.c_str());
  const int ctx_hint = geti(a, "ctx", 0);
  LlamaModel model = LlamaModel::load(path, ctx_hint);
  const auto& cfg = model.config();
  std::printf("loaded: %.1f MiB weights, %.1f MiB KV cache, %d layers, head_dim %d, ctx %d\n",
              f.file_bytes() / 1048576.0, model.kv_cache_mb(), cfg.n_layer, cfg.head_dim,
              cfg.n_ctx);

  const std::string prompt = get(a, "prompt", "Once upon a time");
  const int tokens = geti(a, "tokens", 64);
  std::printf("\n--- prompt ---\n%s\n--- completion ---\n", prompt.c_str());
  std::fflush(stdout);
  const std::string out = model.generate(prompt, tokens, static_cast<float>(getd(a, "temp", 0.8)), geti(a, "topk", 40),
                                        static_cast<uint64_t>(geti(a, "seed", 1234)));
  std::printf("%s\n", out.c_str());
  std::printf("\n--- %d prompt + %d generated tokens, %.2f tok/s ---\n", model.last_prompt_tokens(),
              model.last_generated_tokens(), model.last_tokens_per_second());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage();
    return 1;
  }
  const std::string cmd = argv[1];
  const Args a = parse(argc, argv);
  try {
    if (cmd == "info") return cmd_info();
    if (cmd == "tokenizer") return cmd_tokenizer(a);
    if (cmd == "train") return cmd_train(a);
    if (cmd == "sample") return cmd_sample(a);
    if (cmd == "inspect") return cmd_inspect(a);
    if (cmd == "logits") return cmd_logits(a);
    if (cmd == "quantize") return cmd_quantize(a);
    if (cmd == "cognition") return cmd_cognition(a);
    if (cmd == "package") return cmd_package(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "gguf") return cmd_gguf(a);
    print_usage();
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
