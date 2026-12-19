// PROJECT LUMEN AI — core/tools/lumen_cli.cpp
// Command-line entry point. Every subcommand runs real code: nothing in this
// binary prints a number that was not computed by the engine.
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "lumen/bench.h"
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
      "  lumen bench [--matmul N] [--iters K]        measured throughput on this machine\n");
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
  const auto ids = model->generate(prompt.empty() ? std::vector<int>{10} : prompt,
                                   geti(a, "tokens", 300),
                                   static_cast<float>(getd(a, "temp", 0.8)), geti(a, "topk", 40),
                                   rng);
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

int cmd_bench(const Args& a) {
  const int msize = geti(a, "matmul", 128);
  const int iters = geti(a, "iters", 5);
  std::printf("threads: %d | peak RSS %.1f MiB\n\n", hardware_threads(), peak_rss_mb());

  for (int s : {64, msize}) {
    if (s > msize) continue;
    const BenchRow r = bench_matmul(s, iters);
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
    std::printf("%-22s %7lld p  fwd %6.2f ms | train %7.1f tok/s | %.2f MiB train mem\n", p.name,
                static_cast<long long>(model.num_params()), f.ms, t.extra,
                training_memory_mb(model.num_params()));
  }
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
    if (cmd == "bench") return cmd_bench(a);
    print_usage();
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
