// PROJECT LUMEN AI — core/src/bench.cpp
#include "lumen/bench.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <thread>

#include "lumen/optim.h"

namespace lumen {

double now_ms() {
  using clock = std::chrono::steady_clock;
  static const auto t0 = clock::now();
  return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

double peak_rss_mb() {
  std::ifstream f("/proc/self/status");
  std::string key;
  while (f >> key) {
    if (key == "VmHWM:") {
      double kb = 0;
      f >> kb;
      return kb / 1024.0;
    }
    std::string rest;
    std::getline(f, rest);
  }
  return -1.0;
}

int hardware_threads() {
  const unsigned n = std::thread::hardware_concurrency();
  return n ? static_cast<int>(n) : 1;
}

BenchRow bench_matmul(int size, int iters) {
  Pcg32 rng(42, 1);
  Tensor A({size, size}), B({size, size});
  for (float& v : A.data) v = rng.normal();
  for (float& v : B.data) v = rng.normal();
  Tensor C({size, size});

  matmul_accum(A, B, C);  // warm cache
  const double t0 = now_ms();
  for (int i = 0; i < iters; ++i) matmul_accum(A, B, C);
  const double t1 = now_ms();

  BenchRow r;
  r.name = "matmul " + std::to_string(size) + "^3";
  r.ms = (t1 - t0) / iters;
  const double flops = 2.0 * size * size * size;  // 2 per MAC
  r.gflops = flops / (r.ms * 1e6);
  r.mbs = 3.0 * size * size * sizeof(float) / (r.ms * 1e3);
  return r;
}

BenchRow bench_forward(LumenLiteModel& model, int batch, int seq, int iters) {
  Pcg32 rng(7, 3);
  std::vector<int> ids(static_cast<size_t>(batch) * seq);
  for (int& v : ids) v = rng.uniform_int(0, model.cfg.vocab_size - 1);
  model.set_training(false);
  model.forward_ids(ids, batch, seq);
  const double t0 = now_ms();
  for (int i = 0; i < iters; ++i) model.forward_ids(ids, batch, seq);
  const double t1 = now_ms();

  BenchRow r;
  r.name = "forward b=" + std::to_string(batch) + " t=" + std::to_string(seq);
  r.ms = (t1 - t0) / iters;
  const double tokens = static_cast<double>(batch) * seq * iters;
  r.extra = tokens / ((t1 - t0) / 1e3);  // tokens/s
  return r;
}

BenchRow bench_train_step(LumenLiteModel& model, Adam& opt, int batch, int seq, int iters,
                          u64 seed) {
  Pcg32 rng(seed, 5);
  std::vector<int> inputs(static_cast<size_t>(batch) * seq), targets(inputs.size());
  for (auto& v : inputs) v = rng.uniform_int(0, model.cfg.vocab_size - 1);
  for (auto& v : targets) v = rng.uniform_int(0, model.cfg.vocab_size - 1);
  model.set_training(true);

  const double t0 = now_ms();
  for (int i = 0; i < iters; ++i) {
    model.zero_grad();
    Tensor dlogits;
    model.loss(inputs, targets, batch, seq, &dlogits);
    model.backward(dlogits);
    opt.step(model.params());
  }
  const double t1 = now_ms();

  BenchRow r;
  r.name = "train step b=" + std::to_string(batch) + " t=" + std::to_string(seq);
  r.ms = (t1 - t0) / iters;
  r.extra = static_cast<double>(batch) * seq * iters / ((t1 - t0) / 1e3);
  return r;
}

BenchRow bench_generate(LumenLiteModel& model, int new_tokens, bool use_cache, int iters) {
  const std::vector<int> prompt{1, 2, 3, 4};
  model.set_training(false);
  // Warm-up (also allocates the cache inside the timed region on purpose: the
  // allocation is part of the real cost, but it happens only once per session).
  Pcg32 warm(3, 9);
  if (use_cache) model.generate_cached(prompt, new_tokens, 0.8f, 40, warm);
  else model.generate(prompt, new_tokens, 0.8f, 40, warm);

  const double t0 = now_ms();
  for (int i = 0; i < iters; ++i) {
    Pcg32 rng(static_cast<u64>(100 + i), 9);
    if (use_cache) model.generate_cached(prompt, new_tokens, 0.8f, 40, rng);
    else model.generate(prompt, new_tokens, 0.8f, 40, rng);
  }
  const double t1 = now_ms();
  BenchRow r;
  r.name = std::string(use_cache ? "generate cached" : "generate naive") + " " +
           std::to_string(new_tokens) + " tok";
  r.ms = (t1 - t0) / iters;
  r.extra = static_cast<double>(new_tokens) * iters / ((t1 - t0) / 1e3);
  return r;
}

double training_memory_mb(i64 num_params) {
  // weights + grads + Adam m + Adam v, all float32
  const double bytes = static_cast<double>(num_params) * 4.0 * 4.0;
  return bytes / (1024.0 * 1024.0);
}

}  // namespace lumen
