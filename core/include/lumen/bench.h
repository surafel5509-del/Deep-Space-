// PROJECT LUMEN AI — core/include/lumen/bench.h
// Micro-benchmarks. Every number reported by the CLI and by
// research/report.md is produced here on the machine that ran it; nothing is
// extrapolated from a spec sheet.
#pragma once

#include <string>
#include <vector>

#include "lumen/layers.h"
#include "lumen/optim.h"

namespace lumen {

double now_ms();
// Peak resident set size in MiB (Linux /proc/self/status); -1 if unavailable.
double peak_rss_mb();
int hardware_threads();

struct BenchRow {
  std::string name;
  double ms = 0.0;
  double gflops = 0.0;
  double mbs = 0.0;
  double extra = 0.0;
};

// Square-ish matmul throughput at M=K=N=size.
BenchRow bench_matmul(int size, int iters);
// Forward-only throughput of the model in tokens/second.
BenchRow bench_forward(LumenLiteModel& model, int batch, int seq, int iters);
// One full training step (forward + backward + Adam), reported in tokens/s.
BenchRow bench_train_step(LumenLiteModel& model, Adam& opt, int batch, int seq, int iters,
                          u64 seed);
// Parameter memory footprint in MiB for weights + gradients + Adam moments.
double training_memory_mb(i64 num_params);

// Generation throughput. `use_cache=false` measures the reference path
// (re-encode the whole window per token), `true` the KV-cached path.
BenchRow bench_generate(LumenLiteModel& model, int new_tokens, bool use_cache, int iters);

}  // namespace lumen
