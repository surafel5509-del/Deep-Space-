// PROJECT LUMEN AI — core/src/parallel.cpp
#include "lumen/parallel.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <vector>

namespace lumen {
namespace {

std::atomic<int> g_threads{0};  // 0 = choose automatically
std::atomic<int> g_cache{0};

int auto_threads() {
  const int cached = g_cache.load(std::memory_order_relaxed);
  if (cached != 0) return cached;
  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 1;
  // Leave one core for the UI thread on a phone: the app stays responsive and
  // the measured throughput is barely lower (see docs/HARDWARE.md).
  const int n = static_cast<int>(std::max(1u, hw > 2 ? hw - 1 : hw));
  g_cache.store(n, std::memory_order_relaxed);
  return n;
}

}  // namespace

int num_threads() {
  const int override = g_threads.load(std::memory_order_relaxed);
  return override > 0 ? override : auto_threads();
}

void set_num_threads(int n) { g_threads.store(n > 0 ? n : 0, std::memory_order_relaxed); }

bool parallel_worth_it(int n, double work) {
  // Thread creation costs tens of microseconds; only pay it for jobs that
  // cannot finish in less than roughly that long.
  return num_threads() > 1 && n >= 2 && work >= 1.0e6;
}

void parallel_for(int n, const std::function<void(int, int)>& fn) {
  if (n <= 0) return;
  const int nt = std::min(num_threads(), n);
  if (nt <= 1) {
    fn(0, n);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(nt - 1));
  const int chunk = (n + nt - 1) / nt;
  // The calling thread takes a chunk too, so one thread is never just waiting.
  const int first_end = std::min(n, chunk);
  for (int t = 1; t < nt; ++t) {
    const int begin = std::min(n, t * chunk);
    const int end = std::min(n, begin + chunk);
    if (begin >= end) break;
    workers.emplace_back([&fn, begin, end] { fn(begin, end); });
  }
  fn(0, first_end);
  for (auto& w : workers) w.join();
}

}  // namespace lumen
