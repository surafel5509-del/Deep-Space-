// PROJECT LUMEN AI — core/include/lumen/parallel.h
//
// Data-parallel helpers. Training is dominated by matmuls, and every matmul
// here partitions *output rows*, never the accumulation order inside a row.
// That keeps results bit-identical to the single-threaded path (a test asserts
// it), so multithreading changes speed and nothing else.
#pragma once

#include <functional>

namespace lumen {

/** Worker threads used by parallel_for; 1 means "run inline". */
int num_threads();

/** Sets the worker count. n <= 0 restores the automatic choice. */
void set_num_threads(int n);

/**
 * Splits [0, n) into contiguous chunks and calls fn(begin, end) once per chunk,
 * in parallel when it is worth it. fn must not write to a range it does not own.
 */
void parallel_for(int n, const std::function<void(int, int)>& fn);

/** True when a job of this size is handed to threads (exposed for tests/bench). */
bool parallel_worth_it(int n, double work);

}  // namespace lumen
