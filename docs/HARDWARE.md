# Hardware, limits and low-resource engineering

Everything here was measured on the machine that produced the numbers in
`docs/EXPERIMENTS.md`, or is arithmetic derived from the engine's own data structures.
No figure is copied from a spec sheet.

## 1. The development environment

| Property | Value |
|---|---|
| CPU | 2 vCPU (x86-64, shared container) |
| RAM | 3.8 GiB total, ~3.6 GiB available |
| Disk | 20 GiB free |
| Toolchain | g++ 12.2.0 (C++17), CMake 4.5.1 (installed via pip), GNU Make 4.3 |
| Python | 3.11 + NumPy 2.4 (used for the reference implementation and reports) |
| Android SDK / JDK | **absent** locally; the APK is built by GitHub Actions |

The absence of a JDK and Android SDK (plus unreachable `dl.google.com` /
`repo.maven.apache.org`) means no APK can be produced *here*. GitHub's runners have all of
it, so `.github/workflows/ci.yml` builds the app on every push and publishes the APK as an
artifact; see `docs/ANDROID.md`.

## 2. Measured throughput

From `lumen bench` on the 2-vCPU container (Release build, `-O2`). The container is
shared, so these are ranges over repeated runs, not single readings:

| Kernel | Time | Throughput |
|---|---|---|
| matmul 64³ | 0.16 ms | 3.2–3.3 GFLOP/s |
| matmul 128³ | 1.27–1.29 ms | 3.3 GFLOP/s |

| Model | Parameters | Forward (1×32) | Training (4–16×32 batch) |
|---|---|---|---|
| nano (d32, L1) | 31,200 | 0.9 ms | 6,700–11,700 tok/s |
| micro (d64, L2) | 136,960 | 4.6–6.4 ms | 2,500–2,750 tok/s |
| lite (d96, L3) | 391,008 | 13.4–13.7 ms | ~1,000 tok/s |

The end-to-end training run sustained **4,199 tokens/s** over 1.84M tokens (batch 16,
seq 64, including validation passes and JSON metric writing), which is the number to trust
for planning — micro-benchmarks flatter the engine by keeping data in cache.

Scaling is close to linear in parameters and dominated by `u32 × f32` accumulation in tight
loops — i.e. the engine is compute-bound, not allocator-bound, at these sizes.

### Generation: naive vs KV-cached (micro, d64, L2, block 64, 48 new tokens)

| Path | Time | Throughput |
|---|---|---|
| naive — re-encode the window for every token | 192.84 ms | 248.9 tok/s |
| KV-cached, inside the context window | 8.09 ms | **5,932.8 tok/s** (×23.84) |

The cache is exact: cached vs full-sequence logits differ by **7.45e-08**, and cached greedy
decoding matches the naive generator token-for-token.

Beyond `block_size` the model uses learned absolute position embeddings, so the keys cannot
be slid — every key would need recomputation. The code therefore re-encodes the window in a
single batched forward per step (≈6.4 ms) instead of 64 single-token steps (≈8.3 ms), which
is only a **1.15×** win there. End-to-end, `lumen sample --tokens 300` takes 2.74 s naive
vs 2.38 s cached, because 236 of the 300 tokens are past the window. The fix is rotary
position embeddings (RoPE), which make the cache slideable; it is on the roadmap and is
*the* remaining inference item, not a detail.

### Artefact sizes

| Artefact | Size |
|---|---|
| `app-release.apk` (minified, arm64 + x86_64) | 3.4 MB |
| `app-debug.apk` | 17 MB |
| checkpoint `.pt` (weights + Adam + state) | 0.53 MiB |
| portable package `.lumenpkg` (tokenizer + weights + config) | 0.53 MiB |
| quantised weight matrices | 0.375 MiB f32 → 0.094 MiB int8 → 0.070 MiB 6-bit → 0.047 MiB 4-bit |

**Caveat, stated plainly:** these are desktop-class x86 numbers. A mid-range ARM phone
(Cortex-A78 class) typically reaches 30–60% of this for scalar float code, and the engine
is not yet NEON-vectorised, so assume **2–3× slower** on a phone until measured on one.
The probe that produces real device numbers already exists: the Android app's
`Benchmark this device` button calls the same `bench_matmul`/`bench_forward` code.

## 3. The memory arithmetic that drives every limit

Training state per parameter, all float32:

| Buffer | Bytes/param |
|---|---|
| weights θ | 4 |
| gradients ∂L/∂θ | 4 |
| Adam first moment m | 4 |
| Adam second moment v | 4 |
| **total** | **16** |

So a model costs `16 × P` bytes to *train* and `4 × P` to *run*. At `P = 137k` that is
2.1 MiB to train — trivially affordable. At `P = 6M` it is 96 MiB, which is roughly the
ceiling the Android bridge enforces (there must also be room for the corpus, activations,
the tokenizer table and the app itself).

Activations add:

```
batch × seq × d_model × 4 bytes × (≈ 6 per layer)
attention matrices: batch × heads × seq² × 4 bytes per layer
```

At `batch=16, seq=64, heads=4, layers=2` the attention scratch is ~1 MiB and total
activations a few MiB. Doubling `seq` quadruples the attention term, which is why the
Android profiler reduces `seq` before `d_model` when memory is tight.

## 4. Device-adaptive policy (implemented in `HardwareProfile.kt`)

* **Budget.** `safe = min(0.35 × available RAM, 768 MiB)`. The model is accepted only if
  `training_memory_mb(P) < 0.8 × budget`.
* **Presets.** lite (d96/L3) → micro (d64/L2) → nano (d32/L1); the first that fits is used.
* **Batch size** from RAM: ≥6 GB → 16, ≥4 GB → 8, else 4; halved when thermal status is
  `MODERATE` or above, or when the battery is below 20% and not charging.
* **Low-RAM devices** (`ActivityManager.isLowRamDevice`) get a 256 MiB cap regardless.
* **Thermal API.** `PowerManager.getCurrentThermalStatus()` (API 29+) is surfaced in the UI
  with an explicit recommendation to pause at `SEVERE`.
* **Training is chunked** (`trainChunk(steps≈10)`), so pausing is instant and a checkpoint
  is never more than one chunk stale.

Limits are enforced twice: the Kotlin layer clamps to the device's profile, and the JNI
bridge re-checks (`kMaxParams`, `kMaxBatch=64`, `kMaxSeq=512`) because the boundary is not
trusted.

## 5. Parallelism (implemented)

`core/src/parallel.cpp` splits matmul **output rows** across worker threads
(`num_threads()` = `hardware_concurrency − 1`, so the UI thread keeps a core;
`set_num_threads(1)` forces the serial path). Because only rows are partitioned and the
accumulation order *inside* a row is untouched, results are **bit-identical** to the
serial kernel — asserted by `matmul_threads_are_bit_identical` and
`matmul_variants_are_bit_identical_across_threads`. Threads are only spawned when the job
is worth it (`M·K·N ≥ 10⁶`); below that, thread creation costs more than the work.

Measured on the reference 2-vCPU machine (`lumen bench --matmul 128 --iters 5`):

| kernel / model | 1 thread | auto threads | speed-up |
|---|---|---|---|
| matmul 128³ | 1.30 ms (3.21 GFLOP/s) | 0.69 ms (6.12 GFLOP/s) | **×1.90** |
| nano (31k params) | 11,824 tok/s | 13,578 tok/s | ×1.15 |
| micro (137k params) | 2,787 tok/s | 3,499 tok/s | ×1.26 |
| lite (391k params) | 892 tok/s | 1,387 tok/s | ×1.55 |

The gain grows with model width, which is exactly where it is needed: bigger templates are
the ones that used to be slow. On a phone with six or eight cores the same code should
scale further; it has not been measured on such a device, and this document will say so
until it is.

## 6. What would make this faster (in priority order)

1. **NEON/AVX vectorised matmul** with 4×4 register blocking — expect 2–4× on the dense
   path, no algorithmic change.
2. **int8×int8 → int32 kernels** so quantisation saves time, not just disk.
3. **mmap'd checkpoint loading** so a 100 MB model does not need 100 MB of heap.
4. **A persistent thread pool** — the current implementation creates threads per call,
   which is cheap above the work threshold but not free; a pool would remove the
   remaining ~20–40 µs per large matmul.

None of these change the maths, which is why the current implementation is kept as the
reference that any optimised version must match numerically.
