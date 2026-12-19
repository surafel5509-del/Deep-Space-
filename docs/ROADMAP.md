# Roadmap and honest status

Eleven phases, as originally specified. Each line states what exists and what does not.
"Done" means: implemented, tested, and exercised by a real run whose numbers are in
`docs/EXPERIMENTS.md`.

## Phase 1 — Project foundation ✅
- C++17 engine skeleton, CMake build, CLI, test harness, docs, CI-friendly Makefile.
- Android Gradle project + JNI bridge **source**; not compiled in this environment
  (no JDK/Android SDK) — see `docs/ANDROID.md`.

## Phase 2 — Mathematical and tensor engine ✅
- Contiguous float32 `Tensor`, `matmul`/`matmul_nt`/`matmul_tn`, bias/reduction helpers.
- 12 tensor tests incl. hand-computed values, transposition identities, precision studies.

## Phase 3 — Neural network engine ✅
- `Dense`, `LayerNorm`, `Embedding`, `GELU`, `MultiHeadAttention`, `TransformerBlock`,
  `LumenLiteModel`; hand-derived backward for every one.
- Finite-difference gradient checks for each layer and for the composed model.

## Phase 4 — Training and optimisation ✅
- SGD (+momentum/Nesterov), Adam/AdamW, warmup+cosine and step-decay schedules, global
  gradient clipping, gradient accumulation (`grad_accum`), checkpoint + resume.
- Convergence, reproducibility and resume tests.

## Phase 5 — Dataset and experiment management ✅ (partial UI)
- Token streams, chronological train/val split, random and sequential batching.
- Metrics JSONL, run summary JSON, SQLite experiment store in the app, SVG report generator.
- **Missing:** dataset import UI (file picker/SAF), dataset registry with provenance hashes.

## Phase 6 — Lightweight transformer ✅
- Pre-LN decoder blocks, learned positional embeddings, causal masking, weight tying,
  residual scaling, optional dropout, temperature/top-k/greedy sampling.
- **Missing:** KV cache (generation is O(T²) per token), FlashAttention-style tiling,
  RoPE/ALiBi alternatives, sliding-window attention.

## Phase 7 — LUMEN LITE language model ✅ (small scale)
- Trained end-to-end on a 1.1 MB public-domain corpus; checkpoints, sampling, inspection.
- **Not claimed as novel.** It is a GPT-2-style decoder at 10³–10⁵ parameters; no
  literature review has been done to support any novelty claim, so none is made.

## Phase 8 — Cognitive and memory research modules ❌ not implemented
Nothing exists: no working memory, knowledge graph, retrieval, rule engine, planner,
uncertainty estimator or self-evaluation. The original brief asked for these as *research*
components; they were deliberately deferred rather than stubbed, because a plausible-looking
fake of a "reasoning module" is exactly the failure mode the brief forbids.

*What would be honest and small enough to build first:* a retrieval layer over the trained
model's context window with an explicit, measurable benchmark (does retrieving a matching
passage reduce next-token loss on a held-out set?), plus a toy rule engine with unit tests.

## Phase 9 — Model factory and architecture designer ❌ partial
- Works today: create configs via CLI flags/`LumenConfig`, train, pause/resume, save,
  inspect, compare runs by their metrics, evaluate, quantise, benchmark.
- **Missing:** the visual architecture designer, side-by-side model comparison UI, and the
  export/share manager.

## Phase 10 — Hardware optimisation and quantisation 🟡 partial
- Done: per-output-channel int8 quantisation with measured error and measured perplexity
  delta; parameter/memory accounting; device profiling and adaptive presets; thermal and
  battery-aware batch sizing; baseline benchmarks.
- **Missing:** int8×int8 → int32 kernels (so quantisation saves time, not only space),
  NEON vectorisation, multi-threading, mmap loading, GPU/NNAPI backend.

## Phase 11 — Integration, testing, APK export ❌ partial
- Done: full engine integration, 64 automated tests (~1050 assertions), NumPy parity,
  documentation, reproducible experiments.
- **Missing:** the actual APK build (no Android SDK/JDK in this environment) and any
  on-device instrumentation test.

---

## Known defects / accepted limitations

| Item | Impact | Plan |
|---|---|---|
| No causal mask in early build | produced an invalid (too-good) loss curve; **fixed** and regression-tested | done |
| Generation without KV cache | O(T²) per token; slow beyond a few hundred tokens | Phase 6 work |
| `matmul_accum` accumulates in float32 | ~3e-5 relative error at n=4096; harmless for training | optional pairwise summation |
| `LumenLiteModel` holds raw `TransformerBlock*` | manual `delete` in the destructor | switch to `unique_ptr` |
| No foreground service on Android | OS may kill training when backgrounded; ≤1 chunk lost | `ForegroundService` + notification |
| Trainer does not hard-abort on non-finite loss | a diverged run can keep writing NaNs to metrics | add `all_finite` guard per step |

## Next three steps, in order

1. **KV cache + parity test** against the naive path (the naive path already exists and is
   the specification).
2. **NEON matmul with a benchmark gate** — only keep it if `lumen bench` improves and all
   numeric tests still pass at the same tolerance.
3. **Build the APK** on a machine with the Android SDK, run `lumen_tests` on-device via
   instrumentation, and record real phone throughput to replace the extrapolations in
   `docs/HARDWARE.md`.
