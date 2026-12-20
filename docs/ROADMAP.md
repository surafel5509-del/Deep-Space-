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
- Dataset import in the Android app via the system file picker (`OpenDocument`), any UTF-8
  file. **Missing:** dataset registry with provenance hashes.

## Phase 6 — Lightweight transformer ✅
- Pre-LN decoder blocks, learned positional embeddings, causal masking, weight tying,
  residual scaling, optional dropout, temperature/top-k/greedy sampling.
- **KV cache: implemented** (`KvCache`, `forward_cached_1`, `generate_cached`) — inside the
  context window decoding is **×23.84** faster (5,932 tok/s vs 249 tok/s) and numerically
  exact to 7.45e-08. Beyond `block_size` the cache cannot be slid while positions are
  learned absolute, so the window is re-encoded in one batched forward per step (×1.15
  vs naive). **Missing:** RoPE/ALiBi (which would make the cache slideable and extend the
  ×23.84 win to unbounded generation), FlashAttention-style tiling, sliding-window
  attention.

## Phase 7 — LUMEN LITE language model ✅ (small scale)
- Trained end-to-end on a 1.1 MB public-domain corpus; checkpoints, sampling, inspection.
- **Not claimed as novel.** It is a GPT-2-style decoder at 10³–10⁵ parameters; no
  literature review has been done to support any novelty claim, so none is made.

## Phase 8 — Cognitive modules ✅ (mechanisms, not intelligence)
Built as *mechanisms with measurements attached*, because nothing smaller than a research
programme justifies calling any of this "reasoning":

| Module | What it is | Measured |
|---|---|---|
| `VectorMemory` | cosine-ranked store with capacity, tag filter, LRU recency | ranking/filter/eviction tests |
| `Embedder` | mean-pooled token embeddings, L2-normalised | order-blindness asserted in a test, so it is never sold as semantics |
| `WorkingMemory` | bounded last-value cache that bumps recency on recall | eviction + LRU touch tests |
| `KnowledgeGraph` | typed triples + transitive-closure rule engine | 7 seeded facts → 8 derived, queried back |
| Uncertainty | entropy, ECE (10 bins), AUROC, temperature fitting | T=2.10 recovered for data at T=2; ECE 0.032; AUROC 0.858 |
| Retrieval experiment | dense vs BM25 retrieval, random-context control, local-text oracle | retrieval **does not help** at this scale — reported as a negative result |

- **Missing:** a planner (deferred: a planner over a 137k-parameter model would be theatre),
  and any semantic embedder — the lexical mean-pooled embedder reaches 54% self-retrieval
  and BM25 reaches 96%, yet neither improves loss, which is the interesting finding rather
  than a defect to hide.

## Phase 9 — Model factory ⏳ partial
Architecture presets (`LumenConfig` + `HardwareProfile.recommendConfig`) and a measured
sweep (`research/run_experiment.py`) exist; a guided comparison UI does not. See
`docs/EXPERIMENTS.md` for the nano/micro/lite comparison that the factory is meant to
automate.

## Phase 10 — Hardware optimisation and quantisation 🟡 partial
- Done: per-output-channel int8/6-bit/4-bit quantisation with measured error and measured
  perplexity delta (+0.0003 / +0.0004 / +0.0383 nats); parameter and memory accounting;
  device profiling and adaptive presets; thermal and battery-aware batch sizing; measured
  benchmarks; KV-cache decoding (×23.84 within the window); single-file packaging.
- **Missing:** int8×int8 → int32 kernels (so quantisation saves time, not only space),
  NEON vectorisation, multi-threading, mmap loading, GPU/NNAPI backend, RoPE (see phase 6).

## Phase 11 — Integration, testing, APK export 🟡 partial (APK builds, device untested)
- Done: full engine integration, **86 automated tests (1,113 assertions)**, NumPy parity
  (max |Δlogit| 1.19e-06), documentation generated from measurements, reproducible
  experiments, portable model packages.
- **APK: built in CI.** `.github/workflows/ci.yml` compiles the app (JDK 17, SDK 34, NDK,
  Gradle 8.7) and uploads `lumen-apk` on every push: `app-release.apk` is **4.2 MB**
  (minified, 1 dex, arm64-v8a + armeabi-v7a + x86_64, minSdk 24) and
  `app-debug.apk` is 18 MB. The engine job runs the full test suite
  and an end-to-end CLI smoke run in the same workflow.
- **Missing:** anything that needs a device or emulator — launching the app, executing the
  JNI bridge, on-device benchmarks, thermal behaviour. A compile is not a device test, and
  the project does not pretend otherwise.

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

## Phase 12 — GGUF runtime (not started, deliberately)

The app can download and inspect a GGUF checkpoint (Models tab): it fetches
`SmolLM2-135M-Instruct.Q2_K.gguf`, verifies the `GGUF` magic, parses version, tensor and
metadata counts, walks the metadata block for `general.architecture` / `general.name` /
`general.file_type`, and reports what it found. That part is implemented and honest.

Running it is a different problem and is **not** claimed:

1. GGUF tensors are quantised (Q2_K mixes 2-bit quants with per-block scales and mins);
   LUMEN stores float32. A dequantiser must reproduce llama.cpp's block layout exactly.
2. SmolLM2 is a Llama-architecture model: RoPE, GQA (9 query / 3 key-value heads here),
   SwiGLU, RMSNorm, a 49k-token BPE vocabulary. LUMEN LITE is a learned-position GPT
   with a 512-token byte tokenizer. Sharing an engine means implementing both graphs.
3. The honest acceptance test is parity with llama.cpp's logits on the same file, which
   means porting the reference kernel rather than inventing one.

Phase 12 order: dequantiser + unit tests against known blocks → Llama graph in `core/` →
BPE tokenizer → logit parity test → wire into the app. Until all five exist, the Models
tab says "not implemented" in the UI rather than failing at runtime.
