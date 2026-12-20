# PROJECT LUMEN AI

A lightweight, offline-first AI research and model-development ecosystem designed for
Android-class hardware: a C++17 numerical engine, a real transformer language model you
can train on a phone, a Kotlin/Compose Android application, and a Python reference
implementation used to cross-check the C++ maths.

[![CI](https://github.com/surafel5509-del/Deep-Space-/actions/workflows/ci.yml/badge.svg)](https://github.com/surafel5509-del/Deep-Space-/actions/workflows/ci.yml)

**Status: phases 1–8 and 12 are implemented and tested; 9 and 10 are partial; 11 produces
a real APK in CI** (this development container has no JDK/SDK, GitHub's runners do). See
[docs/ROADMAP.md](docs/ROADMAP.md) for a per-item, honest breakdown — including the things
that do *not* work yet.

---

## What this actually is

| Claim | Status | Evidence |
|---|---|---|
| Tensor engine with matmul, reductions, broadcasting-free layout | **works** | 12 tensor tests, `core/tests/test_tensor.cpp` |
| Transformer LM with hand-derived backward passes | **works** | finite-difference gradient checks on every layer and the whole model, max relative error ~1e-4 |
| Training loop with Adam/AdamW, warmup+cosine LR, grad clipping | **works** | converges on a synthetic task; reproducible to 1e-6 across seeds |
| Checkpointing that actually resumes (weights + Adam moments + RNG) | **works** | `training_resumes_from_checkpoint`, `checkpoint_restores_adam_moments` |
| Byte-level BPE tokenizer, lossless on arbitrary bytes | **works** | round-trip tests including invalid UTF-8 |
| Weight-only int8 quantization with measured error | **works** | per-row error bound tests; perplexity delta measured per run |
| Independent NumPy re-implementation matching C++ logits | **works** | `python/tests/test_parity_cpp.py` (max Δlogit 1.2e-6) |
| Android app (Compose UI + JNI onto the same engine) | **builds to a 4.2 MB APK in CI** | `Android APK` job; `lumen-apk` artifact on every run (minified release + debug, arm64 + arm32 + x86_64, Android 7+) |
| KV-cache inference (O(T) per token instead of O(T²)) | **works** | ×24.31 faster (5,977 vs 246 tok/s), exact to 7.45e-08; `test_kv_cache.cpp` |
| Cognitive modules: memory, retrieval, rule engine, calibration | **works as measured mechanisms** | `test_cognition.cpp`; the retrieval experiment returns a *negative* result, reported as such |
| Single-file portable model package (`.lumenpkg`) | **works** | bit-exact round-trip, 0.53 MiB; `package_roundtrip_preserves_logits` |
| Foreground training service on Android | **compiles; runs on a device** (user-reported) | built into the APK by CI; the app now self-tests the engine and records crashes |
| Bundled training data + five model templates | **works** | 1.1 MB Shakespeare in assets; NANO / LUMEN LITE / PRO / MAX / ULTRA (up to 6.5M params, ~98 MiB of training state) |
| Row-parallel matmul (multithreaded training) | **works, bit-identical to serial** | ×1.90 on matmul 128³, ×1.26–1.55 training on this 2-vCPU box; `matmul_threads_are_bit_identical` |
| GGUF download **and inference** (SmolLM2-135M-Instruct Q2_K) | **works** | own GGUF/Llama engine: 12 quantisation formats ported from llama.cpp, logits match an independent reference to 5.7e-09; Chat tab runs it on-device |
| Model management: API discovery, resume, cancel, validation, file import | **works** | `GgufDownloader.kt`: Range-resume, magic/size checks, SAF import; a bad file is refused with the reason, never handed to the engine |
| Row-parallel GGUF matvec | **works** | rows split across threads; dequantise-and-dot per row keeps a 135M model off the heap-allocator's critical path |
| GPU backend, int8×int8 kernels, CUDA | **not implemented** | ROADMAP phase 10 (RoPE is now implemented for the GGUF path) |
| Any claim of "understanding", "reasoning", or AGI | **no** | the model is a 137k-parameter next-token predictor |

Baseline numbers from the demo run (Shakespeare, 1.1 MB, vocabulary 512): a
**136,960-parameter** model trained for **4,000 steps / 4.10M tokens / 810 seconds** on
this 2-core container reaches **validation loss 2.3438 nats/token, perplexity 10.42**
(3.38 bits/token). A uniform predictor would score 6.24 nats, so it has learned real
structure — but the sample text has Shakespeare's *shape* (speaker names in capitals,
line and punctuation structure) and invents most of its words:

```text
A trial sen oncely, and sweet the menies
From be plucking cretculloither, hear with a
Do brear mine house
```

That is what a 137k-parameter model trained for thirteen minutes looks like, and it is the
number reported rather than a flattering one. Weight-only quantisation costs **+0.0001 nats**
at 8 bits, **+0.0091** at 6 bits and **+0.102** at 4 bits on this checkpoint.
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) has the curve, the tables and the method.

### What the cognitive modules do — and what they refuse to claim

Phase 8 adds working memory, vector memory, a rule engine, uncertainty measurement and a
retrieval experiment. They are building blocks, not intelligence, and the retrieval
experiment is the clearest demonstration: giving the model a retrieved passage instead of
random filler changes held-out loss from 2.7492 to 2.7191 nats — while simply letting it
read the *real preceding text* scores 2.6633. Better retrieval (BM25, 96% self-retrieval)
did **not** improve the result either. At 137k parameters the model cannot exploit extra
context, so the honest conclusion is negative, and it is written down as such in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) rather than dressed up.

What does hold up is calibration: on 640 held-out predictions the model's confidence is
already well matched to its accuracy (ECE 0.039, fitted temperature 1.00), and it knows
when it is unsure — AUROC 0.874 for "confidence predicts correctness".

---

## Quick start (desktop / CI)

```bash
cmake -S core -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/tests/lumen_tests            # 95 tests, 1161 assertions
gh run watch                         # same suite + APK build on GitHub Actions
./build/lumen_cli bench              # measured GFLOP/s on *this* machine
./build/lumen_cli tokenizer --corpus data/sample/tinyshakespeare.txt --vocab 512 --dir runs/micro
./build/lumen_cli train   --dir runs/micro --corpus data/sample/tinyshakespeare.txt \
    --d-model 64 --heads 4 --layers 2 --steps 600 --batch 16 --seq 64 --lr 3e-3
./build/lumen_cli sample  --dir runs/micro --prompt "ROMEO:" --tokens 300   # KV-cached
./build/lumen_cli quantize --dir runs/micro --bits 8   # measures the perplexity cost
./build/lumen_cli cognition --dir runs/micro           # memory / retrieval / calibration study
./build/lumen_cli package --dir runs/micro --out model.lumenpkg   # portable model

# A GGUF checkpoint (Llama architecture, quantised): inspect it, then run it.
./build/lumen_cli gguf --file SmolLM2-135M-Instruct.Q2_K.gguf --info
./build/lumen_cli gguf --file SmolLM2-135M-Instruct.Q2_K.gguf --prompt "Name three colours:" \
    --tokens 64 --temp 0.6

python3 research/run_experiment.py --run runs/micro    # SVG curve + docs/EXPERIMENTS.md
cd python && python3 -m pytest                          # reference + parity tests
```

Everything is offline. No model is downloaded; the training text is a public-domain
corpus (`data/sample/tinyshakespeare.txt`).

---

## Repository layout

```
core/                 C++17 engine (the thing that does the maths)
  include/lumen/      public headers — tensor, ops, layers, optim, tokenizer, ...
  src/                implementations
  tests/              dependency-free test binary
  tools/lumen_cli.cpp command-line interface
python/
  lumen_ref/          NumPy reference implementation + checkpoint reader
  tests/              operator checks and C++/NumPy parity tests
research/             experiment reporting (SVG curves, markdown tables)
android/              Kotlin/Compose app + JNI bridge + NDK CMake
docs/                 architecture, mathematics, roadmap, testing, experiments
data/sample/          public-domain corpus
runs/                 training artefacts (checkpoints, metrics, samples)
```

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — module boundaries, data flow, file formats
* [docs/MATH_FOUNDATIONS.md](docs/MATH_FOUNDATIONS.md) — every equation, derived, with cost and stability notes
* [docs/TESTING.md](docs/TESTING.md) — what is verified, and the reasoning behind each tolerance
* [docs/HARDWARE.md](docs/HARDWARE.md) — measured hardware, memory arithmetic, Android limits
* [docs/ANDROID.md](docs/ANDROID.md) — app structure, JNI contract, how to build the APK
* [docs/ROADMAP.md](docs/ROADMAP.md) — phase status, known gaps, next steps
* [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — generated from real runs

## Design principles

1. **No fake functionality.** If something is not implemented, the README and UI say so.
2. **Measured, not asserted.** Throughput, loss, error and memory numbers come from the
   run that produced them; `bench` never quotes a spec sheet.
3. **Gradient-checked.** Every backward pass is compared against central finite
   differences. One real bug (a missing causal mask, which let the model read the token
   it was predicting) was caught by noticing an implausibly good loss curve, and one
   testing bug (a finite-difference step too large for embedding rows) was caught by the
   check disagreeing with itself. Both are documented in `docs/MATH_FOUNDATIONS.md`.
4. **One engine, three front ends.** The CLI, the tests and the Android `.so` compile the
   same sources — the phone cannot drift from the validated maths.
5. **CPU-first, float32, no fast-math.** `-ffast-math` is disabled on purpose: it breaks
   the gradient checks (see `core/CMakeLists.txt`).
