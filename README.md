# PROJECT LUMEN AI

A lightweight, offline-first AI research and model-development ecosystem designed for
Android-class hardware: a C++17 numerical engine, a real transformer language model you
can train on a phone, a Kotlin/Compose Android application, and a Python reference
implementation used to cross-check the C++ maths.

**Status: phases 1–7 and 10 are implemented and tested; phase 8 (cognitive modules) and
parts of 9/11 are not.** See [docs/ROADMAP.md](docs/ROADMAP.md) for a per-item, honest
breakdown — including the things that do *not* work yet.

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
| Android app (Compose UI + JNI onto the same engine) | **source complete, not built here** | this sandbox has no JDK/Android SDK; see [docs/ANDROID.md](docs/ANDROID.md) |
| KV-cache inference (O(T) per token instead of O(T²)) | **not implemented** | generation re-runs the prefix; documented in ROADMAP |
| GPU backend, int8×int8 kernels, cognitive/reasoning modules | **not implemented** | ROADMAP phases 8–10 |
| Any claim of "understanding", "reasoning", or AGI | **no** | the model is a 137k-parameter next-token predictor |

Baseline numbers from the demo run (Shakespeare, 1.1 MB, vocabulary 512): a
**136,960-parameter** model trained for **1,800 steps / 1.84M tokens / 439 seconds** on
this 2-core container reaches **validation loss 2.52 nats/token, perplexity 12.45**
(3.64 bits/token). A uniform predictor would score 6.24 nats, so it has learned real
structure — but the sample text has Shakespeare's *shape* (speaker names in capitals,
line and punctuation structure) and invents most of its words:

```text
MERCUTIO:
Haves he? I have struid the head friender.
You shall not the preglined to this, of more spawnals
```

That is what a 137k-parameter model trained for seven minutes looks like, and it is the
number reported rather than a flattering one. Weight-only int8 quantisation costs
**+0.0003 nats** on this checkpoint (4-bit: +0.038).
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) has the curve, the tables and the method.

---

## Quick start (desktop / CI)

```bash
cmake -S core -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/tests/lumen_tests            # 64 tests, ~1000 assertions
./build/lumen_cli bench              # measured GFLOP/s on *this* machine
./build/lumen_cli tokenizer --corpus data/sample/tinyshakespeare.txt --vocab 512 --dir runs/micro
./build/lumen_cli train   --dir runs/micro --corpus data/sample/tinyshakespeare.txt \
    --d-model 64 --heads 4 --layers 2 --steps 600 --batch 16 --seq 64 --lr 3e-3
./build/lumen_cli sample  --dir runs/micro --prompt "ROMEO:" --tokens 300
./build/lumen_cli quantize --dir runs/micro --bits 8   # measures the perplexity cost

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
