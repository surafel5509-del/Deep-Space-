# Architecture

## 1. Constraints that shaped the design

| Constraint | Consequence |
|---|---|
| Target hardware is a phone: 2–12 GB RAM, no reliable FP16/INT8 hardware, thermal throttling | float32 everywhere, CPU-first, one contiguous buffer per tensor, explicit memory accounting |
| The maths must be verifiable | hand-derived backward passes plus finite-difference checks, rather than an opaque autograd tape |
| The same code must run on desktop and Android | one static library (`lumen`), three front ends (CLI, tests, `liblumen.so` via JNI) |
| Long runs must survive being killed | checkpoint on an interval, append-only metrics, resume restores weights + optimizer + RNG |
| No package manager on device | zero third-party C++ dependencies; a 120-line test framework instead of gtest |

## 2. Module map

```
                         ┌──────────────────────────────┐
   CLI (tools/)          │  Android app (Kotlin/Compose)│
        │                └───────────────┬──────────────┘
        │                                │ JNI (android/app/src/main/cpp)
        ▼                                ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ trainer        orchestrates steps, LR schedule, checkpoints  │
 ├─────────────────────────────────────────────────────────────┤
 │ layers         Dense, LayerNorm, Embedding, MHA, Block,      │
 │                LumenLiteModel  (forward + analytic backward) │
 ├─────────────────────────────────────────────────────────────┤
 │ ops            softmax, layernorm, gelu, dropout, losses,    │
 │                gradient clipping                             │
 ├─────────────────────────────────────────────────────────────┤
 │ tensor         n-D float32 storage, matmul{,nt,tn},          │
 │                reductions, bias adds                         │
 ├──────────────┬──────────────┬──────────────┬────────────────┤
 │ optim        │ tokenizer    │ dataset      │ serialize /    │
 │ SGD, Adam,   │ byte-level   │ windows,     │ quantize /     │
 │ schedules    │ BPE          │ splits       │ bench          │
 ├──────────────┴──────────────┴──────────────┴────────────────┤
 │ cognition   vector memory, working memory, knowledge graph, │
 │             entropy / ECE / AUROC / temperature fitting,     │
 │             retrieval experiment (dense + BM25, with control)│
 ├─────────────────────────────────────────────────────────────┤
 │ inference   sampling, naive generation, KV-cached generation │
 └─────────────────────────────────────────────────────────────┘
```

Dependency direction is strictly downward: `tensor` knows nothing about layers, `ops`
knows nothing about models, and `trainer` is the only module that composes everything.
`python/lumen_ref` is a parallel, independent implementation that reads the same
checkpoint files; it never links against the C++ code, which is what makes the parity
test meaningful.

### Key types

| Type | File | Role |
|---|---|---|
| `Tensor` | `core/include/lumen/tensor.h` | shape + contiguous `std::vector<float>`; 2-D kernels |
| `Module` | `core/include/lumen/layers.h` | forward/backward/params interface |
| `Param` | same | `{name, value*, grad*}` — the optimizer and serializer both work from this |
| `LumenLiteConfig` | same | architecture; also the on-disk header |
| `ByteBpeTokenizer` | `core/include/lumen/tokenizer.h` | byte BPE, `id_to_bytes_` + merge ranks |
| `TokenDataset` | `core/include/lumen/dataset.h` | token stream, random/sequential batching |
| `Trainer` | `core/include/lumen/trainer.h` | step loop, metrics, checkpoints |
| `KvCache` | `core/include/lumen/layers.h` | per-layer K/V store for O(T) decoding; bounded by `block_size` |
| `Embedder`, `VectorMemory`, `WorkingMemory`, `KnowledgeGraph` | `core/include/lumen/cognition.h` | phase-8 modules — each a plain data structure, no hidden model |
| `LexicalIndex` | same | BM25 over token unigrams/bigrams, the retrieval baseline |
| `BenchReport` / `GenBench` | `core/include/lumen/bench.h` | measured throughput, naive vs cached generation |
| `Session` (Android) | `android/.../lumen_jni.cpp` | native handle owning model + optimizer + data |

## 3. Execution paths

### Training step
1. `TokenDataset::random_batch` samples `batch × seq` windows (drop-last semantics).
2. `LumenLiteModel::forward_ids` embeds tokens, adds learned positional embeddings, runs
   N pre-LN blocks, applies final LN and the (optionally tied) LM head.
3. `cross_entropy_mean` returns the mean loss and `dlogits = (softmax − onehot)/B`.
4. `LumenLiteModel::backward` walks the blocks in reverse, accumulating into each
   parameter's `grad`; the tied LM head gradient is added into the embedding table.
5. Gradients across all parameters are clipped by global L2 norm.
6. `Adam::step` applies the update; `zero_grad` clears.
7. Metrics are appended to `metrics.jsonl` (never rewritten, so a crash loses at most one
   line).

### Inference
`LumenLiteModel::generate` re-runs the full prefix for each new token and samples from the
final position (temperature, top-k, or greedy). This is the *reference* implementation;
it is O(T²) in attention work per generated token and is deliberately kept as the
correctness baseline for a future KV-cache path (see ROADMAP).

### Checkpoint
`save_checkpoint` writes header → config → training state → every parameter by **name**.
Loading matches names and refuses to load a file whose parameter count differs, so an
architecture change cannot silently produce a model with mis-bound weights.

## 4. Memory model

* One `std::vector<float>` per tensor, row-major, no views or aliasing. Aliasing is
  excluded on purpose: a stale view is the classic source of "gradients are subtly wrong"
  bugs.
* Training a model needs **16 bytes per parameter**: weights (4) + gradients (4) + Adam
  first moment (4) + Adam second moment (4). `training_memory_mb()` reports exactly this,
  and the Android app refuses a configuration that does not fit 35% of free RAM.
* Activations are the other cost: roughly `batch × seq × d_model × layers × k` floats for
  a few `k`. The attention matrix alone is `batch × heads × seq²` floats — at
  `batch=16, heads=4, seq=64` that is 1 MB, which is why `seq` is capped before `d_model`
  on small devices.
* Intermediate tensors are freed by scope exit; there is no allocator and no pool. Peak
  RSS is measured (`peak_rss_mb`) rather than predicted.

## 5. File formats

### Checkpoint (`.pt` / `.lumen`)
Little-endian; see `core/include/lumen/serialize.h` for the annotated layout.
Magic `LUMN`, version 2, config, training state, then named tensors. The Python reader in
`python/lumen_ref/checkpoint.py` is an independent parser of the same spec and is used by
the parity tests, which keeps the format documented by construction.

### Model package (`.lumenpkg`)
One file that carries everything needed to run a model elsewhere:

```
"LUMENPKG" | u32 version=1 | u32 tok_len | u32 ckpt_len | u32 cfg_len
tokenizer bytes | checkpoint bytes | config text
```

The header is 24 bytes and all lengths are explicit, so a truncated or foreign file is
rejected before any allocation. Round-trip is bit-exact in logit space (unit-tested);
`lumen package` writes one and immediately re-reads it so a corrupt artefact fails on the
machine that produced it, not on the phone.

### Tokenizer (`.json`, actually plain text)
```
lumen-bpe 1
<left> <right> <new_id>      # one line per merge, in rank order
```

### Metrics (`metrics.jsonl`)
One JSON object per line, appended as training proceeds. A leading `#` line records the
hyper-parameters so a metrics file is self-describing even if the run directory is moved.

## 6. Android integration

`android/app/src/main/cpp/CMakeLists.txt` compiles the *same* engine sources into
`liblumen.so`. The JNI bridge keeps an opaque `long` handle per session and enforces
resource limits at the boundary (the Kotlin side is not trusted):

| Kotlin (`NativeEngine`) | C++ | Notes |
|---|---|---|
| `create(...)` | `Java_..._create` | refuses > 6M parameters (~96 MiB of training state) |
| `loadCorpus(text, vocab, valFrac)` | `..._loadCorpus` | trains BPE, rebuilds the model if the vocab changed |
| `trainChunk(steps, ...)` | `..._trainChunk` | returns `{loss, gradNorm, step, tokens}`; Kotlin loops so "Stop" is instant |
| `validate(...)` | `..._validate` | sequential windows, no shuffle, comparable across steps |
| `generate(...)` | `..._generate` | returns decoded text |
| `save/load(path)` | `..._save/_load` | checkpoint + `.tok` sidecar |
| `bench(size, iters)` | `..._bench` | real matmul/forward timings on the device |

## 7. Concurrency

The engine is single-threaded. On Android, `LumenSession.train` runs on
`Dispatchers.Default` and reports progress on `Dispatchers.Main` once per chunk, so the
UI thread never blocks and cancellation is a coroutine cancellation between chunks rather
than a signal into native code. Parallel kernels (`#pragma omp`, NEON) are a roadmap item;
adding threads to `matmul_accum` is not worth it until the kernel is vectorised.

## 8. Known architectural debts

1. **No KV cache** — generation is quadratic in sequence length.
2. **Hand-written backward** — adding a new op means writing and gradient-checking its
   backward by hand. That is a deliberate trade (predictable memory, verifiable maths),
   but it does not scale to arbitrary graphs.
3. **`LumenLiteModel` owns `TransformerBlock*` raw pointers** — fine for a fixed
   architecture, but a `std::vector<std::unique_ptr<>>` would be safer.
4. **float32 only** — no mixed precision; on phones with FP16 SIMD this leaves roughly
   2× on the table.
5. **`matmul_accum` accumulates in float32** — relative error grows like `O(n·eps)`; the
   transposed variants use double accumulators.

## GGUF / Llama inference layer

Two modules sit beside the training stack, sharing only the maths primitives:

* `core/src/gguf.cpp` — file parsing plus dequantisation. The block layouts (QK_K = 256
  super-blocks, 4-bit scale/min nibbles, half-precision `d`/`dmin`) and the arithmetic are
  ports of llama.cpp's `ggml-common.h` / `ggml-quants.c`; the static asserts on block sizes
  are kept so a layout change cannot pass silently.
* `core/src/llama.cpp` — the Llama-architecture graph (RMSNorm → GQA + RoPE → SwiGLU) and
  the GPT-2 byte-level BPE tokenizer rebuilt from `tokenizer.ggml.*`. The tokenizer
  reproduces the byte→unicode table that makes `Ġ` mean a space.

Why not reuse the training graph: LUMEN LITE is a learned-position GPT trained from
scratch on a 512-token byte vocabulary; Llama is a different architecture with a 49k BPE
vocabulary, RoPE and grouped-query attention. They share tensors, threading and file I/O,
not layers — pretending otherwise would produce a subtly wrong model.

Verification: the graph is checked against an independent double-precision reference
implemented in the test file (max Δlogit 5.7e-09 on synthetic checkpoints), the
dequantisers against hand-built Q2_K blocks where a single non-zero 2-bit quant identifies
the exact output index, and the tokenizer by encode/decode round-trips including the space
encoding. Real-file parity against llama.cpp itself is listed as open work — the boundary
is documented rather than hidden.
