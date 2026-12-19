# Testing and validation

The suite is a single dependency-free binary (`build/tests/lumen_tests`) — **86 tests,
1,113 assertions** — plus a small pytest suite that checks the NumPy reference and its
agreement with the C++ engine.

```bash
cmake --build build -j && ./build/tests/lumen_tests        # engine
cd python && python3 -m pytest                             # reference + parity
```

A test name can be passed as an argument to run a single case:
`./build/tests/lumen_tests grad_attention`.

## 1. Why a custom framework

`gtest` is larger than the engine's entire `ops` module, and this project must build
offline on a machine with no package manager. `core/tests/test_framework.h` is ~120 lines:
registration by static initialiser, `CHECK`/`CHECK_NEAR`, per-test exception trapping, and
a summary line. It reports the file and line of every failure and exits non-zero, which is
all CI needs.

## 2. What each layer of testing guarantees

### Mathematical correctness
| Test | Guarantee |
|---|---|
| `tensor_matmul_known_values`, `_non_square`, `_nt_matches_explicit_transpose`, `_tn_identity` | kernels agree with hand-computed results and with each other through transposition identities (`A^T A` symmetric positive) |
| `tensor_dot_product_precision` | float32 accumulation error at `n = 4096` stays at ~3e-5 relative |
| `softmax_*` | rows normalise, overflow is impossible, **shift invariance**, and the VJP sums to zero |
| `layernorm_*` | output has zero mean and unit variance per row; affine parameters behave |
| `gelu_matches_reference_values` | tanh approximation within 5e-4 of exact `erf` GELU |
| `cross_entropy_*` | uniform logits give exactly `ln V`; the gradient is `(p − onehot)/B` and sums to zero; accuracy counts top-1 |

### Gradients (the most important layer)
`test_gradients.cpp` compares every analytic backward against central finite differences

```
∂L/∂θ ≈ (L(θ + h) − L(θ − h)) / 2h
```

for `Dense` weights and biases, LayerNorm `γ`/`β`, all four attention projections, and the
whole model (embeddings, final norm, a block's `wq` and `fc1`, LM head). Measured worst
relative errors: **1e-6 to 1.2e-4**.

Two things this exposed during development:
* **Step size matters.** With `h = 1e-2` on embedding entries the numerical estimate was
  off by 90% (loss curvature, not an engine bug); the tests now use `h = 3e-4` for
  embedding rows and document why.
* **`-ffast-math` breaks this.** It is disabled in `core/CMakeLists.txt` with a comment, so
  nobody re-enables it for a few percent of speed.

### Training behaviour
| Test | Guarantee |
|---|---|
| `training_reduces_loss_on_a_structured_task` | 120 steps take loss from 2.04 → 0.004 on a periodic task (a real optimisation run, not a mock) |
| `training_is_reproducible_for_a_fixed_seed` | two runs with seed 123 produce identical loss to 1e-6 |
| `training_resumes_from_checkpoint` | resuming at step 40 continues to 60 with the token counter and weights intact |
| `adam_matches_reference_quadratic_descent`, `sgd_momentum_reaches_optimum` | optimisers reach known minima |
| `lr_schedule_shape` | warmup rises, cosine falls, ends at `min_lr`; step decay halves per period |

### Architecture invariants
| Test | Guarantee |
|---|---|
| `model_is_causal` | changing tokens after position `t` cannot change logits at `≤ t`, **and** the outputs do change afterwards (so the test cannot pass vacuously) |
| `attention_head_outputs_are_causal` | same property at the attention level |
| `model_rejects_sequence_longer_than_block` | the context limit is enforced, not silently truncated |
| `tied_and_untied_models_agree_on_weight_sharing` | tying really shares weights |

### Serialisation and quantisation
Bitwise checkpoint round-trip, Adam-moment recovery, metadata inspection, rejection of
wrong architecture and bad magic; quantisation error bounded by half a step, zero rows
preserved, error monotone in bit width, and int8 matmul within 1% of the float path.

The portable `.lumenpkg` container (`package_roundtrip_preserves_logits`,
`package_rejects_foreign_file`) is held to the same standard as the checkpoint: the
re-loaded model must reproduce the original logits **exactly** (measured max |Δlogit| =
0.000e+00), and a foreign file must be rejected rather than parsed as garbage.

### Incremental inference (KV cache)
| Test | Guarantee |
|---|---|
| `kv_cache_reproduces_full_sequence_logits` | cached single-token decoding matches one batched forward to **7.45e-08** |
| `kv_cache_greedy_matches_naive_generation` | the cached generator emits the same tokens as `generate()` |
| `kv_cache_matches_naive_across_the_context_boundary` | identical output when generation crosses `block_size`, where the cache can no longer be used |
| `kv_cache_rejects_positions_beyond_capacity`, `kv_cache_reset_clears_length` | the cache is a bounded, reusable buffer and fails loudly instead of overrunning |

### Cognitive modules (phase 8)
`test_cognition.cpp` covers the vector memory (ranking, filtering, capacity, recency),
working memory (eviction, LRU touch on read), the knowledge graph (transitive closure,
duplicate and trivial-fact rejection, query direction), entropy/ECE/AUROC/temperature
fitting against hand-computed values, and the retrieval experiment's control arm.

The temperature test is deliberately adversarial: targets are sampled from
`softmax(z/2)` and the fit must recover `T ≈ 2` (measured 2.10 on a 0.1 grid). A
temperature fit that returned 1.0 for everything would pass a weaker test and fail this
one.

## 3. Cross-implementation parity

`python/tests/test_parity_cpp.py` loads a real checkpoint with an independent NumPy
implementation (`python/lumen_ref/model.py`) and compares the logits with
`lumen_cli logits`. This catches errors that a self-consistent C++ test cannot: a wrong
convention (transposed weight, off-by-one in the position embedding, wrong head split)
shows up immediately as a large `Δlogit`. Current agreement: **max |Δlogit| ≈ 1e-4** on
logits of magnitude ~10, i.e. float32-level.

The parity tests `skip` (not fail) when the CLI or a checkpoint is absent, so a fresh clone
can run the suite before training anything.

## 4. Continuous integration

`.github/workflows/ci.yml` runs on every push and has three jobs:

| Job | What it does |
|---|---|
| `Engine` | Release build, the 86-test suite, NumPy parity, then an end-to-end smoke run (`tokenizer → train → sample → logits → quantize → package → cognition → bench`) with its artefacts uploaded |
| `Android APK` | JDK 17 + SDK 34 + NDK, `gradle :app:assembleDebug`, APK uploaded as `lumen-apk` |
| `Summary` | fails the workflow if either job fails, so a red badge is honest |

The dev container cannot build the app at all, so CI is the only place the Android source is
compiled. It immediately paid for itself: the first successful compile of `ModelsScreen`
failed on `File(context.filesDir)` (no such constructor), which had survived several careful
reviews because nobody could run `kotlinc`.

## 5. What is *not* covered

* **No Android instrumentation tests.** They require a device/emulator and a working
  Gradle build; neither exists in this sandbox. The JNI layer is therefore compiled-checked
  only on desktop by the shared sources (the bridge itself has never been executed).
* **No long-run stability test.** A multi-hour run may still diverge; the trainer aborts on
  non-finite values only implicitly (the `std::isfinite` checks live in `all_finite`, which
  the CLI does not yet call every step).
* **No fuzzing** of the checkpoint package parser or tokenizer. Considered, not done.
  The parser does validate magic, version and explicit lengths before allocating.
* **`generate_cached` is not bit-identical to `generate` past the context window** — it
  re-encodes the window in one batched forward instead of 64 single-token steps, which
  moves logits by ~1e-7. Tokens are identical in the tests, but a near-tie in sampling
  could in principle diverge. This is documented rather than hidden.
* **Thermal behaviour is policy, not measurement.** `HardwareProfile` reads the platform's
  thermal status; nothing here has verified that the policy avoids throttling on a real
  phone.
