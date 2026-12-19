# Mathematical foundations

Every operator in the engine, with its equation, its backward pass, its cost, and the
numerical reason it is written the way it is. Notation: `x ∈ R^n` is a row of activations,
`W ∈ R^{m×n}` a weight matrix, `b ∈ R^m` a bias, `⊙` elementwise product, `1` a vector of
ones, shapes are row-major (`[rows, cols]`).

---

## 1. Linear algebra kernels

**Matrix product.** `C = A B`, `C_ij = Σ_k A_ik B_kj`, with `A ∈ R^{M×K}`, `B ∈ R^{K×N}`.

* Flops: `2 M K N` (one multiply + one add per MAC).
* Implemented as `i-k-j` loops (`core/src/tensor.cpp`): the inner loop streams `B` row `k`
  contiguously and keeps `C` row `i` in cache. `i-j-k` was measured ~2.3× slower at the
  sizes we use because it re-streams `B`'s columns.
* Accumulation is float32 in `matmul_accum`; the error of a length-`n` dot product grows
  like `O(n·ε)` in the worst case and `O(√n·ε)` for random signs. At `n = 4096` the test
  measures `2.8e-5` relative error — acceptable for training, but it is why the backward
  matmuls use a double accumulator.
* Variants: `matmul_nt(A,B) = A Bᵀ` (used by every `Dense` forward and by attention
  scores), `matmul_tn(A,B) = AᵀB` (used by attention's `dV` and by weight gradients).

**Why transposed forms exist.** A `Dense` layer stores `W ∈ R^{out×in}` (PyTorch layout),
so the forward is `x Wᵀ`. Computing `Wᵀ` explicitly would cost an extra allocation and a
copy per step; `matmul_nt` fuses the transpose into the inner loop instead.

---

## 2. Affine layer

Forward, for a batch `X ∈ R^{B×n}`:

```
Y = X Wᵀ + 1 bᵀ                     Y ∈ R^{B×m}
```

Backward, given `dY = ∂L/∂Y`:

```
dW = dYᵀ X        ∈ R^{m×n}         dW_ji = Σ_b dY_bj X_bi
db = dYᵀ 1        ∈ R^m
dX = dY W         ∈ R^{B×n}         dX_bi = Σ_j dY_bj W_ji
```

All three are one matmul each; the `i-k-j` kernel is reused. Gradients **accumulate**
(`+=`) rather than assign, which is what makes gradient accumulation over micro-batches
and weight tying work without a second code path.

**Initialisation (He et al. 2015).** With `W_ij ~ N(0, σ²)` and inputs of variance 1,
`Var[Y_j] = n σ²`; choosing `σ² = 2/n` keeps the pre-activation variance at 2, which is the
fixed point for ReLU-family activations (they halve the variance). `init::he_std` returns
`√(2/fan_in)`. The LM head is additionally scaled by `1/√(2·n_layers)` (GPT-2 residual
scaling) so residual-stream variance does not grow with depth.

---

## 3. Activations

**ReLU.** `f(z) = max(0, z)`, `f'(z) = 1[z > 0]`. Not used in LUMEN LITE (GELU is
smoother and trains better in small transformers) but implemented and tested.

**GELU, tanh approximation** (Hendrycks & Gimpel 2016):

```
f(x) = ½ x (1 + tanh(c (x + a x³))),       c = √(2/π), a = 0.044715
f'(x) = ½ (1 + t) + ½ x (1 − t²) · c (1 + 3 a x²),   t = tanh(c (x + a x³))
```

The exact form uses `erf`; the tanh form differs from it by at most ~1.5e-4 over
`|x| ≤ 3` (measured in `test_ops.cpp`), which is why the reference-value test uses a
`5e-4` tolerance rather than `1e-4`.

**Sigmoid / tanh** are provided for experiments; both report the derivative from the
*output* (`σ'(z) = σ(1−σ)`) to avoid recomputing an exponential in backward.

---

## 4. Softmax and its Jacobian

```
softmax(z)_i = exp(z_i) / Σ_j exp(z_j)
```

**Stability.** `exp(z)` overflows float32 at `z > 88.7` and underflows to 0 below `-103`.
Subtracting the row maximum is exact in the mathematical sense (the ratio is unchanged)
and bounds the largest exponent at 0:

```
softmax(z)_i = exp(z_i − m) / Σ_j exp(z_j − m),    m = max_j z_j
```

Test `softmax_is_numerically_stable` feeds logits `[1000..1003]` and asserts finite,
normalised output — without the shift this is `inf/inf = NaN`.

**Jacobian.** For a single row, `∂p_i/∂z_j = p_i(δ_ij − p_j)`. Multiplying by an upstream
`dp`:

```
dz_j = p_j (dp_j − Σ_i dp_i p_i)
```

This is the form used in `softmax_rows_backward` (an `O(n)` vector-Jacobian product rather
than an `O(n²)` matrix). Sanity property: `Σ_j dz_j = 0` for any `dp`, which is asserted in
the tests and is the first thing to break if the formula is wrong.

---

## 5. Layer normalisation

Per row `x ∈ R^D` (Ba, Kiros & Hinton 2016):

```
μ = (1/D) Σ_i x_i
σ² = (1/D) Σ_i (x_i − μ)²          (population variance)
x̂_i = (x_i − μ) / √(σ² + ε)
y_i = γ_i x̂_i + β_i
```

`ε = 1e-5` inside the square root, not outside: it bounds `1/σ` for constant rows, where
`σ = 0` would otherwise produce `inf·0 = NaN`.

**Backward.** With `g_i = ∂L/∂y_i`, `dx̂_i = g_i γ_i`:

```
∂L/∂β_i  = g_i
∂L/∂γ_i  = g_i x̂_i
∂L/∂σ²   = Σ_i dx̂_i (x_i − μ) · (−½)(σ² + ε)^{−3/2}
∂L/∂μ    = Σ_i dx̂_i · (−1/√(σ²+ε)) + ∂L/∂σ² · (−2/D) Σ_i (x_i − μ)
∂L/∂x_i  = dx̂_i/√(σ²+ε) + ∂L/∂σ² · 2(x_i − μ)/D + ∂L/∂μ / D
```

This treats `μ` and `σ²` as functions of `x` (the full formula), not the simplified
"gradient sums to zero" variant. Both are correct only if `ε = 0`; with `ε > 0` the
simplified form is wrong, and the difference is exactly what the finite-difference check
catches. Verified to `7e-6` relative error.

**Why pre-LN.** `h = x + Attn(LN(x))` keeps an unnormalised residual path from input to
output, so gradients reach early layers without passing through normalisation — the
standard fix for deep transformer instability (Xiong et al. 2020). Final `ln_f` before the
LM head is still required.

---

## 6. Cross-entropy

For logits `z ∈ R^V` and target `y`:

```
L = −log softmax(z)_y = logsumexp(z) − z_y
∂L/∂z_i = softmax(z)_i − 1[i = y]
```

With a batch of `B` rows the reported loss is the mean and the gradient is divided by `B`
(the `/B` is applied inside `cross_entropy_mean`, so `dlogits` is directly usable).

**Stability.** `logsumexp(z) = m + log Σ exp(z_i − m)` — same overflow argument as softmax.

**Interpretation.** `L` is in nats per token. `perplexity = exp(L)`; `bits/token =
L / ln 2`. Uniform guessing over a `V`-token vocabulary gives `L = ln V`, which is the
reference line drawn in the experiment report rather than a claim about quality.

---

## 7. Multi-head self-attention

For one head with `Q = X W_q`, `K = X W_k`, `V = X W_v` (each `∈ R^{T×d_k}`):

```
S = Q Kᵀ / √d_k            ∈ R^{T×T}      scaled scores
P = softmax_rows(S)                       attention weights (each row sums to 1)
O = P V                    ∈ R^{T×d_v}
```

Heads are concatenated along the feature axis and projected: `Y = [O_1 … O_h] W_o`.

**Why `1/√d_k`.** If `q_i, k_j` have i.i.d. entries with variance 1, then `q·k` has
variance `d_k`; dividing by `√d_k` restores unit variance, keeping `softmax` out of its
saturated (near-one-hot) regime where gradients vanish. `test_attention_scaling_controls_logit_variance`
asserts the standard deviation lands near 1.

**Causal mask.** For a decoder, position `t` may only attend to `≤ t`:

```
S_ij = −∞  for j > t      ⇒ P_ij = 0
```

Because `exp(−∞) = 0`, the mask needs no special case in the backward pass: `dS_ij = 0`
there automatically. Row `t` always keeps `j = t`, so no row is entirely `−∞`.

> This mask was **missing in the first implementation**. Training loss collapsed to 0.20
> nats (validation 1.07) after 275 steps because the model could read the token it was
> asked to predict. It was caught by noticing the curve was too good for a 137k-parameter
> model, and it is now guarded by `model_is_causal` and `attention_head_outputs_are_causal`.

**Backward.** Given `dO`:

```
dV = Pᵀ dO
dP = dO Vᵀ
dS = P ⊙ (dP − rowsum(dP ⊙ P))          (softmax VJP, §4)
dS ← dS / √d_k                          (undo the forward scaling)
dQ = dS K
dK = dSᵀ Q
```

then `dW_q = Xᵀ dQ`, `dW_o = concat(O)ᵀ dY`, and so on. Verified to `1.2e-4` relative
error per projection.

**Cost.** Forward `O(T² d_k)` per head for scores and `O(T² d_v)` for the weighted sum;
memory `O(T²)` per head for `P` (kept for backward). The `batch × heads × T²` term is the
dominant memory cost at longer sequences, which is why the Android presets cap `seq` first.

---

## 8. Optimisation

**SGD with momentum** (Sutskever et al. 2013): `v ← μv + g`, `θ ← θ − ηv`. With Nesterov:
`θ ← θ − η(g + μv)`.

**Adam** (Kingma & Ba 2015), with bias correction:

```
m_t = β₁ m_{t−1} + (1−β₁) g_t
v_t = β₂ v_{t−1} + (1−β₂) g_t²
m̂_t = m_t / (1−β₁^t),   v̂_t = v_t / (1−β₂^t)
θ_t = θ_{t−1} − η m̂_t / (√v̂_t + ε)
```

Written in the equivalent fused form `θ −= (η √(1−β₂^t)/(1−β₁^t)) · m/(√v + ε)`, with the
bias-correction factors computed in **double**: at `t = 1`, `1 − 0.999^1 = 1e-3`, and
float32 rounding there produces a visibly wrong first step.

**AdamW** (Loshchilov & Hutter 2019) decouples weight decay: `θ ← θ − ηλθ` applied
separately from the adaptive step, so large-gradient parameters are not decayed less. The
engine implements both (`decoupled_decay` flag).

**Memory.** Adam keeps two extra buffers per parameter — 8 extra bytes/parameter on top of
weights and gradients, which is the single biggest reason a phone cannot train what it can
run.

**Learning-rate schedule.** Linear warmup for the first 5% of steps, then cosine decay to
`min_lr`:

```
η(t) = η_min + ½(η_max − η_min)(1 + cos(π · (t/T − w)/(1 − w)))
```

Warmup matters because Adam's early second-moment estimate is built from very few samples
and its effective step size is large.

**Gradient clipping.** Global-norm clipping: if `‖g‖₂ > c`, scale every gradient by
`c/‖g‖₂`. The norm is computed *before* clipping and logged, because a growing gradient
norm is the earliest signal of divergence.

---

## 9. Quantisation

Symmetric per-output-channel (per-row) int8:

```
s_r = max_i |W_ri| / q_max,      q_max = 127 (8-bit)
q_ri = round(W_ri / s_r) ∈ [−q_max, q_max]
Ŵ_ri = q_ri · s_r
```

**Error bound.** `|W_ri − Ŵ_ri| ≤ s_r/2`, so the relative error of a row is bounded by
`q_max^{−1} = 1/127 ≈ 0.8%` independent of the row's scale. That independence is exactly
why per-channel beats per-tensor: transformer rows differ in norm by an order of magnitude,
and a single global scale would quantise small rows to zero.

Total error is reported as a Frobenius ratio `‖W − Ŵ‖_F / ‖W‖_F` (measured 0.3–0.4% at
8 bits) and, more usefully, as the **change in validation loss** after replacing every
weight with its reconstruction — see `lumen quantize`.

Reduced-bit variants (`quantize_rows_reduced_bits`) use `q_max = 2^{b−1} − 1`, and the test
suite asserts error grows monotonically as `b` shrinks (8 → 6 → 4 → 3 bits).

---

## 10. Reproducibility

All randomness comes from PCG32 (O'Neill 2014) with explicit seeds and streams:
weight init, batch sampling and generation each get their own stream. `std::mt19937` +
`std::normal_distribution` are avoided because the standard does not pin the distribution
algorithm, so the same seed produces different numbers on different standard libraries.
The checkpoint stores the generator state, so a resumed run continues the same batch
sequence instead of replaying it. Test `training_is_reproducible_for_a_fixed_seed` asserts
bit-identical loss across two independent runs with the same seed.

---

## 11. Complexity summary

| Operation | Time | Memory |
|---|---|---|
| `Dense` forward/backward | `O(B·n·m)` | `O(B·m)` activations |
| LayerNorm | `O(B·D)` | `O(B·D)` (cached `x̂`) |
| Attention (per layer) | `O(B·T²·d + B·T·d²)` | `O(B·h·T²)` for `P` |
| Whole model, per token | `O(n_layers·(T·d + d²·k))` | weights + activations |
| Adam step | `O(P)` | `3P` floats (θ, m, v) |
| BPE encode | `O(len · merges)` worst case | `O(vocab)` merge table |
| Generation of `N` tokens (no cache) | `O(N·T²·d)` | `O(T·V)` logits |

`P` = parameters, `B` = batch, `T` = sequence length, `d` = `d_model`, `V` = vocabulary.

---

## 12. What none of this claims

The equations above describe a small autoregressive language model and its training
procedure. Nothing here constitutes reasoning, planning, memory in the cognitive sense, or
understanding. The "cognitive engine" of the original brief (working memory, knowledge
graphs, inference) is **not implemented**; see `docs/ROADMAP.md`, phase 8.
