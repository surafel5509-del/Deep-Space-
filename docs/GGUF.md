# Running a real GGUF model with LUMEN

LUMEN has two model formats and two engines, on purpose:

| | LUMEN LITE (`.lumen`) | GGUF (`.gguf`) |
|---|---|---|
| Architecture | learned-position GPT, 512-token byte vocabulary | Llama: RoPE, grouped-query attention, SwiGLU, 49k BPE |
| Weights | float32, trained here | quantised (Q2_K … Q8_0), trained elsewhere |
| Can train? | yes | no — inference only |
| Typical size | 0.5–26 MB | 90 MB (SmolLM2-135M Q2_K) |
| Where in the app | Train / Explore | Chat |

## On the phone

1. **Models → Sample model download → Download sample.** This fetches
   `SmolLM2-135M-Instruct.Q2_K.gguf` (~90 MiB) from Hugging Face into the app's private
   storage and prints what the GGUF header says (architecture, tensor count, quantisation).
2. **Chat → Load model.** The weights are read into native memory once (~90 MiB) and stay
   there while the tab is open; leaving the tab frees them.
3. Type a message. Output appears after generation completes, with measured tokens/s.

Expect low single-digit tokens per second on a mid-range phone: every token is a full
forward pass over 135M quantised weights, dequantised row by row as the matrix-vector
product runs. That is the honest number; there is no cache of the past that makes it
faster than the arithmetic.

## On the desktop / in CI

```bash
cmake --build build -j
./build/lumen_cli gguf --file SmolLM2-135M-Instruct.Q2_K.gguf --info
./build/lumen_cli gguf --file SmolLM2-135M-Instruct.Q2_K.gguf --prompt "Hello" --tokens 64
```

`--info` reports: GGUF version, architecture, parameter count, the tensor type mix, and the
hyper-parameters (d_model, heads, kv heads, layers, ff, context). If a file cannot be used,
the error names the reason — a missing tensor, an unsupported architecture, a block that is
not 256-element aligned — instead of failing silently.

## What is verified, and what is not

Verified in this repository (`core/tests/test_gguf.cpp`, 7 tests):

* GGUF v1–v3 parsing against files written by the test suite's own writer.
* Dequantisation of F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K and
  Q6_K. The layouts and arithmetic are ported from llama.cpp (`ggml-common.h`,
  `ggml-quants.c`, MIT licence) and the block sizes are compile-time asserted. Q2_K is
  pinned by isolating single 2-bit quants and checking exactly which output index they move.
* The Llama graph (RMSNorm, RoPE, GQA + KV cache, SwiGLU, tied/untied head) against an
  independent double-precision reference written in the test: max |Δlogit| **5.7e-09**.
* Byte-level BPE encode/decode, including GPT-2's `Ġ` space encoding and control tokens.

Not verified here: logits parity with llama.cpp on the *real* SmolLM2 file. That needs the
90 MB checkpoint and a llama.cpp build in the same environment, and this development
container has neither. The claim made in the README is therefore "runs the file through our
own engine, tested against an independent reference", not "byte-identical to llama.cpp".

Known gaps for other GGUF models: `rope_scaling` variants (Llama 3 style), sliding-window
attention, MoE graphs, and batched prompt prefill.
