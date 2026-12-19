"""Reference (NumPy) implementations of the LUMEN operators.

Purpose: an *independent* second implementation used to cross-check the C++
engine. When two implementations written from the same equations agree to
float32 precision, a shared typo is unlikely; when they disagree, one of them
has a bug and the difference localises it.

Everything is written for clarity over speed, and documented with the
equations it implements.
"""

from __future__ import annotations

import numpy as np

EPS_LN = 1e-5


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """softmax(x)_i = exp(x_i - max) / sum_j exp(x_j - max).

    The max subtraction is not cosmetic: exp(89) overflows float32, and any
    logit above that would turn the whole row into NaN without it.
    """
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = EPS_LN):
    """y = (x - mu) / sqrt(var + eps) * gamma + beta, with population variance
    (divide by D, not D-1) and one (mu, var) pair per row."""
    x64 = x.astype(np.float64)
    mu = x64.mean(axis=-1, keepdims=True)
    var = x64.var(axis=-1, keepdims=True)
    xhat = (x64 - mu) / np.sqrt(var + eps)
    return (xhat * gamma.astype(np.float64) + beta.astype(np.float64)).astype(np.float32)


def gelu(x: np.ndarray) -> np.ndarray:
    """Tanh approximation of GELU (Hendrycks & Gimpel 2016):
    0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."""
    c = np.float32(np.sqrt(2.0 / np.pi))
    x = x.astype(np.float32)
    inner = c * (x + np.float32(0.044715) * x**3)
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(inner))


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray, float]:
    """Mean cross entropy over a batch.

        L = (1/B) sum_b [ logsumexp(z_b) - z_b[y_b] ]
        dL/dz_b = (softmax(z_b) - onehot(y_b)) / B

    Returns (loss, gradient, top-1 accuracy).
    """
    z = logits.astype(np.float64)
    m = z.max(axis=1, keepdims=True)
    lse = (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True))).squeeze(1)
    b = z.shape[0]
    rows = np.arange(b)
    loss = float((lse - z[rows, targets]).mean())

    p = np.exp(z - lse[:, None])
    grad = p.copy()
    grad[rows, targets] -= 1.0
    grad /= b
    acc = float((z.argmax(axis=1) == targets).mean())
    return loss, grad.astype(np.float32), acc


def causal_mask(T: int) -> np.ndarray:
    """0 on and below the diagonal, -inf above it."""
    m = np.triu(np.ones((T, T), dtype=np.float32), k=1)
    return np.where(m > 0, -np.inf, 0.0).astype(np.float32)


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, causal: bool = True) -> np.ndarray:
    """Scaled dot-product attention for one (batch, head) slice:

        Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V

    Q, K, V are [T, d_k] (or [T, d_v] for V). The 1/sqrt(d_k) factor keeps the
    logit variance near 1 when q and k entries are unit-variance, which is what
    stops softmax from saturating at depth.
    """
    d_k = q.shape[-1]
    scores = (q.astype(np.float64) @ k.astype(np.float64).T) / np.sqrt(d_k)
    if causal:
        scores = scores + causal_mask(scores.shape[-1])
    p = softmax(scores)
    return (p.astype(np.float64) @ v.astype(np.float64)).astype(np.float32), p
