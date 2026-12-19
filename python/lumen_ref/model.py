"""NumPy re-implementation of the LUMEN LITE forward pass.

This exists to validate the C++ engine end-to-end: the same checkpoint is run
through both implementations and the logits are compared. It is *not* used for
training — see core/src/layers.cpp for the reference training path.
"""

from __future__ import annotations

import numpy as np

from . import ops
from .checkpoint import Checkpoint


def _dense(x: np.ndarray, w: np.ndarray, b: np.ndarray | None) -> np.ndarray:
    # y = x W^T + b, with W stored as [out, in] (PyTorch convention).
    y = x.astype(np.float64) @ w.astype(np.float64).T
    if b is not None:
        y = y + b.astype(np.float64)
    return y.astype(np.float32)


class LumenLiteNumpy:
    def __init__(self, ckpt: Checkpoint):
        self.cfg = ckpt.cfg
        self.p = ckpt.params
        self.tie = self.cfg.tie_embeddings

    # -- helpers ---------------------------------------------------------
    def _param(self, name: str) -> np.ndarray:
        if name not in self.p:
            raise KeyError(f"missing parameter {name}")
        return self.p[name]

    def _attn(self, x: np.ndarray, block: int, T: int) -> np.ndarray:
        cfg = self.cfg
        D, H = cfg.d_model, cfg.n_heads
        dh = D // H
        B = x.shape[0] // T

        def proj(prefix: str) -> np.ndarray:
            w = self._param(f"blocks.{block}.attn.{prefix}.W")
            b = self._param(f"blocks.{block}.attn.{prefix}.b")
            return _dense(x, w, b).reshape(B, T, D)

        q, k, v = proj("wq"), proj("wk"), proj("wv")
        out = np.zeros((B, T, D), dtype=np.float32)
        for bi in range(B):
            for h in range(H):
                sl = slice(h * dh, (h + 1) * dh)
                o, _ = ops.attention(q[bi, :, sl], k[bi, :, sl], v[bi, :, sl])
                out[bi, :, sl] = o
        flat = out.reshape(B * T, D)
        w = self._param(f"blocks.{block}.attn.wo.W")
        b = self._param(f"blocks.{block}.attn.wo.b")
        return _dense(flat, w, b)

    # -- forward ---------------------------------------------------------
    def logits(self, ids: list[int]) -> np.ndarray:
        cfg = self.cfg
        T = len(ids)
        if T > cfg.block_size:
            raise ValueError("sequence longer than block_size")
        tok = self._param("tok_emb.table")[np.asarray(ids, dtype=np.int64)]
        pos = self._param("pos_emb.table")[np.arange(T)]
        h = (tok.astype(np.float64) + pos.astype(np.float64)).astype(np.float32)

        for blk in range(cfg.n_layers):
            n1 = ops.layer_norm(
                h,
                self._param(f"blocks.{blk}.ln1.gamma"),
                self._param(f"blocks.{blk}.ln1.beta"),
            )
            h = (h.astype(np.float64) + self._attn(n1, blk, T).astype(np.float64)).astype(np.float32)

            n2 = ops.layer_norm(
                h,
                self._param(f"blocks.{blk}.ln2.gamma"),
                self._param(f"blocks.{blk}.ln2.beta"),
            )
            h1 = ops.gelu(_dense(n2, self._param(f"blocks.{blk}.fc1.W"),
                                 self._param(f"blocks.{blk}.fc1.b")))
            h2 = _dense(h1, self._param(f"blocks.{blk}.fc2.W"),
                        self._param(f"blocks.{blk}.fc2.b"))
            h = (h.astype(np.float64) + h2.astype(np.float64)).astype(np.float32)

        h = ops.layer_norm(h, self._param("ln_f.gamma"), self._param("ln_f.beta"))
        w = self._param("tok_emb.table") if self.tie else self._param("lm_head.W")
        # The C++ engine copies the tied embedding into the LM head each
        # forward pass, so an untied checkpoint stores lm_head.W explicitly.
        return (h.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)

    def loss(self, ids: list[int], targets: list[int]) -> tuple[float, float]:
        z = self.logits(ids)
        loss, _, acc = ops.cross_entropy(z, np.asarray(targets, dtype=np.int64))
        return loss, acc
