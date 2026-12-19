"""Minimal reader/writer for the LUMEN checkpoint format.

Format (little-endian), as emitted by core/src/serialize.cpp:

    magic        4 bytes  b"LUMN"
    version      uint32   (2)
    config       int32 vocab, int32 d_model, int32 n_heads, int32 n_layers,
                 int32 block_size, int32 mlp_mult, float32 dropout,
                 uint8 tie_embeddings, float32 init_std
    train state  int32 step, int64 tokens_seen, uint64 rng_state,
                 float64 best_val_loss, uint32 note_len, note bytes
    parameters   uint32 count, then per tensor:
                   uint32 name_len, name, uint32 rank, rank x int32 dims,
                   numel x float32

The reader is deliberately strict: unknown magic, version, or a size that
does not match the declared shape raises instead of returning zeros.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"LUMN"
VERSION = 2


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int
    n_heads: int
    n_layers: int
    block_size: int
    mlp_mult: int
    dropout: float
    tie_embeddings: bool
    init_std: float

    def __str__(self) -> str:
        return (
            f"vocab={self.vocab_size} d_model={self.d_model} heads={self.n_heads} "
            f"layers={self.n_layers} block={self.block_size} mlp={self.mlp_mult} "
            f"dropout={self.dropout:.2f} tie={int(self.tie_embeddings)}"
        )


@dataclass
class TrainState:
    step: int = 0
    tokens_seen: int = 0
    rng_state: int = 0
    best_val_loss: float = float("inf")
    note: str = ""


@dataclass
class Checkpoint:
    cfg: ModelConfig
    state: TrainState
    params: dict[str, np.ndarray] = field(default_factory=dict)

    def num_params(self) -> int:
        return int(sum(p.size for p in self.params.values()))


def _read_exact(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise ValueError(f"unexpected end of file: wanted {n} bytes, got {len(b)}")
    return b


def load(path: str | Path) -> Checkpoint:
    with open(path, "rb") as f:
        magic = _read_exact(f, 4)
        if magic != MAGIC:
            raise ValueError(f"{path}: not a LUMEN checkpoint")
        (version,) = struct.unpack("<I", _read_exact(f, 4))
        if version != VERSION:
            raise ValueError(f"{path}: unsupported version {version}")

        cfg = ModelConfig(*struct.unpack("<iiiiiifBf", _read_exact(f, 4 * 6 + 4 + 1 + 4)))
        cfg.tie_embeddings = bool(cfg.tie_embeddings)

        # "<" disables alignment: 4 + 8 + 8 + 8 = 28 bytes, not 24.
        step, tokens, rng_state, best = struct.unpack("<iqQd", _read_exact(f, 28))
        (note_len,) = struct.unpack("<I", _read_exact(f, 4))
        note = _read_exact(f, note_len).decode("utf-8") if note_len else ""
        state = TrainState(step=step, tokens_seen=tokens, rng_state=rng_state,
                           best_val_loss=best, note=note)

        (count,) = struct.unpack("<I", _read_exact(f, 4))
        params: dict[str, np.ndarray] = {}
        for _ in range(count):
            (name_len,) = struct.unpack("<I", _read_exact(f, 4))
            name = _read_exact(f, name_len).decode("utf-8")
            (rank,) = struct.unpack("<I", _read_exact(f, 4))
            if not 1 <= rank <= 4:
                raise ValueError(f"corrupt rank {rank} for {name}")
            dims = struct.unpack("<" + "i" * rank, _read_exact(f, 4 * rank))
            numel = int(np.prod(dims))
            arr = np.frombuffer(_read_exact(f, 4 * numel), dtype="<f4").astype(np.float32)
            params[name] = arr.reshape(dims)
        return Checkpoint(cfg=cfg, state=state, params=params)


def load_tokenizer_merges(path: str | Path) -> list[tuple[int, int, int]]:
    """Reads the text merge table written by ByteBpeTokenizer::save."""
    merges: list[tuple[int, int, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline()
        if not header.startswith("lumen-bpe"):
            raise ValueError(f"{path}: not a LUMEN BPE merge file")
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                merges.append((int(parts[0]), int(parts[1]), int(parts[2])))
    return merges
