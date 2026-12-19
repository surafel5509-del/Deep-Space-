"""Cross-implementation parity: NumPy reference vs the C++ engine.

Skipped when the CLI or a trained checkpoint is missing, so the suite runs in
any checkout that has built the engine and executed a training run.
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lumen_ref import LumenLiteNumpy, load

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "build" / "lumen_cli"
RUN = ROOT / "runs" / "micro"


def _need_cli() -> Path:
    if not CLI.exists():
        pytest.skip("build/lumen_cli not built")
    return CLI


def _need_ckpt() -> Path:
    for name in ("best.pt", "ckpt.pt"):
        p = RUN / name
        if p.exists():
            return p
    pytest.skip("no trained checkpoint in runs/micro")


def cpp_logits(path: Path, ids: list[int]) -> np.ndarray:
    out = subprocess.run(
        [str(_need_cli()), "logits", "--model", str(path), "--tokens", ",".join(map(str, ids))],
        capture_output=True, text=True, check=True, cwd=ROOT,
    ).stdout.strip().splitlines()
    t = int(out[0].split()[1])
    v = int(out[0].split()[3])
    arr = np.vstack([np.array(line.split(), dtype=np.float32) for line in out[1:1 + t]])
    assert arr.shape == (t, v)
    return arr


def test_numpy_matches_cpp_forward():
    ckpt_path = _need_ckpt()
    model = LumenLiteNumpy(load(ckpt_path))
    ids = [17, 42, 300, 511, 64, 128, 256, 7]
    mine = model.logits(ids)
    theirs = cpp_logits(ckpt_path, ids)
    assert mine.shape == theirs.shape
    diff = np.abs(mine - theirs)
    print(f"\nmax |dlogit| = {diff.max():.3e}  mean = {diff.mean():.3e}")
    assert diff.max() < 2e-3


def test_numpy_matches_cpp_loss():
    ckpt_path = _need_ckpt()
    model = LumenLiteNumpy(load(ckpt_path))
    ids = [10, 11, 12, 13, 14, 15]
    targets = [11, 12, 13, 14, 15, 16]
    out = subprocess.run(
        [str(_need_cli()), "logits", "--model", str(ckpt_path),
         "--tokens", ",".join(map(str, ids)), "--targets", ",".join(map(str, targets))],
        capture_output=True, text=True, check=True, cwd=ROOT,
    ).stdout
    cpp_loss = float([l for l in out.splitlines() if l.startswith("loss")][0].split()[1])
    py_loss, _ = model.loss(ids, targets)
    assert py_loss == pytest.approx(cpp_loss, abs=2e-3)


def test_metrics_file_is_well_formed():
    m = RUN / "metrics.jsonl"
    if not m.exists():
        pytest.skip("no metrics yet")
    recs = [json.loads(l) for l in m.read_text().splitlines() if l.strip() and not l.startswith("#")]
    assert recs
    for rec in recs:
        for k, v in rec.items():
            assert np.isfinite(v), f"non-finite metric {k}={v}"
