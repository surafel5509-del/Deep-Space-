#!/usr/bin/env python3
"""Measures the accuracy cost of weight-only quantisation.

For each bit width it runs `lumen_cli quantize`, which replaces every Dense weight
matrix with its quantised reconstruction and then evaluates the *same* validation
split before and after. The result is a real perplexity delta, not an estimate.

Writes `<run>/quantize.json`, which `run_experiment.py` folds into the report.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "build" / "lumen_cli"


def run_quantize(run: str, corpus: str, bits: int) -> dict:
    out = subprocess.run(
        [str(CLI), "quantize", "--dir", run, "--bits", str(bits), "--corpus", corpus],
        capture_output=True, text=True, check=True, cwd=ROOT,
    ).stdout
    rec = {"bits": bits}
    m = re.search(r"mean rel\. error\s*:\s*([\d.]+)%", out)
    if m:
        rec["mean_rel"] = float(m.group(1)) / 100.0
    m = re.search(r"max ([\d.]+)%", out)
    if m:
        rec["max_rel"] = float(m.group(1)) / 100.0
    m = re.search(r"val loss\s*:\s*([\d.]+) -> ([\d.]+)", out)
    if m:
        rec["val_loss"] = float(m.group(2))
        rec["delta"] = float(m.group(2)) - float(m.group(1))
    else:
        rec["val_loss"] = None
        rec["delta"] = float("nan")
    m = re.search(r"dense weights\s*:\s*([\d.]+) MiB f32 -> ([\d.]+) MiB", out)
    if m:
        rec["f32_mb"] = float(m.group(1))
        rec["quant_mb"] = float(m.group(2))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/micro")
    ap.add_argument("--corpus", default="data/sample/tinyshakespeare.txt")
    ap.add_argument("--bits", default="8,6,4")
    args = ap.parse_args()

    if not CLI.exists():
        print("build/lumen_cli missing; run `make build`", file=sys.stderr)
        return 1

    rows = []
    for b in [int(x) for x in args.bits.split(",")]:
        rec = run_quantize(args.run, args.corpus, b)
        rows.append(rec)
        print(f"{b:>2} bits | mean rel err {100 * rec.get('mean_rel', 0):.3f}% | "
              f"val loss {rec['val_loss']} (delta {rec['delta']:+.4f})")

    (ROOT / args.run / "quantize.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {args.run}/quantize.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
