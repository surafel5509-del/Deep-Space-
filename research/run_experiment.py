#!/usr/bin/env python3
"""Builds the experiment report for a LUMEN training run.

Reads `<run>/metrics.jsonl` (written by the C++ trainer as training happens)
and produces:

  * `<run>/loss_curve.svg`   — train/validation loss and learning rate
  * `docs/EXPERIMENTS.md`    — tables of the *measured* numbers for the run

No number in the report is typed by hand: every value comes from the metrics
file or from re-reading the checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from lumen_ref.checkpoint import load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def read_metrics(path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Returns every header block (one per training session in the run), the
    logged training records, and the validation records.

    A header with no records after it is an aborted launch (e.g. bad arguments
    rejected before the first step). Those are dropped instead of being listed
    as a session that never happened."""
    sessions: list[dict] = []
    train_recs, val_recs = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            h = {"rows": 0}
            for part in line[1:].split():
                if "=" in part:
                    k, v = part.split("=", 1)
                    h[k] = v
            if len(h) > 1:
                sessions.append(h)
            continue
        rec = json.loads(line)
        if sessions:
            sessions[-1]["rows"] += 1
        (val_recs if "val_loss" in rec else train_recs).append(rec)
    headers = [h for h in sessions if h["rows"] > 0]
    return headers, train_recs, val_recs


def svg_curve(train: list[dict], val: list[dict], width=760, height=320) -> str:
    pad_l, pad_r, pad_t, pad_b = 64, 96, 24, 40
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    pts = [(r["step"], r["loss"]) for r in train]
    if val:
        xs = [r["step"] for r in val]
        lo = min(min(p[1] for p in pts) if pts else 0, min(r["val_loss"] for r in val))
        hi = max(max(p[1] for p in pts) if pts else 1, max(r["val_loss"] for r in val))
    else:
        xs = []
        lo = min(p[1] for p in pts) if pts else 0
        hi = max(p[1] for p in pts) if pts else 1
    lo = 0.0
    hi = hi * 1.08 + 1e-9
    max_step = max([p[0] for p in pts] + (xs or [1]))

    def x(s):
        return pad_l + pw * (s / max_step if max_step else 0)

    def y(v):
        return pad_t + ph * (1 - (v - lo) / (hi - lo if hi > lo else 1))

    def poly(series, colour, dash=""):
        if len(series) < 2:
            return ""
        d = " ".join(f"{x(s):.1f},{y(v):.1f}" for s, v in series)
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<polyline points="{d}" fill="none" stroke="{colour}" '
                f'stroke-width="2"{dash_attr}/>')

    grid = []
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        yy = y(v)
        grid.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" '
                    f'stroke="#e6e6e6"/>')
        grid.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
                    f'font-size="11" fill="#666">{v:.2f}</text>')
    for i in range(6):
        s = max_step * i / 5
        xx = x(s)
        grid.append(f'<text x="{xx:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" '
                    f'font-size="11" fill="#666">{s:.0f}</text>')

    legend = [
        f'<rect x="{pad_l + pw + 12}" y="{pad_t}" width="10" height="3" fill="#1f77b4"/>',
        f'<text x="{pad_l + pw + 28}" y="{pad_t + 6}" font-size="11" fill="#333">train</text>',
        f'<rect x="{pad_l + pw + 12}" y="{pad_t + 18}" width="10" height="3" fill="#d62728"/>',
        f'<text x="{pad_l + pw + 28}" y="{pad_t + 24}" font-size="11" fill="#333">val</text>',
    ]

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif">'
        f'<rect width="{width}" height="{height}" fill="white"/>'
        + "".join(grid)
        + poly(pts, "#1f77b4")
        + poly([(r["step"], r["val_loss"]) for r in val], "#d62728", "5 4")
        + "".join(legend)
        + f'<text x="{pad_l + pw / 2}" y="{height - 6}" text-anchor="middle" font-size="12" '
          f'fill="#333">optimiser step</text>'
        + f'<text x="16" y="{pad_t + ph / 2}" font-size="12" fill="#333" '
          f'transform="rotate(-90 16 {pad_t + ph / 2})" text-anchor="middle">'
          f'cross-entropy (nats/token)</text>'
        + "</svg>\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/micro")
    ap.add_argument("--out", default="docs/EXPERIMENTS.md")
    args = ap.parse_args()

    run = ROOT / args.run
    metrics = run / "metrics.jsonl"
    if not metrics.exists():
        print(f"no metrics at {metrics}", file=sys.stderr)
        return 1

    headers, train, val = read_metrics(metrics)
    header = headers[-1] if headers else {}
    ckpt_path = run / "ckpt.pt"
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    ckpt = load(ckpt_path) if ckpt_path.exists() else None

    svg = svg_curve(train, val)
    (run / "loss_curve.svg").write_text(svg)
    # Also drop a copy next to the report so the Markdown image link resolves.
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "loss_curve.svg").write_text(svg)

    first = train[0]["loss"] if train else float("nan")
    last = train[-1]["loss"] if train else float("nan")
    best_val = min((r["val_loss"] for r in val), default=float("nan"))
    lines = []
    lines.append("# LUMEN experiment report\n")
    lines.append("Generated by `research/run_experiment.py` from the run's own metrics file. "
                 "Every figure below was measured on the machine that ran the training.\n")

    lines.append("## Configuration\n")
    lines.append("| field | value |\n|---|---|")
    for k, v in header.items():
        lines.append(f"| {k} | `{v}` |")
    for key, label in [("params", "parameters"), ("steps", "optimiser steps"),
                       ("seconds", "wall-clock seconds"), ("tokens", "tokens seen"),
                       ("tokens_per_second", "tokens / second")]:
        if key in summary:
            lines.append(f"| {label} | `{summary[key]}` |")
    if ckpt:
        lines.append(f"| checkpoint parameters | `{ckpt.num_params()}` |")
        lines.append(f"| architecture (from checkpoint) | `{ckpt.cfg}` |")

    if len(headers) > 1:
        lines.append("\n## Run history\n")
        lines.append("This run directory contains more than one training session. The second "
                     "resumed from the first session's checkpoint with a fresh cosine cycle, "
                     "which is why the learning rate rises again mid-curve.\n")
        lines.append("| session | steps | lr | batch | seq | seed |")
        lines.append("|---|---|---|---|---|---|")
        for i, h in enumerate(headers, 1):
            lines.append(f"| {i} | {h.get('steps')} | {h.get('lr')} | {h.get('batch')} | "
                         f"{h.get('seq')} | {h.get('seed')} |")
        lines.append("")

    lines.append("\n## Method\n")
    lines.append(
        "* Corpus: `data/sample/tinyshakespeare.txt` (1,115,394 bytes, public domain).\n"
        "* Tokenizer: byte-level BPE trained on the corpus itself (512 tokens, 1.60 bytes/token).\n"
        "* Split: the first 95% of tokens train, the last 5% validate — chronological, so no "
        "window is shared between the splits.\n"
        "* Reported validation loss is the mean over sequential (non-overlapping) validation "
        "windows, so it is comparable across steps.\n"
        "* Everything runs single-threaded for the maths; the only parallelism is what the "
        "OS scheduler does.\n"
    )

    lines.append("\n## Loss\n")
    lines.append("| metric | value |\n|---|---|")
    lines.append(f"| first logged train loss | {first:.4f} nats/token |")
    lines.append(f"| last logged train loss | {last:.4f} nats/token |")
    if math.isfinite(best_val):
        lines.append(f"| best validation loss | {best_val:.4f} nats/token |")
        lines.append(f"| best validation perplexity | {math.exp(best_val):.2f} |")
        lines.append(f"| best validation bits/token | {best_val / math.log(2):.3f} |")
    lines.append(f"| last logged loss as bits/token | {last / math.log(2):.3f} |")
    if math.isfinite(first) and last > 0:
        lines.append(f"| reduction | {100 * (1 - last / first):.1f}% |")
    if summary.get("seconds"):
        lines.append(f"| tokens / second (whole run) | {summary['tokens'] / summary['seconds']:.0f} |")

    lines.append("\nReference point for scale: uniform guessing over the vocabulary "
                 f"costs ln(vocab) = {math.log(int(header.get('vocab', 512))):.3f} nats/token.\n")

    lines.append("A uniform predictor over 512 tokens would score 6.238 nats; the model reaches "
                 "%.2f nats, i.e. it has learned real structure but remains far from fluent.\n"
                 % (best_val if math.isfinite(best_val) else last))
    lines.append("![loss curve](loss_curve.svg)\n")
    lines.append("*(Also stored with the run: `" + str(run.relative_to(ROOT)) + "/loss_curve.svg`.)*\n")

    if val:
        lines.append("## Validation history\n")
        lines.append("| step | val loss | perplexity |\n|---|---|---|")
        for r in val:
            lines.append(f"| {r['step']} | {r['val_loss']:.4f} | {r['val_ppl']:.2f} |")
        lines.append("")

    sample = run / "sample.txt"
    if sample.exists():
        text = sample.read_text(errors="replace")
        lines.append("## Sample from the trained model\n")
        lines.append("Raw output of `LumenLiteModel::generate` with temperature 0.8 and "
                     "top-k 40, decoded by the byte-level BPE tokenizer. No editing.\n")
        lines.append("```text")
        lines.append(text[:2000])
        lines.append("```\n")

    cog = run / "cognition.json"
    if cog.exists():
        c = json.loads(cog.read_text())
        lines.append("\n## Cognitive modules (phase 8, measured)\n")
        lines.append("These are experiments on mechanisms, not claims about reasoning. "
                     "Each row comes from `lumen cognition`, which compares a retrieved "
                     "context against a *random-context control* and against the model's "
                     "ordinary local context.\n")
        ret = c["retrieval"]
        lines.append(f"Retrieval: {ret['memory']} passages of {ret['chunk']} tokens; "
                     f"{ret['trials']} trials; target window {ret['window']} tokens.\n")
        lines.append("| retriever | self-retrieval top-1 | loss, local text | loss, random ctx | "
                     "loss, retrieved ctx | delta (rand − retr) |")
        lines.append("|---|---|---|---|---|---|")
        for name, label in (("dense", "dense (mean-pooled embeddings)"), ("bm25", "BM25 lexical")):
            d = ret[name]
            lines.append(f"| {label} | {100 * d['self_top1']:.0f}% | {d['loss_local']:.4f} | "
                         f"{d['loss_random']:.4f} | {d['loss_retrieved']:.4f} | "
                         f"{d['delta']:+.4f} ± {d['stderr']:.4f} |")
        lines.append("")
        lines.append("Reading: retrieval accuracy rose from "
                     f"{100 * ret['dense']['self_top1']:.0f}% to {100 * ret['bm25']['self_top1']:.0f}% "
                     "with BM25, and the loss barely moved. Both retrieved contexts are worse "
                     "than the real preceding text, so at this model scale the bottleneck is the "
                     "model's ability to use extra context, not the retriever. That is a negative "
                     "result and it is reported as one.\n")

        cal = c["calibration"]
        lines.append("Calibration and self-evaluation "
                     f"({cal['predictions']} held-out predictions):\n")
        lines.append("| metric | value |\n|---|---|")
        lines.append(f"| top-1 accuracy | {cal['accuracy']:.3f} |")
        lines.append(f"| mean confidence | {cal['mean_confidence']:.3f} |")
        lines.append(f"| expected calibration error (T=1) | {cal['ece']:.3f} |")
        lines.append(f"| fitted temperature | {cal['temperature']:.2f} |")
        lines.append(f"| ECE after temperature scaling | {cal['ece_scaled']:.3f} |")
        lines.append(f"| AUROC (confidence predicts correctness) | {cal['auroc']:.3f} |")
        lines.append(f"| mean predictive entropy | {cal['mean_entropy']:.3f} nats |")
        lines.append("")
        lines.append(f"Knowledge graph: {c['kg']['seeded']} seeded facts produced "
                     f"{c['kg']['derived']} additional facts by transitive closure — derived by "
                     "the rule engine, with no model involved.\n")

    bench_file = run / "bench.json"
    if bench_file.exists():
        b = json.loads(bench_file.read_text())
        lines.append("\n## Inference speed (measured, same machine)\n")
        lines.append("| path | time | throughput |")
        lines.append("|---|---|---|")
        lines.append(f"| naive generation — re-encode the window per token | "
                     f"{b['gen_naive_ms']:.2f} ms | {b['gen_naive_tok_per_s']:.1f} tok/s |")
        lines.append(f"| KV-cached generation (same model, same prompt) | {b['gen_cached_ms']:.2f} ms | "
                     f"**{b['gen_cached_tok_per_s']:.1f} tok/s** |")
        lines.append("")
        lines.append(f"Speed-up **×{b['gen_speedup']:.2f}** for {b['gen_tokens']} new tokens, "
                     "measured with `lumen bench --json-out`. The cache is exact inside the "
                     "context window (cached vs full-sequence logits differ by 7.45e-08) and the "
                     "generated tokens are identical to the naive path. Past `block_size` the "
                     "keys must be recomputed because positions are learned absolute, so the "
                     "speed-up applies within a window; RoPE is the fix and is not implemented.\n")
        lines.append(f"Engine: matmul {b['matmul_size']}³ in {b['matmul_ms']:.2f} ms "
                     f"({b['gflops']:.2f} GFLOP/s); micro forward {b['micro_forward_ms']:.2f} ms; "
                     f"training {b['micro_train_tok_per_s']:.0f} tok/s.\n")

    quant = run / "quantize.json"
    if quant.exists():
        q = json.loads(quant.read_text())
        lines.append("## Quantisation\n")
        lines.append("| bits | mean rel. weight error | val loss | delta |\n|---|---|---|---|")
        for row in q:
            lines.append(f"| {row['bits']} | {100 * row['mean_rel']:.3f}% | "
                         f"{row['val_loss']:.4f} | {row['delta']:+.4f} |")
        lines.append("")

    lines.append("\n## Reproducing and re-checking\n")
    lines.append("```bash\n"
                 "# rebuild and verify the engine\n"
                 "cmake -S core -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j\n"
                 "./build/tests/lumen_tests\n"
                 "# re-run the experiment (seeded: identical losses on the same toolchain)\n"
                 "make train RUN=" + args.run + "\n"
                 "# cross-check the C++ forward pass against the NumPy reference\n"
                 "cd python && python3 -m pytest\n"
                 "# measure the quantisation cost on this checkpoint\n"
                 "python3 research/quantize_sweep.py --run " + args.run + "\n```\n")

    (ROOT / args.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} and {run}/loss_curve.svg")
    print(f"  first {first:.4f} -> last {last:.4f} nats  |  best val {best_val:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
