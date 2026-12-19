# Research tooling

`run_experiment.py` turns a run directory into a report: it reads the metrics the trainer
wrote while training, reads the checkpoint with the independent NumPy parser, renders an
SVG loss curve (no matplotlib dependency), and writes `docs/EXPERIMENTS.md`.

```bash
python3 research/run_experiment.py --run runs/micro
```

Design rules:

* **Read-only.** The script never retrains or fabricates a data point; if `metrics.jsonl`
  is missing it exits non-zero.
* **Self-describing runs.** The trainer writes a `#` header with every hyper-parameter,
  and the script echoes it verbatim, so a report cannot drift from the run it describes.
* **Plain output.** SVG and Markdown are text, diffable, and render on GitHub without a
  toolchain.

`python/lumen_ref/` holds the reference implementation used for cross-checking the C++
engine — see `python/tests/test_parity_cpp.py`. That parity test is the strongest evidence
in the repository that the maths is right: two implementations written from the same
equations, agreeing to 1.2e-6 on logits.
