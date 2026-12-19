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

`quantize_sweep.py` measures the accuracy cost of weight-only quantisation at several bit
widths by re-running validation on the dequantised model, and writes `quantize.json`:

```bash
python3 research/quantize_sweep.py --run runs/micro --bits 8,6,4
```

The cognitive study is measured by the engine itself (`lumen cognition`), which writes
`<run>/cognition.json`; `run_experiment.py` folds it into the report. It is deliberately
*controlled*: retrieved context is compared against random context of the same length and
against the model's real local context, because "retrieval helped" means nothing without a
baseline. The result on this model is null-to-negative, and the report says so.

`python/lumen_ref/` holds the reference implementation used for cross-checking the C++
engine — see `python/tests/test_parity_cpp.py`. That parity test is the strongest evidence
in the repository that the maths is right: two implementations written from the same
equations, agreeing to 1.2e-6 on logits.
