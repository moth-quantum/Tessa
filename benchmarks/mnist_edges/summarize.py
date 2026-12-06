"""Tables (markdown) and a figure from benchmarks/mnist_edges/results.json."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
data = json.loads((here / "results.json").read_text())
rows = data["rows"]

acc = defaultdict(list)
par = {}
for r in rows:
    k = (r["task"], r["d"], r["features"], r["model"])
    acc[k].append(r["test_acc"])
    par[k] = r["params"]


def cell(k):
    a = np.array(acc[k])
    return f"{a.mean():.3f} ± {a.std(ddof=1) if len(a) > 1 else 0:.3f}"


FEATS = ["q_edges", "c_sobel", "pixels", "pca"]
MODELS = ["pqc", "mlp", "logreg"]
lines = []
for task in ["3v5", "0v1", "10class"]:
    ref = (task, 256, "all_pixels", "logreg")
    if ref not in acc:
        continue
    n = len(acc[ref])
    lines.append(f"### {task} (test accuracy, mean ± sd over {n} seeds)\n")
    lines.append(
        f"Reference: logistic regression on all 256 pixels ({par[ref]} params): "
        f"{cell(ref)}\n"
    )
    for d in sorted({k[1] for k in acc if k[0] == task and k[1] != 256}):
        hdr = " | ".join(f"{m} ({par[(task, d, 'pixels', m)]} p)" for m in MODELS)
        lines.append(f"d = {d}\n\n| features | {hdr} |\n|---|---|---|---|")
        for f in FEATS:
            lines.append(
                f"| {f} | " + " | ".join(cell((task, d, f, m)) for m in MODELS) + " |"
            )
        lines.append("")
    sweep = sorted(
        {k[2] for k in acc if k[0] == task and "@" in k[2]},
        key=lambda s: 1e9 if s.endswith("exact") else int(s.split("@")[1]),
    )
    if sweep:
        lines.append("Shot sweep, q_edges (shots per cell and setting):\n")
        for d in sorted({k[1] for k in acc if k[0] == task and "@" in k[2]}):
            lines.append(
                f"d = {d}\n\n| shots | " + " | ".join(MODELS) + " |\n|---|---|---|---|"
            )
            for s in sweep[:-1] + ["q_edges"] + sweep[-1:]:
                lab = "1024" if s == "q_edges" else s.split("@")[1]
                lines.append(
                    f"| {lab} | "
                    + " | ".join(cell((task, d, s, m)) for m in MODELS)
                    + " |"
                )
            lines.append("")
lines.append("### Measurement cost of q_edges\n")
lines.append(
    "| image | cells | settings | shots/cell/setting | cell-shots/image | "
    "circuits/image (120-q lattice) | device shots/image |\n|---|---|---|---|---|---|---|"
)
for c in data["shot_cost"]:
    lines.append(
        f"| {c['image']} | {c['cells_per_image']} | {c['settings']} | "
        f"{c['shots_per_cell_setting']} | {c['cell_shots_per_image']:,} | "
        f"{c['circuits_per_image']} | {c['device_shots_per_image']:,} |"
    )
(here / "results.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# figure: test accuracy by feature set, per task and d, PQC vs MLP
tasks = [t for t in ["3v5", "0v1", "10class"] if (t, 4, "pixels", "pqc") in acc]
fig, axes = plt.subplots(
    1, len(tasks), figsize=(4.2 * len(tasks), 3.2), layout="constrained"
)
for ax, task in zip(np.atleast_1d(axes), tasks, strict=True):
    x = np.arange(len(FEATS))
    for j, (d, m, col) in enumerate(
        [
            (4, "pqc", "#7b5ea7"),
            (4, "mlp", "#c9b8e3"),
            (8, "pqc", "#2a7f62"),
            (8, "mlp", "#9fd3bf"),
        ]
    ):
        means = [np.mean(acc[(task, d, f, m)]) for f in FEATS]
        sds = [np.std(acc[(task, d, f, m)], ddof=1) for f in FEATS]
        ax.bar(x + (j - 1.5) * 0.2, means, 0.2, yerr=sds, color=col, label=f"{m}, d={d}")
    ref = np.mean(acc[(task, 256, "all_pixels", "logreg")])
    ax.axhline(ref, color="k", ls="--", lw=0.8, label="logreg, 256 px")
    ax.set_xticks(x, FEATS)
    ax.set_title(task)
    ax.set_ylim(0.0 if task == "10class" else 0.5, 1.0)
    ax.set_ylabel("test accuracy")
np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower right")
fig.savefig(here / "mnist_edges.png", dpi=150)
