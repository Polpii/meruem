"""Figures of the README (docs/figures/*.png), from the run logs.
Usage: python scripts/make_figures.py METRICS_JSONL [OUT_DIR]
METRICS_JSONL is the metrics.jsonl of the Meruem-220M run (written by rllm.train). The repair numbers are the means
over three seeds reported in docs/RESULTS.md (copied here so the figure is rebuilt without the run directories)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
TOKENS_PER_STEP = 32 * 1024 * 16  # micro_batch * seq_len * grad_accum of configs/m3/train_m3_220m.json

plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def training_curve(metrics, out):
    rows = [json.loads(l) for l in open(metrics) if '"val_bpb/fineweb"' in l]
    x = [r["step"] * TOKENS_PER_STEP / 1e9 for r in rows]
    y = [r["val_bpb/fineweb"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160)
    ax.plot(x, y, color=BLUE, lw=2)
    ax.scatter([x[-1]], [y[-1]], color=BLUE, s=36, zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"{y[-1]:.3f} bits per byte", (x[-1], y[-1]), xytext=(-8, 14), textcoords="offset points",
                ha="right", color=TEXT)
    ax.set_xlabel("training tokens (billions)")
    ax.set_ylabel("validation bits per byte\n(FineWeb-Edu, lower is better)")
    ax.set_ylim(0.9, 1.6)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("Meruem-220M pretraining, one GPU, 8.5 hours", loc="left", color=TEXT, fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "training_curve.png")


def repair(out):
    # means over 3 seeds; "before" = the pretrained model, "after" = after the label-free repair loop
    groups = ["7 x 8 problems\n(planted error)", "other multiplications", "shortest paths\n(planted error)",
              "other shortest paths"]
    before = [0.000, 0.996, 0.308, 1.000]
    after = [0.995, 0.996, 0.898, 0.984]  # after the third round of the loop
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=160)
    w = 0.36
    xs = range(len(groups))
    b1 = ax.bar([i - w / 2 - 0.01 for i in xs], before, w, color=BLUE, label="pretrained (error planted)")
    b2 = ax.bar([i + w / 2 + 0.01 for i in xs], after, w, color=ORANGE, label="after self-repair, no labels")
    for bars in (b1, b2):
        for r in bars:
            v = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=9,
                    color=TEXT)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("accuracy (greedy)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / "repair.png")


if __name__ == "__main__":
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    training_curve(sys.argv[1], out)
    repair(out)
    print("written to", out)
