"""Figures 2 and 3 of the final executive summary, built only from committed result files.

Inputs (read-only):
  midway_docs/results/MODAL_EXPERIMENT_RESULTS.md   held-out results + paired comparisons (Modal runs)
  midway_docs/results/e1_windows.csv                 per-window Sync Gain for E1 (ground truth vs controls)
  midway_docs/results/e1_summary.csv                 E1 means (ground-truth reference line)

Outputs:
  final_report/figures/fig_sync.pdf     (a) E1 per-window Sync Gain; (b) mean Sync Gain per system
  final_report/figures/fig_paired.pdf   paired differences with 95% bootstrap intervals, four metrics

Run from the repository root with any Python that has numpy + matplotlib:
  python3 -I final_report/scripts/make_figures.py
Colors: one highlight (blue, D-Temporal / ground truth / intervals that exclude zero) and a neutral gray
for context; every mark is also labeled directly or by marker fill, so nothing depends on color alone.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "midway_docs" / "results"
OUT = ROOT / "final_report" / "figures"

BLUE, GRAY = "#257de0", "#7a7a7a"
INK, MUTED, GRID = "#191919", "#555555", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8,
    "ytick.labelsize": 7.2, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def md_tables(path: Path) -> list[list[dict]]:
    """Every pipe table in a Markdown file, as a list of row dicts keyed by header text."""
    tables, block = [], []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if line.strip().startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif block:
            header, rows = block[0], [r for r in block[2:]]
            tables.append([dict(zip(header, r)) for r in rows])
            block = []
    return tables


def num(text: str) -> float:
    return float(re.sub(r"[^0-9eE.+-]", "", text.replace("−", "-")))


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)


def load():
    tables = md_tables(RES / "MODAL_EXPERIMENT_RESULTS.md")
    held = next(t for t in tables if t and "FAD ↓" in t[0])
    paired = next(t for t in tables if t and "Comparison" in t[0])
    systems = {r["System"]: r for r in held}
    diffs = []
    for r in paired:
        lo, hi = (num(x) for x in r["95% interval"].strip("[]").split(","))
        diffs.append({"cmp": r["Comparison"].replace("−", "-"), "metric": r["Metric"],
                      "d": num(r["Difference"]), "lo": lo, "hi": hi})
    with (RES / "e1_windows.csv").open() as fh:
        windows = list(csv.DictReader(fh))
    with (RES / "e1_summary.csv").open() as fh:
        e1 = {r["condition"]: r for r in csv.DictReader(fh)}
    return systems, diffs, windows, e1


def fig_sync(systems, windows, e1) -> Path:
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.3, 2.35), gridspec_kw={"height_ratios": [1.0, 1.15]})
    # (a) E1: per-window Sync Gain, jittered dots + IQR bar + mean diamond
    conds = [("Ground-truth pairs", "gt_sync_gain", BLUE), ("Cuts shifted once", "shifted_sync_gain", GRAY),
             ("Another video's music", "mismatched_sync_gain", GRAY)]
    rng = np.random.default_rng(0)
    for k, (name, col, color) in enumerate(conds):
        y = len(conds) - 1 - k
        v = np.array([float(r[col]) for r in windows])
        ax.scatter(v, y + rng.uniform(-0.22, 0.22, v.size), s=2.0, color=color, alpha=0.4, linewidths=0, zorder=2)
        q1, q3 = np.percentile(v, [25, 75])
        ax.plot([q1, q3], [y, y], color=INK, lw=1.5, solid_capstyle="round", zorder=3)
        ax.plot([v.mean()], [y], marker="D", ms=3.2, color=INK, zorder=5)
        mean = v.mean() if abs(v.mean()) >= 0.0005 else 0.0  # avoid printing "-0.000"
        ax.text(0.62, y, f"mean {mean:+.3f}" if mean else "mean 0.000", fontsize=6.4, color=INK, va="center",
                ha="right", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([c[0] for c in conds][::-1])
    ax.set_xlim(-0.62, 0.64)
    ax.set_xlabel("Sync Gain per window (E1, %d windows with $\\geq$5 cuts)" % len(windows), labelpad=1)
    style(ax)
    ax.set_title("(a) Metric check on real music (no model)", fontsize=7.2, color=INK, loc="left", pad=3)

    # (b) mean Sync Gain per system on the same 271 qualifying windows
    order = ["VidMuse (pretrained baseline)", "D-Global", "D-Seq", "D-Temporal"]
    labels = ["VidMuse (checkpoint)", "D-Global", "D-Seq", "D-Temporal"]
    vals = [num(systems[s]["Sync Gain ↑"]) for s in order]
    for y, (lab, v) in enumerate(zip(labels, vals)):
        color = BLUE if lab == "D-Temporal" else GRAY
        bx.plot([0, v], [y, y], color=color, lw=1.6, solid_capstyle="butt", zorder=3)
        bx.plot([v], [y], marker="o", ms=4.2, color=color, zorder=4)
        bx.text(v + (0.003 if v >= 0 else -0.003), y + 0.32, f"{v:+.4f}", fontsize=6.4, color=INK,
                ha="left" if v >= 0 else "right", va="center")
    gt = float(e1["ground_truth"]["sync_gain_mean"])
    bx.axvline(gt, color=BLUE, lw=0.8, ls=(0, (3, 2)), zorder=1)
    bx.text(gt - 0.002, -0.62, f"real music (E1) {gt:.3f}", fontsize=6.2, color=INK, ha="right", va="center")
    bx.axvline(0, color=MUTED, lw=0.6, zorder=1)
    bx.set_yticks(range(len(labels)))
    bx.set_yticklabels(labels)
    bx.set_ylim(-0.9, len(labels) - 0.4)
    bx.set_xlim(-0.03, 0.075)
    bx.set_xlabel("mean Sync Gain on V2M-bench (271 windows)", labelpad=1)
    style(bx)
    bx.set_title("(b) Generated music, one checkpoint per system", fontsize=7.2, color=INK, loc="left", pad=3)
    fig.tight_layout(h_pad=0.6, pad=0.25)
    path = OUT / "fig_sync.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_paired(diffs) -> Path:
    metrics = [("Sync Gain", "Sync Gain ($\\uparrow$ better)"), ("ImageBind", "ImageBind ($\\uparrow$ better)"),
               ("FAD", "FAD ($\\downarrow$ better)"), ("Transition–beat IoU", "Transition–beat IoU ($\\uparrow$)")]
    rows = ["D-Temporal - D-Seq", "D-Seq - D-Global", "D-Temporal - VidMuse"]
    names = ["D-Temporal $-$ D-Seq", "D-Seq $-$ D-Global", "D-Temporal $-$ VidMuse"]
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.32), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        for k, cmp in enumerate(rows):
            y = len(rows) - 1 - k
            r = next(d for d in diffs if d["cmp"] == cmp and d["metric"] == key)
            excludes = r["lo"] > 0 or r["hi"] < 0
            color = BLUE if excludes else GRAY
            ax.plot([r["lo"], r["hi"]], [y, y], color=color, lw=1.4, solid_capstyle="round", zorder=3)
            ax.plot([r["d"]], [y], marker="o", ms=4.0, zorder=4, color=color,
                    markerfacecolor=color if excludes else "white", markeredgewidth=1.1)
        ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (2, 2)), zorder=1)
        ax.set_title(title, fontsize=7.2, color=INK, pad=3)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        style(ax)
        ax.locator_params(axis="x", nbins=4)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(names[::-1])
    fig.text(0.995, 0.005, "filled = 95% interval excludes 0; open = includes 0", fontsize=6.2, color=MUTED,
             ha="right", va="bottom")
    fig.tight_layout(w_pad=0.8, pad=0.25, rect=(0, 0.06, 1, 1))
    path = OUT / "fig_paired.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> int:
    systems, diffs, windows, e1 = load()
    assert len(diffs) == 12, f"expected 12 paired comparisons, found {len(diffs)}"
    for path in (fig_sync(systems, windows, e1), fig_paired(diffs)):
        print("wrote", path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
