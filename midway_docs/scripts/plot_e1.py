"""Figure 2 of the midway summary: E1 Sync Gain on V2M-bench ground truth vs. controls.

Reads only the small summary CSVs in midway_docs/results/ (no media). Run with any Python
that has numpy + matplotlib (the project environment has no matplotlib, so the system
interpreter was used):  python3 -I plot_e1.py RESULTS_DIR OUT.pdf
Colors: validated categorical slots 1-3 (dataviz reference palette); every series is also
named directly, so identity never depends on color alone.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def read(path: Path):
    with path.open() as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    res, out = Path(sys.argv[1]), Path(sys.argv[2])
    win = read(res / "e1_windows.csv")
    lag = read(res / "e1_lag_curve.csv")
    conds = [("Ground truth", "gt_sync_gain", BLUE), ("Shifted control", "shifted_sync_gain", ORANGE),
             ("Mismatched control", "mismatched_sync_gain", AQUA)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(3.35, 1.32), gridspec_kw={"width_ratios": [1.35, 1]})

    # (a) per-window Sync Gain: jittered dots + median/IQR bar + mean marker
    rng = np.random.default_rng(0)
    for k, (name, col, color) in enumerate(conds):
        y = len(conds) - 1 - k
        v = np.array([float(r[col]) for r in win])
        ax.scatter(v, y + rng.uniform(-0.2, 0.2, v.size), s=2.2, color=color, alpha=0.45, linewidths=0, zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [y, y], color=INK, lw=1.6, solid_capstyle="round", zorder=3)
        ax.plot([med], [y], marker="|", ms=7, mew=1.4, color="white", zorder=4)
        ax.plot([v.mean()], [y], marker="D", ms=3.2, color=INK, zorder=5)
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels([c[0].replace(" control", "\ncontrol") for c in conds][::-1])
    ax.set_xlabel("Sync Gain per window")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title("(a) n = %d windows (diamond = mean)" % len(win), fontsize=7, color=MUTED, loc="left")

    # (b) mean raw hit rate vs. cut lag (descriptive)
    x = np.array([float(r["lag_s"]) for r in lag])
    g = np.array([float(r["gt_mean_hit"]) for r in lag])
    m = np.array([float(r["mismatched_mean_hit"]) for r in lag])
    bx.plot(x, g, color=BLUE, lw=1.4)
    bx.plot(x, m, color=AQUA, lw=1.4)
    bx.axvline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)))
    bx.text(x[-1], g[-1], " GT", color=INK, va="center", ha="left", fontsize=6.5)
    bx.text(x[-1], m[-1], " mism.", color=INK, va="center", ha="left", fontsize=6.5)
    bx.set_xlabel("cut lag (s)")
    bx.set_ylabel("mean hit rate", labelpad=1)
    bx.grid(color=GRID, lw=0.5)
    bx.set_axisbelow(True)
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    bx.set_xlim(-1, 1.32)
    bx.set_title("(b) hit rate vs. lag", fontsize=7, color=MUTED, loc="left")
    fig.tight_layout(pad=0.25, w_pad=0.6)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
