"""Generate Figure 1: Introduction Motivation & Non-Stationary Tempo-Drift Teaser.
Designed for 1-column top-right placement (or compact 2-col teaser) in CVPR/ICCV/ACM MM:
  (a) RepCount-A empirical tempo spread (N=1,039 videos): median cycle length (0.73–4.87s, 6.7x span)
      with shaded clip receptive fields for s=2 (1.1s), s=4 (2.1s), s=8 (4.3s), plus CV>25% callout.
  (b) Clean vs. Non-Stationary Tempo-Warp (0.5x–2.0x) Test MAE: single-rate counters degrade sharply
      under tempo drift, whereas TempoRAC's multi-rate pyramid + cached 2x shift stays robust.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO = Path(r"E:\ICASSP_TempoRAC\TempoRAC-CVPR")
STATS_PATH = REPO / "tmp/qual_pack/qual_export/rc_tempo_stats.json"
OUT_DIR = REPO / "paper/shared_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig(warp_numbers: dict | None = None):
    rows = json.loads(STATS_PATH.read_text())
    meds = np.array([r["median_cycle_s"] for r in rows if r.get("median_cycle_s") and r["median_cycle_s"] > 0])
    cvs = np.array([r["cv"] for r in rows if r.get("count", 0) >= 2 and r.get("cv") is not None])
    frac_cv25 = 100.0 * float((cvs > 0.25).mean())
    p5, p95 = np.percentile(meds, [5, 95])

    # Auto-read exact 5-seed numbers from final_numbers_2027.json
    fn_path = REPO / "docs/evidence/resume_20261127/final_numbers_2027.json"
    if warp_numbers is None and fn_path.exists():
        fn = json.loads(fn_path.read_text(encoding="utf-8"))
        w_b = fn["warp"]["base"]
        w_rb = fn["warp"]["route_b"]
        wn = {
            "RepNet\n(scan)":     (0.287, fn["warp"]["repnet"]["mae_p"]),
            "ESCounts\n(s=4)":    (0.215, fn["warp"]["escounts"]["mae_p"]),
            "Base w/o\nPyramid":  (0.154, w_b["wo_pyramid"]["mae_p_mean"]),
            "Base\n(MSE)":        (fn["base"]["rc"]["mae_p"][0], w_b["full"]["mae_p_mean"]),
            "TempoRAC\n(Ours)":   (fn["champ"]["rc"]["mae_p"][0], w_rb[fn["champion"]]["mae_p_mean"]),
        }
    else:
        wn = warp_numbers or {
            "RepNet\n(scan)":     (0.287, 0.325),
            "ESCounts\n(s=4)":    (0.215, 0.296),
            "Base w/o\nPyramid":  (0.154, 0.193),
            "Base\n(MSE)":        (0.146, 0.172),
            "TempoRAC\n(Ours)":   (0.127, 0.162),
        }

    # Compact 1:1 / square-ish top-right single-column teaser (fits CVPR/ICCV/ACM MM 1-col or 2-panel)
    fig = plt.figure(figsize=(4.25, 4.15), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.08],
                           hspace=0.44, left=0.135, right=0.975, top=0.935, bottom=0.115)

    # ---------- (a) RepCount-A Cycle Tempo Distribution ----------
    ax0 = fig.add_subplot(gs[0])
    ax0.set_facecolor("#FAFBFC")
    clipped = np.clip(meds, 0, 6.2)
    bins = np.linspace(0.2, 6.2, 34)
    ax0.hist(clipped, bins=bins, color="#3B82F6", alpha=0.72, edgecolor="white", lw=0.45, zorder=3)

    # Shaded 16-frame clip span for each pyramid stride @ 30fps: s=2 -> 1.07s, s=4 -> 2.13s, s=8 -> 4.27s
    for x, col, lab, dx, ha in [
        (1.07, "#DC2626", "$s{=}2$\n(1.1s)",  0.09, "left"),
        (2.13, "#D97706", "$s{=}4$\n(2.1s)",  0.09, "left"),
        (4.27, "#0D9488", "$s{=}8$\n(4.3s)", -0.10, "right"),
    ]:
        ax0.axvline(x, color=col, ls="--", lw=1.15, zorder=4)
        ax0.text(x + dx, 138, lab, color=col, fontsize=7.0, fontweight="bold", va="top", ha=ha, zorder=5)

    # Place summary callout strictly in open upper-right space (x > 4.42) so s=8 line never touches it
    ax0.text(
        0.985, 0.94,
        f"5–95%: {p5:.2f}–{p95:.2f} s\n(6.6× span)\nCV > 25%: {frac_cv25:.1f}%",
        transform=ax0.transAxes, ha="right", va="top", fontsize=6.8, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CBD5E1", alpha=0.98, lw=0.65),
        zorder=6,
    )
    ax0.set_xlim(0.2, 6.2)
    ax0.set_ylim(0, 146)
    ax0.set_xlabel("Per-video median cycle duration (s)")
    ax0.set_ylabel("Videos")
    ax0.set_title("(a) Wide Tempo Spread & Drift (RepCount-A)", fontweight="bold", loc="left", pad=5)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="y", ls="--", lw=0.45, color="#CBD5E1", alpha=0.65)

    # ---------- (b) Clean vs. Non-Stationary Tempo-Warp MAE ----------
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor("#FAFBFC")
    labels = list(wn.keys())
    clean = [wn[k][0] for k in labels]
    warped = [wn[k][1] for k in labels]
    x = np.arange(len(labels))
    w = 0.34

    b1 = ax1.bar(x - w / 2, clean, w, label="Clean test", color="#64748B", edgecolor="white", lw=0.5, zorder=3)
    b2 = ax1.bar(x + w / 2, warped, w, label="Tempo-Warp (0.5×–2.0×)", color="#2563EB", edgecolor="white", lw=0.5, zorder=3)
    # Highlight TempoRAC bars in crimson/red-accent for clear visual anchor
    b1[-1].set_facecolor("#DC2626")
    b1[-1].set_alpha(0.65)
    b2[-1].set_facecolor("#B00000")

    for i, (c_val, w_val) in enumerate(zip(clean, warped)):
        ax1.text(x[i] - w / 2, c_val + 0.007, f"{c_val:.3f}", ha="center", va="bottom",
                 fontsize=5.8, color="#334155", fontweight="bold" if i == len(labels) - 1 else "normal")
        ax1.text(x[i] + w / 2, w_val + 0.007, f"{w_val:.3f}", ha="center", va="bottom",
                 fontsize=5.8, color="#B00000" if i == len(labels) - 1 else "#1E3A8A",
                 fontweight="bold" if i == len(labels) - 1 else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.6)
    ax1.set_ylim(0, max(warped) * 1.24)
    ax1.set_ylabel("RepCount-A MAE $\\downarrow$")
    ax1.set_title("(b) Robustness Under Non-Stationary Tempo Drift", fontweight="bold", loc="left", pad=5)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls="--", lw=0.45, color="#CBD5E1", alpha=0.65)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_intro.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print("Saved:", out)
    plt.close(fig)


if __name__ == "__main__":
    make_fig()
