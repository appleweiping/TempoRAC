"""Generate Figure 1: Introduction Motivation & Non-Stationary Tempo-Drift Teaser.
Designed for 1-column top-right placement in CVPR/ICCV/ACM MM:
  (a) RepCount-A empirical tempo spread: median cycle length (0.73–4.87s, 6.63x span)
      with clip receptive fields for s=2 (1.07s), s=4 (2.13s), s=8 (4.27s), plus CV>25% callout.
  (b) Clean vs. Non-Stationary Tempo-Warp (0.5x–2.0x) Test MAE (4-decimal precision).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO = Path(__file__).resolve().parents[2]
STATS_PATH = REPO / "tmp/qual_pack/qual_export/rc_tempo_stats.json"
EXT_PATH = REPO / "docs/evidence/resume_20261113/external-comparison-transrac/COMPARISON_SAFE.json"
FN_PATH = REPO / "docs/evidence/resume_20261127/final_numbers_2027.json"
OUT_DIR = REPO / "paper/shared_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Verified integer histogram bin counts on np.linspace(0.2, 6.2, 34) and annotation statistics
# from docs/evidence/resume_20261117/results/analysis/tempo_stats.txt
VERIFIED_HIST_COUNTS = np.array([
    5, 18, 27, 89, 151, 44, 58, 54, 52, 52, 51, 53, 47, 44, 32, 33, 35,
    24, 17, 20, 21, 10, 12, 13, 13, 10, 8, 2, 4, 0, 5, 4, 25
], dtype=float)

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
    bins = np.linspace(0.2, 6.2, 34)
    if STATS_PATH.exists():
        rows = json.loads(STATS_PATH.read_text(encoding="utf-8"))
        meds = np.array([r["median_cycle_s"] for r in rows if r.get("median_cycle_s") and r["median_cycle_s"] > 0])
        cvs = np.array([r["cv"] for r in rows if r.get("count", 0) >= 2 and r.get("cv") is not None])
        frac_cv25 = 100.0 * float((cvs > 0.25).mean())
        p5, p95 = [float(x) for x in np.percentile(meds, [5, 95])]
        hist_counts, _ = np.histogram(np.clip(meds, 0, 6.2), bins=bins)
    else:
        hist_counts = VERIFIED_HIST_COUNTS
        p5, p95 = 0.734, 4.867
        frac_cv25 = 100.0 * (206.0 / 1010.0)  # 20.40% on clean RepCount-A multi-cycle set

    span_ratio = p95 / p5

    if warp_numbers is None and FN_PATH.exists() and EXT_PATH.exists():
        fn = json.loads(FN_PATH.read_text(encoding="utf-8"))
        ext = json.loads(EXT_PATH.read_text(encoding="utf-8"))["common_metrics"]
        ext_rc = {r["method"]: float(r["metrics"]["mae_p"]) for r in ext if r["dataset"] == "RepCount-A"}
        w_b = fn["warp"]["base"]
        w_rb = fn["warp"]["route_b"]
        nopyr_clean = float(fn["base"]["rc"]["mae_p"][0] + fn["bootstrap_rc_95ci"]["base__wo_pyramid_metrics_tta"]["delta_mae"])
        wn = {
            "RepNet\n(scan)":      (ext_rc["RepNet released updated2025 ckpt70"], float(fn["warp"]["repnet"]["mae_p"])),
            "ESCounts\n(s=4)":     (ext_rc["ESCounts released RC weights"], float(fn["warp"]["escounts"]["mae_p"])),
            "Single-rate\n(s=4)":  (nopyr_clean, float(w_b["wo_pyramid"]["mae_p_mean"])),
            "TempoRAC-\nBase":     (float(fn["base"]["rc"]["mae_p"][0]), float(w_b["full"]["mae_p_mean"])),
            "TempoRAC\n(Ours)":    (float(fn["champ"]["rc"]["mae_p"][0]), float(w_rb[fn["champion"]]["mae_p_mean"])),
        }
    else:
        wn = warp_numbers or {}

    fig = plt.figure(figsize=(4.25, 4.15), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.08],
                           hspace=0.44, left=0.135, right=0.975, top=0.935, bottom=0.115)

    # ---------- (a) RepCount-A Cycle Tempo Distribution ----------
    ax0 = fig.add_subplot(gs[0])
    ax0.set_facecolor("#FAFBFC")
    bw = bins[1] - bins[0]
    ax0.bar(bins[:-1], hist_counts, width=bw, align="edge",
            color="#3B82F6", alpha=0.72, edgecolor="white", lw=0.45, zorder=3)

    for x, col, lab, dx, ha in [
        (1.07, "#DC2626", "$s{=}2$\n(1.07s)",  0.08, "left"),
        (2.13, "#D97706", "$s{=}4$\n(2.13s)",  0.08, "left"),
        (4.27, "#0D9488", "$s{=}8$\n(4.27s)", -0.09, "right"),
    ]:
        ax0.axvline(x, color=col, ls="--", lw=1.15, zorder=4)
        ax0.text(x + dx, 138, lab, color=col, fontsize=6.7, fontweight="bold", va="top", ha=ha, zorder=5)

    ax0.text(
        0.985, 0.94,
        f"5–95%: {p5:.2f}–{p95:.2f} s\n({span_ratio:.2f}× span)\nCV > 25%: {frac_cv25:.2f}%",
        transform=ax0.transAxes, ha="right", va="top", fontsize=6.6, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#CBD5E1", alpha=0.98, lw=0.65),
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
    w = 0.35

    b1 = ax1.bar(x - w / 2, clean, w, label="Clean test", color="#64748B", edgecolor="white", lw=0.5, zorder=3)
    b2 = ax1.bar(x + w / 2, warped, w, label="Tempo-Warp (0.5×–2.0×)", color="#2563EB", edgecolor="white", lw=0.5, zorder=3)
    b1[-1].set_facecolor("#DC2626")
    b1[-1].set_alpha(0.65)
    b2[-1].set_facecolor("#CC0000")

    for i, (c_val, w_val) in enumerate(zip(clean, warped)):
        ax1.text(x[i] - w / 2, c_val + 0.007, f"{c_val:.4f}", ha="center", va="bottom",
                 fontsize=5.3, color="#334155", fontweight="bold" if i == len(labels) - 1 else "normal")
        ax1.text(x[i] + w / 2, w_val + 0.007, f"{w_val:.4f}", ha="center", va="bottom",
                 fontsize=5.3, color="#CC0000" if i == len(labels) - 1 else "#1E3A8A",
                 fontweight="bold" if i == len(labels) - 1 else "normal")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.5)
    ax1.set_ylim(0, max(warped) * 1.25)
    ax1.set_ylabel("RepCount-A MAE $\\downarrow$")
    ax1.set_title("(b) Robustness Under Non-Stationary Tempo Drift", fontweight="bold", loc="left", pad=5)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", ls="--", lw=0.45, color="#CBD5E1", alpha=0.65)

    fig.savefig(OUT_DIR / "fig_intro.pdf", dpi=300, facecolor="white",
                metadata={"Creator": "", "Producer": "", "Author": "", "Title": ""})
    fig.savefig(OUT_DIR / "fig_intro.png", dpi=300, facecolor="white", metadata={})
    print("Saved:", OUT_DIR / "fig_intro.pdf", OUT_DIR / "fig_intro.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig()
