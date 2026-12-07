"""Generate Figure 3: 3-panel Analysis & Efficiency figure.
  (a) Inference-time stream knockout (% MAE change) heatmap across 3 benchmarks x 3 tempo tertiles
  (b) Efficiency-Accuracy Pareto frontier (Trainable Params vs RepCount-A MAE, bubble size ~ Decoder GFLOPs)
  (c) Long-video decoder latency & VRAM scaling (T = 300..3600 frames) vs ESCounts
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
KO_PATH = REPO / "docs/evidence/resume_20261127/knockout_rb_h1b3_b8_5s.json"
if not KO_PATH.exists():
    KO_PATH = REPO / "docs/evidence/resume_20261127/knockout_ks_full5.json"
FN_PATH = REPO / "docs/evidence/resume_20261127/final_numbers_2027.json"
EFF_PATH = REPO / "docs/evidence/resume_20261127/efficiency_bench.json"
if not EFF_PATH.exists():
    EFF_PATH = REPO / "tmp/qual_pack/efficiency_bench.json"
OUT_DIR = REPO / "paper/shared_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def main():
    ko = json.loads(KO_PATH.read_text())
    eff = json.loads(EFF_PATH.read_text())

    fig = plt.figure(figsize=(10.6, 3.20), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.38, 1.05, 1.0],
                           wspace=0.32, left=0.078, right=0.942, top=0.80, bottom=0.18)

    # ---------- (a) Stream Knockout Heatmap ----------
    ax0 = fig.add_subplot(gs[0])
    benches = [("RepCountA", "RepCount-A"), ("Countix", "Countix"), ("UCFRep", "UCFRep")]
    rates = [("-r2", "Drop $s{=}2$\n(fine)"), ("-r4", "Drop $s{=}4$\n(mid)"), ("-r8", "Drop $s{=}8$\n(coarse)")]
    mat = np.zeros((3, 9))
    for i, (rk, _) in enumerate(rates):
        for b_idx, (bk, _) in enumerate(benches):
            base = ko[bk]["mae_p"]["all"]
            drop = ko[bk]["mae_p"][rk]
            for j in range(3):
                mat[i, b_idx * 3 + j] = 100.0 * (drop[j] / base[j] - 1.0)

    im = ax0.imshow(np.clip(mat, -20, 220), cmap="YlOrRd", aspect="auto", vmin=-15, vmax=210)
    for i in range(3):
        for j in range(9):
            val = mat[i, j]
            txt = f"{val:+.0f}%"
            ax0.text(j, i, txt, ha="center", va="center", fontsize=6.4,
                     fontweight="bold" if val >= 80 else "normal",
                     color="white" if val >= 115 else "#0F172A")

    ax0.set_yticks([0, 1, 2])
    ax0.set_yticklabels([r[1] for r in rates])
    ax0.set_xticks(range(9))
    ax0.set_xticklabels(["F", "M", "S"] * 3)
    # Benchmark group dividers & top headers
    for x in (2.5, 5.5):
        ax0.axvline(x, color="white", lw=2.0)
    for b_idx, (_, blab) in enumerate(benches):
        ax0.text(b_idx * 3 + 1, -0.58, blab, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")
    ax0.set_xlabel("Tempo tertile (F: fast, M: med., S: slow)")
    ax0.set_title("(a) Stream Knockout ($\\Delta$MAE %)", fontweight="bold", pad=22, loc="left")
    for sp in ax0.spines.values():
        sp.set_visible(False)

    # ---------- (b) Efficiency-Accuracy Pareto ----------
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor("#FAFBFC")
    champ_mae = 0.127
    if FN_PATH.exists():
        champ_mae = float(json.loads(FN_PATH.read_text(encoding="utf-8"))["champ"]["rc"]["mae_p"][0])
    # (name, trainable_params_M, RepCountA_MAE, color, marker, dx, dy, ha)
    pts = [
        ("TempoRAC (ours)", 3.88, champ_mae, "#B00000", "*", 0.16, 0.010, "left"),
        ("ESCounts",        21.35, 0.215, "#2563EB", "o", 0.14, -0.008, "left"),
        ("DeTRC",           19.70, 0.262, "#0D9488", "s", -0.14, 0.012, "right"),
        ("RepNet",          25.77, 0.287, "#64748B", "^", 0.14, 0.005, "left"),
        ("TransRAC",        44.16, 0.443, "#D97706", "D", -0.14, -0.012, "right"),
        ("CountLLM (7B)", 7000.0, 0.162, "#7C3AED", "P", -0.15, 0.028, "right"),
    ]
    for name, prm, mae, col, mk, dx, dy, ha in pts:
        sz = 145 if mk == "*" else 44
        ax1.scatter(prm, mae, s=sz, c=col, marker=mk, zorder=5,
                    edgecolors="white", linewidths=0.7)
        x_txt = prm * (10 ** dx)
        y_txt = mae + dy
        ax1.text(x_txt, y_txt, name, fontsize=6.8, ha=ha, va="center",
                 fontweight="bold" if mk == "*" else "normal",
                 color=col if mk == "*" else "#1E293B")

    # Pareto reference line
    ax1.axhline(champ_mae, color="#B00000", ls=":", lw=0.8, alpha=0.5)
    ax1.set_xscale("log")
    ax1.set_xlim(2.0, 18000)
    ax1.set_ylim(0.09, 0.50)
    ax1.grid(True, which="major", ls="--", lw=0.45, color="#CBD5E1", alpha=0.7)
    ax1.set_xlabel("Trainable Decoder / Model Params (M, log)")
    ax1.set_ylabel("RepCount-A Test MAE $\\downarrow$")
    ax1.set_title("(b) Accuracy vs. Model Size", fontweight="bold", pad=10, loc="left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---------- (c) Long-Video Runtime & VRAM Scaling ----------
    ax2 = fig.add_subplot(gs[2])
    ax2.set_facecolor("#FAFBFC")
    Ts = [300, 900, 1800, 3600]
    lat = [eff["scaling"][f"T{t}"]["latency_ms"] for t in Ts]
    vram = [eff["scaling"][f"T{t}"]["peak_vram_mb"] for t in Ts]
    es_lat = eff["escounts_decoder"]["latency_ms_2offset"]
    es_vram = eff["escounts_decoder"]["peak_vram_mb"]

    l1, = ax2.plot(Ts, lat, "-o", color="#2563EB", lw=1.6, ms=4.5, label="TempoRAC latency (ms)")
    ax2.scatter([900], [es_lat], marker="X", s=65, color="#1D4ED8", zorder=6)
    ax2.annotate(f"ESCounts\n({es_lat:.1f} ms)", xy=(900, es_lat), xytext=(1350, es_lat - 10),
                 fontsize=6.5, color="#1D4ED8", fontweight="semibold",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.7))
    ax2.set_xlabel("Video Length $T$ (frames @ 30 fps)")
    ax2.set_ylabel("Decoder Latency (ms)", color="#2563EB")
    ax2.tick_params(axis="y", labelcolor="#2563EB")
    ax2.set_ylim(0, 92)
    ax2.set_xticks(Ts)
    ax2.set_xticklabels(["300\n(10s)", "900\n(30s)", "1800\n(60s)", "3600\n(120s)"])
    ax2.grid(True, ls="--", lw=0.45, color="#CBD5E1", alpha=0.7)
    ax2.spines["top"].set_visible(False)

    ax2r = ax2.twinx()
    l2, = ax2r.plot(Ts, vram, "--s", color="#0D9488", lw=1.5, ms=4.0, label="TempoRAC VRAM (MB)")
    ax2r.scatter([900], [es_vram], marker="D", s=45, color="#0F766E", zorder=6)
    ax2r.annotate(f"ESCounts\n({es_vram:.0f} MB)", xy=(900, es_vram), xytext=(1550, es_vram - 110),
                  fontsize=6.5, color="#0F766E", fontweight="semibold",
                  arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.7))
    ax2r.set_ylabel("Peak Decoder VRAM (MB)", color="#0D9488")
    ax2r.tick_params(axis="y", labelcolor="#0D9488")
    ax2r.set_ylim(0, 1550)
    ax2r.spines["top"].set_visible(False)

    ax2.legend([l1, l2], ["Latency (ms)", "Peak VRAM (MB)"], loc="center right",
               bbox_to_anchor=(0.99, 0.48), frameon=True, facecolor="white", framealpha=0.9, edgecolor="#CBD5E1")
    ax2.set_title("(c) 2-View Decoder Scaling", fontweight="bold", pad=10, loc="left")

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_analysis.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print("Saved:", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
