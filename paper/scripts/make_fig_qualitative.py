"""Generate Figure 4: Qualitative density & real RepCount-A frame showcase.
Reads E:/ICASSP_TempoRAC/TempoRAC-CVPR/tmp/qual_pack/qual_export/ and outputs vector PDF + 300-DPI PNG.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO = Path(r"E:\ICASSP_TempoRAC\TempoRAC-CVPR")
QROOT = REPO / "tmp" / "qual_pack" / "qual_export"
OUT_DIR = REPO / "paper" / "shared_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

CASES = [
    ("rc_test__stu13_38", "(a) Fast Tempo — Pommel Horse (0.93 s/cyc)", False),
    ("rc_test__stu10_17", "(b) Slow Tempo & Two-View Synergy — Front Raise (2.50 s/cyc)", False),
    ("rc_test__stu7_35",  "(c) High Intra-Video Drift — Pull-Up (CV = 0.52)", False),
    ("rc_test__stu8_58",  "(d) Failure Mode: Half-Stroke Aliasing — Sit-Up Twist (6.68 s/cyc)", True),
]


def load_frames(vid: str, n: int = 5) -> list[np.ndarray]:
    fdir = QROOT / "frames" / vid
    files = sorted(fdir.glob("*.jpg"))
    # pick evenly spaced n frames from the 6 exported frames
    idx = np.linspace(0, len(files) - 1, n).round().astype(int)
    imgs = []
    for i in idx:
        im = Image.open(files[i]).convert("RGB")
        # uniform 16:9 crop/resize
        w, h = im.size
        target_r = 16.0 / 9.0
        cur_r = w / h
        if cur_r > target_r:
            nw = int(h * target_r)
            x0 = (w - nw) // 2
            im = im.crop((x0, 0, x0 + nw, h))
        else:
            nh = int(w / target_r)
            y0 = (h - nh) // 2
            im = im.crop((0, y0, w, y0 + nh))
        im = im.resize((256, 144), Image.Resampling.LANCZOS)
        imgs.append(np.asarray(im))
    return imgs


def main():
    sc = json.loads((QROOT / "showcase_curves.json").read_text())
    fig = plt.figure(figsize=(10.6, 5.75), dpi=300, facecolor="white")
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.14, hspace=0.35,
                              left=0.048, right=0.985, top=0.900, bottom=0.072)

    for idx, (key, title, is_fail) in enumerate(CASES):
        row, col = divmod(idx, 2)
        item = sc[key]
        m = item["meta"]
        vid = m["video_id"]
        fps = float(m.get("fps", 30.0))
        T = int(m["T"])
        gt_cnt = int(round(float(m["count"])))

        gt_d = np.asarray(item["gt_density"], float)
        d1 = np.asarray(item["full_orig_density"], float)
        d2 = np.asarray(item["full_shift_density"], float)
        ds4 = np.asarray(item["wopy_orig_density"], float)

        c1 = float(d1.sum())
        c2 = float(d2.sum())
        c_avg = 0.5 * (c1 + c2)
        cs4 = 0.5 * (float(ds4.sum()) + float(np.sum(item["wopy_shift_density"])))

        # Time axis in seconds for 2-frame base grid (orig) and 4-frame shifted grid (2x view)
        t_orig = (np.arange(len(d1)) * 2.0 + 1.0) / fps
        t_shift = (np.arange(len(d2)) * 4.0 + 2.0) / fps
        # Scale shifted density by 0.5 for per-2-frame visual comparability (same integral over time)
        d2_vis = d2 * 0.5
        t_max = T / fps

        inner = gridspec.GridSpecFromSubplotSpec(
            2, 1, subplot_spec=outer[row, col], height_ratios=[0.85, 1.35], hspace=0.06
        )

        # Top strip: 5 real frames side-by-side
        ax_img = fig.add_subplot(inner[0])
        frames = load_frames(vid, 5)
        border = 3
        strip_h = frames[0].shape[0]
        strip_w = frames[0].shape[1] * 5 + border * 4
        strip = np.full((strip_h, strip_w, 3), 255, dtype=np.uint8)
        for j, fr in enumerate(frames):
            x0 = j * (frames[0].shape[1] + border)
            strip[:, x0:x0 + frames[0].shape[1]] = fr
        ax_img.imshow(strip, aspect="auto")
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        edge_c = "#B91C1C" if is_fail else "#334155"
        for sp in ax_img.spines.values():
            sp.set_edgecolor(edge_c)
            sp.set_linewidth(0.9)
        ax_img.set_title(title, loc="left", fontweight="bold",
                         color="#991B1B" if is_fail else "#0F172A", pad=4)

        # Bottom curve panel
        ax = fig.add_subplot(inner[1])
        ax.set_facecolor("#FAFBFC")
        # Shade GT cycles lightly
        bounds = m.get("bounds", [])
        for k in range(0, len(bounds) - 1, 2):
            a_s, b_s = bounds[k] / fps, bounds[k + 1] / fps
            ax.axvspan(a_s, b_s, color="#CBD5E1" if (k // 2) % 2 == 0 else "#E2E8F0", alpha=0.45, lw=0)

        ax.fill_between(t_orig, 0, gt_d, color="#94A3B8", alpha=0.35, label="GT cycle density" if idx == 0 else None)
        ax.plot(t_orig, ds4, color="#9CA3AF", lw=1.0, ls=":", label="Single-rate ($s{=}4$)" if idx == 0 else None)
        ax.plot(t_orig, d1, color="#2563EB", lw=1.25, label="TempoRAC $1\\times$ view" if idx == 0 else None)
        ax.plot(t_shift, d2_vis, color="#D97706", lw=1.15, ls="--", label="TempoRAC $2\\times$ shifted view" if idx == 0 else None)

        ax.set_xlim(0, t_max)
        ymax = max(float(gt_d.max()), float(d1.max()), float(d2_vis.max()), float(ds4.max())) * 1.28
        ax.set_ylim(0, ymax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#64748B")
        ax.spines["bottom"].set_color("#64748B")
        if col == 0:
            ax.set_ylabel("Event density")
        if row == 1:
            ax.set_xlabel("Time (s)")

        # Compact quantitative badge inside plot
        badge = (
            f"GT={gt_cnt} | Ours={c_avg:.1f} (1x:{c1:.1f}, 2x:{c2:.1f}) | s=4:{cs4:.1f}"
        )
        ax.text(
            0.985, 0.92, badge, transform=ax.transAxes, ha="right", va="top",
            fontsize=6.7, fontweight="semibold",
            color="#991B1B" if is_fail else "#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92, lw=0.6),
        )

    handles, labels = fig.axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.51, 0.992), handlelength=2.0, columnspacing=1.5)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_qualitative.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print("Saved:", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
