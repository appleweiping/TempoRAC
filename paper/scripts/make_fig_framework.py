"""Generate Figure 2: Publication-grade TempoRAC Framework Figure.
Design rules strictly followed:
  - Pure white (#FFFFFF) background
  - Clean rounded solid/dashed container borders matching SLATE-Rec reference style
  - REAL RepCount-A dataset frames (stu6_63 sunlit squat; ZERO AI-generated people!)
  - Concise module names ONLY (no long prose walls)
  - 8 unique flat non-plastic editorial icons cropped cleanly from image-generator sprite sheet (each used once)
  - Real predicted density curve from stu6_63 inside the output panel
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

REPO = Path(r"E:\ICASSP_TempoRAC\TempoRAC-CVPR")
ICON_SHEET = REPO / "tmp/icons/icons_sheet.jpg"
FRAMES_DIR = REPO / "tmp/qual_pack/qual_export/frames/stu6_63"
SC_PATH = REPO / "tmp/qual_pack/qual_export/showcase_curves.json"
OUT_DIR = REPO / "paper/shared_figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def crop_icons(sheet_path: Path) -> list[np.ndarray]:
    """Slice 2x4 icon grid and tightly crop each icon with white background turned transparent."""
    im = Image.open(sheet_path).convert("RGB")
    arr = np.asarray(im)
    H, W, _ = arr.shape
    ch, cw = H // 2, W // 4
    icons = []
    for r in range(2):
        for c in range(4):
            cell = arr[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            # mask non-white pixels (handle slight JPEG ringing near 255)
            non_white = (cell < 242).any(axis=-1)
            ys, xs = np.where(non_white)
            pad = 6
            y0, y1 = max(0, ys.min() - pad), min(cell.shape[0], ys.max() + pad + 1)
            x0, x1 = max(0, xs.min() - pad), min(cell.shape[1], xs.max() + pad + 1)
            crop = cell[y0:y1, x0:x1]
            # make near-white outer pixels transparent
            rgba = np.dstack([crop, np.full(crop.shape[:2], 255, dtype=np.uint8)])
            white_mask = (crop[:, :, 0] > 244) & (crop[:, :, 1] > 244) & (crop[:, :, 2] > 244)
            rgba[white_mask, 3] = 0
            # pad to square so zoom behaves uniformly
            sh, sw = rgba.shape[:2]
            s = max(sh, sw)
            sq = np.zeros((s, s, 4), dtype=np.uint8)
            dy, dx = (s - sh) // 2, (s - sw) // 2
            sq[dy:dy + sh, dx:dx + sw] = rgba
            icons.append(sq)
    return icons


def place_icon(ax, icon_rgba: np.ndarray, x: float, y: float, zoom: float = 0.095, z: int = 8):
    oi = OffsetImage(icon_rgba, zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(oi, (x, y), frameon=False, pad=0.0, zorder=z)
    ax.add_artist(ab)


def rbox(ax, x, y, w, h, ec="#94A3B8", fc="white", lw=1.3, ls="-", r=0.14, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        edgecolor=ec, facecolor=fc, linewidth=lw, linestyle=ls, zorder=z
    )
    ax.add_patch(p)
    return p


def arrow(ax, x0, y0, x1, y1, color="#1E293B", lw=1.35, ls="-", rad=0.0, z=6):
    a = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=4.5,head_width=2.8",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0, shrinkB=0, zorder=z
    )
    ax.add_patch(a)
    return a


def load_real_frames(n: int = 4) -> list[np.ndarray]:
    # stu6_63: f0 (stand), f1 (squat), f2 (stand), f3 (squat)
    files = sorted(FRAMES_DIR.glob("*.jpg"))[:n]
    out = []
    for fp in files:
        im = Image.open(fp).convert("RGB")
        w, h = im.size
        # center crop slightly tighter around subject (4:3)
        nw = int(h * 1.25)
        x0 = (w - nw) // 2
        im = im.crop((x0, 0, x0 + nw, h)).resize((220, 176), Image.Resampling.LANCZOS)
        out.append(np.asarray(im))
    return out


def main():
    icons = crop_icons(ICON_SHEET)
    frames = load_real_frames(4)
    sc = json.loads(SC_PATH.read_text())
    d_curve = np.asarray(sc["rc_test__stu6_63"]["full_orig_density"], float)

    # Coordinate canvas: 0..16 x 0..5.6
    fig, ax = plt.subplots(figsize=(11.2, 3.95), dpi=300, facecolor="white")
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0, 5.65)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)

    # Outer dashed architectural border (matching SLATE-Rec Fig. 2 style)
    rbox(ax, 0.12, 0.42, 15.76, 5.10, ec="#94A3B8", fc="white", lw=1.15, ls="--", r=0.20, z=1)

    # ==================== STAGE 1: Multi-Rate Two-Depth Pyramid ====================
    rbox(ax, 0.30, 0.62, 5.55, 4.70, ec="#94A3B8", fc="white", lw=1.35, ls="-", r=0.18, z=2)
    ax.text(3.075, 5.06, "Multi-Rate Two-Depth Token Pyramid", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#0F172A", zorder=5)

    # Real RepCount-A video stack (top-left inside Stage 1)
    rbox(ax, 0.48, 2.78, 1.88, 1.98, ec="#1E3A5F", fc="white", lw=1.1, ls="--", r=0.12, z=3)
    ax.text(1.42, 4.54, "Input Video", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=5)
    # 4 cascaded real RepCount-A frames (stu6_63)
    coords = [(0.60, 3.82), (0.94, 3.58), (1.28, 3.34), (1.60, 3.10)]
    for idx_f, (fx, fy) in enumerate(coords):
        # frame border rectangle + image
        w_f, h_f = 0.68, 0.56
        ax.add_patch(Rectangle((fx - 0.015, fy - 0.015), w_f + 0.03, h_f + 0.03,
                               facecolor="white", edgecolor="#334155", lw=0.85, zorder=4 + idx_f * 2))
        ax.imshow(frames[idx_f], extent=[fx, fx + w_f, fy, fy + h_f], aspect="auto", zorder=5 + idx_f * 2)
    ax.text(1.42, 2.91, "$T$ frames (RepCount-A)", ha="center", va="center", fontsize=6.8, color="#475569", zorder=15)

    # Frozen ST-MAE Encoder box (bottom-left inside Stage 1)
    rbox(ax, 0.48, 0.84, 1.88, 1.62, ec="#475569", fc="#F8FAFC", lw=1.25, ls="-", r=0.12, z=3)
    place_icon(ax, icons[0], 0.96, 1.66, zoom=0.092, z=6)
    place_icon(ax, icons[1], 1.84, 1.66, zoom=0.088, z=6)
    ax.text(1.42, 2.26, "Frozen ST-MAE", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=6)
    ax.text(1.42, 1.03, "Blocks 8 & 12", ha="center", va="center", fontsize=7.2, color="#334155", zorder=6)

    arrow(ax, 1.42, 2.76, 1.42, 2.49, color="#1E293B", lw=1.35)

    # Grid-Aligned Token Pyramid (right side of Stage 1)
    rbox(ax, 2.66, 0.84, 3.00, 3.92, ec="#1E3A5F", fc="white", lw=1.15, ls="--", r=0.14, z=3)
    ax.text(4.16, 4.54, "Grid-Aligned Streams", ha="center", va="center", fontsize=8.1, fontweight="bold", color="#0F172A", zorder=5)
    place_icon(ax, icons[2], 4.16, 3.96, zoom=0.090, z=6)

    # Vector multi-rate aligned token bars (s=2, 4, 8 active + s=16 cached)
    bar_x0, bar_w = 3.24, 2.22
    levels = [
        (3.15, 16, "#DC2626", "#FEE2E2", "$s{=}2$",  "-",  1.0),
        (2.55,  8, "#D97706", "#FEF3C7", "$s{=}4$",  "-",  1.0),
        (1.95,  4, "#0D9488", "#CCFBF1", "$s{=}8$",  "-",  1.0),
        (1.22,  2, "#64748B", "#F1F5F9", "$s{=}16$", "--", 0.9),
    ]
    for by, n_seg, ec, fc, lab, ls, al in levels:
        ax.text(3.15, by + 0.16, lab, ha="right", va="center", fontsize=7.6, fontweight="bold",
                color="#475569" if ls == "--" else "#0F172A", zorder=6)
        seg_w = bar_w / n_seg
        for k in range(n_seg):
            ax.add_patch(Rectangle(
                (bar_x0 + k * seg_w + 0.012, by), seg_w - 0.024, 0.32,
                facecolor=fc, edgecolor=ec, lw=0.85, linestyle=ls, alpha=al, zorder=5
            ))
    ax.text(4.35, 1.00, "cached coarse stream", ha="center", va="center",
            fontsize=6.6, style="italic", color="#64748B", zorder=6)

    arrow(ax, 2.38, 1.65, 2.64, 1.65, color="#1E293B", lw=1.35)

    # ==================== STAGE 2: Pyramid Shift & Multi-Rate Fusion ====================
    rbox(ax, 6.08, 0.62, 4.42, 4.70, ec="#94A3B8", fc="white", lw=1.35, ls="-", r=0.18, z=2)
    ax.text(8.29, 5.06, "Pyramid Shift & Per-Cell Fusion", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#0F172A", zorder=5)

    # Upper sub-box: Cached Pyramid Shift (2x View)
    rbox(ax, 6.28, 3.42, 4.02, 1.34, ec="#D97706", fc="#FFFBEB", lw=1.25, ls="--", r=0.14, z=3)
    place_icon(ax, icons[3], 6.86, 4.09, zoom=0.088, z=6)
    ax.text(8.72, 4.38, "Cached Pyramid Shift ($2\\times$ View)", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color="#92400E", zorder=6)
    ax.text(8.72, 3.84, "$\\{\\mathbf{X}^{(4)},\\,\\mathbf{X}^{(8)},\\,\\mathbf{X}^{(16)}\\}$",
            ha="center", va="center", fontsize=8.5, color="#1E293B", zorder=6)

    # Lower-left sub-box: Spatial Attention Pooling
    rbox(ax, 6.28, 1.64, 1.92, 1.48, ec="#2563EB", fc="white", lw=1.2, ls="-", r=0.12, z=3)
    place_icon(ax, icons[4], 7.24, 2.55, zoom=0.090, z=6)
    ax.text(7.24, 1.91, "Spatial Attention\nPooling", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="#0F172A", zorder=6)

    # Lower-right sub-box: Cross-Rate Fusion
    rbox(ax, 8.46, 1.64, 1.84, 1.48, ec="#2563EB", fc="#EFF6FF", lw=1.2, ls="-", r=0.12, z=3)
    ax.text(9.38, 2.74, "Per-Cell Fusion", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color="#0F172A", zorder=6)
    ax.text(9.38, 2.28, "Base Grid ($2$-frame)", ha="center", va="center",
            fontsize=6.9, color="#334155", zorder=6)
    ax.text(9.38, 1.88, "$\\mathbf{z}_t = W[\\mathbf{x}_t^{(2)}\\Vert\\mathbf{x}_t^{(4)}\\Vert\\mathbf{x}_t^{(8)}]$",
            ha="center", va="center", fontsize=7.0, color="#1E3A8A", zorder=6)

    # Bottom sub-box: Dataset Token
    rbox(ax, 6.94, 0.80, 2.72, 0.62, ec="#0D9488", fc="white", lw=1.15, ls="--", r=0.12, z=3)
    place_icon(ax, icons[5], 7.36, 1.11, zoom=0.056, z=6)
    ax.text(8.58, 1.11, "Dataset Token ($+\\mathbf{e}_d$)", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color="#0F172A", zorder=6)

    # Connectors Stage 1 -> Stage 2
    arrow(ax, 5.68, 2.38, 6.26, 2.38, color="#1E293B", lw=1.45)  # 1x main path
    arrow(ax, 5.68, 4.08, 6.26, 4.08, color="#D97706", lw=1.45, ls="--")  # 2x shift path
    arrow(ax, 7.24, 3.40, 7.24, 3.14, color="#D97706", lw=1.3, ls="--")   # shift -> spatial pool
    arrow(ax, 8.22, 2.38, 8.44, 2.38, color="#1E293B", lw=1.35)           # pool -> fusion
    arrow(ax, 9.38, 1.44, 9.38, 1.62, color="#0D9488", lw=1.3)            # dataset token -> fusion

    # ==================== STAGE 3: Whole-Video Counting Decoder ====================
    rbox(ax, 10.74, 0.62, 4.96, 4.70, ec="#94A3B8", fc="white", lw=1.35, ls="-", r=0.18, z=2)
    ax.text(13.22, 5.06, "Whole-Video Counting Decoder", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color="#0F172A", zorder=5)

    # Temporal Encoder x3
    rbox(ax, 10.94, 2.98, 2.12, 1.78, ec="#2563EB", fc="white", lw=1.25, ls="-", r=0.12, z=3)
    place_icon(ax, icons[6], 12.00, 4.10, zoom=0.092, z=6)
    ax.text(12.00, 3.43, "Temporal Encoder $\\times 3$", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color="#0F172A", zorder=6)
    ax.text(12.00, 3.14, "DW-Conv · MHSA · MLP", ha="center", va="center",
            fontsize=6.6, color="#475569", zorder=6)

    # Density Head
    rbox(ax, 13.34, 2.98, 2.16, 1.78, ec="#2563EB", fc="white", lw=1.25, ls="-", r=0.12, z=3)
    place_icon(ax, icons[7], 14.42, 4.10, zoom=0.092, z=6)
    ax.text(14.42, 3.43, "Density Head", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color="#0F172A", zorder=6)
    ax.text(14.42, 3.14, "MLP + Softplus  $\\hat d(t)$", ha="center", va="center",
            fontsize=6.7, color="#475569", zorder=6)

    # Real Density Output & Two-View Count Aggregation (bottom of Stage 3)
    rbox(ax, 10.94, 0.84, 4.56, 1.84, ec="#1E3A5F", fc="#F8FAFC", lw=1.2, ls="--", r=0.14, z=3)
    ax.text(12.22, 2.48, "Predicted Density $\\hat d(t)$", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color="#0F172A", zorder=6)

    # Embedded mini-plot of REAL stu6_63 predicted density inside Stage 3!
    inset = fig.add_axes([0.692, 0.195, 0.148, 0.205], facecolor="white")
    t_ax = np.linspace(0, 1, len(d_curve))
    inset.fill_between(t_ax, 0, d_curve, color="#2563EB", alpha=0.22)
    inset.plot(t_ax, d_curve, color="#2563EB", lw=1.0)
    inset.set_xlim(0, 1)
    inset.set_ylim(0, d_curve.max() * 1.15)
    inset.set_xticks([])
    inset.set_yticks([])
    for sp in ("top", "right"):
        inset.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        inset.spines[sp].set_color("#64748B")
        inset.spines[sp].set_linewidth(0.7)
    inset.set_xlabel("Time $t$", fontsize=6.4, labelpad=1.5, color="#475569")

    # Two-view count & training objectives pill on right of density plot
    rbox(ax, 13.72, 1.06, 1.62, 1.38, ec="#0F172A", fc="white", lw=1.3, ls="-", r=0.12, z=5)
    ax.text(14.53, 2.20, "Two-View Count", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color="#0F172A", zorder=6)
    ax.text(14.53, 1.80, "$\\hat c = \\frac{1}{2}(\\hat c_{1\\times}+\\hat c_{2\\times})$",
            ha="center", va="center", fontsize=7.5, color="#1E3A8A", zorder=6)
    ax.text(14.53, 1.44, "$\\mathcal{L}_{\\mathrm{het}}$ + $\\mathcal{L}_{\\mathrm{eq}}$",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color="#B00000", zorder=6)
    ax.text(14.53, 1.18, "(train only, +0 params)",
            ha="center", va="center", fontsize=5.8, style="italic", color="#64748B", zorder=6)

    # Connectors Stage 2 -> Stage 3 -> Output (clean orthogonal dogleg)
    ax.plot([10.32, 10.62, 10.62], [2.38, 2.38, 3.86], color="#1E293B", lw=1.45, zorder=6)
    arrow(ax, 10.62, 3.86, 10.92, 3.86, color="#1E293B", lw=1.45)
    arrow(ax, 13.08, 3.86, 13.32, 3.86, color="#1E293B", lw=1.35)
    arrow(ax, 14.42, 2.96, 14.42, 2.70, color="#1E293B", lw=1.35)
    arrow(ax, 13.44, 1.75, 13.70, 1.75, color="#1E293B", lw=1.35)

    # ==================== Clean Bottom Legend Strip ====================
    leg_y = 0.16
    rbox(ax, 1.25, leg_y - 0.08, 0.34, 0.18, ec="#475569", fc="#F8FAFC", lw=1.1, r=0.04, z=5)
    ax.text(1.70, leg_y + 0.01, "Frozen Encoder (run once per stride)", ha="left", va="center", fontsize=7.1, color="#334155")

    rbox(ax, 5.75, leg_y - 0.08, 0.34, 0.18, ec="#2563EB", fc="#EFF6FF", lw=1.1, r=0.04, z=5)
    ax.text(6.20, leg_y + 0.01, "Trainable Decoder (3.88M, Weak-Count + Equiv. Loss)", ha="left", va="center", fontsize=7.1, color="#334155")

    arrow(ax, 11.75, leg_y + 0.01, 12.25, leg_y + 0.01, color="#D97706", lw=1.35, ls="--")
    ax.text(12.38, leg_y + 0.01, "Cached 2x Shift View (zero re-encoding)", ha="left", va="center", fontsize=7.1, color="#92400E")

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig_framework.{ext}"
        fig.savefig(out, dpi=300, facecolor="white")
        print("Saved:", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
