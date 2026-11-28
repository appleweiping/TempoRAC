"""Clean multi-pass LaTeX builder + warning auditor + PNG renderer for CVPR'27 / ICCV'27 / ACM MM'27."""
from __future__ import annotations
import os, re, shutil, subprocess, sys
from pathlib import Path

REPO = Path(r"E:\ICASSP_TempoRAC\TempoRAC-CVPR")
PREVIEW_ROOT = REPO / "tmp" / "pdf_previews"


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")


def build_venue(venue: str, render_png: bool = True) -> None:
    d = REPO / "paper" / venue
    assert d.is_dir(), f"Missing {d}"
    # Clean stale aux/bbl/blg/brf/out/log before fresh cross-referenced build
    for ext in ("aux", "bbl", "blg", "brf", "out", "toc", "log"):
        for stem in ("main", "supplement"):
            p = d / f"{stem}.{ext}"
            if p.exists():
                p.unlink()

    # Exact cross-document pass order + final convergence pass for lineno/hyperref
    steps = [
        (["pdflatex", "-interaction=nonstopmode", "supplement.tex"], "supp1"),
        (["pdflatex", "-interaction=nonstopmode", "main.tex"], "main1"),
        (["bibtex", "supplement"], "bib_supp"),
        (["bibtex", "main"], "bib_main"),
        (["pdflatex", "-interaction=nonstopmode", "supplement.tex"], "supp2"),
        (["pdflatex", "-interaction=nonstopmode", "main.tex"], "main2"),
        (["pdflatex", "-interaction=nonstopmode", "supplement.tex"], "supp3"),
        (["pdflatex", "-interaction=nonstopmode", "main.tex"], "main3"),
        (["pdflatex", "-interaction=nonstopmode", "supplement.tex"], "supp4"),
        (["pdflatex", "-interaction=nonstopmode", "main.tex"], "main4"),
    ]
    outputs = {}
    for cmd, tag in steps:
        res = run(cmd, d)
        outputs[tag] = res.stdout
        if res.returncode != 0 and not tag.startswith("bib_"):
            print(f"[{venue} {tag}] EXIT {res.returncode}")
            for line in res.stdout.splitlines():
                if line.startswith("!") or "Error" in line:
                    print("  ", line)

    print(f"\n================ {venue.upper()} BUILD AUDIT ================")
    for tag in ("main4", "supp4"):
        txt = outputs[tag]
        out_line = [l for l in txt.splitlines() if "Output written on" in l]
        warns = [l for l in txt.splitlines()
                 if re.search(r"Warning|Error|Overfull \\hbox|Underfull \\vbox|multiply|undefined|Missing character", l)
                 and "Unused \\captionsetup" not in l and "MiKTeX updates" not in l and "lineno Warning" not in l]
        print(f"--- {tag}: {out_line[-1] if out_line else 'NO OUTPUT'} (warnings={len(warns)}) ---")
        for w in warns[:25]:
            print("  ", w)

    # Render pages to PNG on E:\tmp\pdf_previews\<venue>
    if render_png and shutil.which("pdftoppm"):
        pdir = PREVIEW_ROOT / venue
        if pdir.exists():
            shutil.rmtree(pdir)
        pdir.mkdir(parents=True, exist_ok=True)
        for stem in ("main", "supplement"):
            pdf = d / f"{stem}.pdf"
            if pdf.exists():
                run(["pdftoppm", "-png", "-r", "140", str(pdf), str(pdir / stem)], d)
        pngs = sorted(pdir.glob("*.png"))
        print(f"Rendered {len(pngs)} preview PNGs -> {pdir}")


if __name__ == "__main__":
    venues = sys.argv[1:] or ["cvpr27"]
    for v in venues:
        build_venue(v)
