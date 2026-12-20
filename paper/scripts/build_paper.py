"""Clean multi-pass LaTeX builder + warning/BibTeX/anonymity auditor for CVPR'27 / ICCV'27 / ACM MM'27."""
from __future__ import annotations
import argparse, os, re, shutil, subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PREVIEW_ROOT = Path(os.environ.get("TEMP", r"D:\Temp")) / "temporac_pdf_previews"
ANON_FORBIDDEN = ("weiping", "minnesota", "appleweiping", "twin cities", "umn.edu")


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.setdefault("TEMP", r"D:\Temp")
    env.setdefault("TMP", r"D:\Temp")
    return subprocess.run(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")


def audit_anonymity(pdf_path: Path) -> list[str]:
    hits: list[str] = []
    if shutil.which("pdftotext"):
        txt = run(["pdftotext", str(pdf_path), "-"], pdf_path.parent).stdout.lower()
        for tok in ANON_FORBIDDEN:
            if tok in txt:
                hits.append(f"text:{tok}")
    raw = pdf_path.read_bytes().lower()
    for tok in ANON_FORBIDDEN:
        if tok.encode("ascii") in raw:
            hits.append(f"raw:{tok}")
    return hits


def build_pair(venue: str, suffix: str, render_png: bool = False) -> None:
    d = REPO / "paper" / venue
    assert d.is_dir(), f"Missing {d}"
    main_stem = f"main{suffix}"
    supp_stem = f"supplement{suffix}"
    label = f"{venue.upper()}{' [DOUBLE-BLIND]' if suffix else ' [AUTHOR-NAMED]'}"

    for ext in ("aux", "bbl", "blg", "brf", "out", "toc", "log"):
        for stem in (main_stem, supp_stem):
            p = d / f"{stem}.{ext}"
            if p.exists():
                p.unlink()

    steps = [
        (["pdflatex", "-interaction=nonstopmode", f"{supp_stem}.tex"], "supp1"),
        (["pdflatex", "-interaction=nonstopmode", f"{main_stem}.tex"], "main1"),
        (["bibtex", supp_stem], "bib_supp"),
        (["bibtex", main_stem], "bib_main"),
        (["pdflatex", "-interaction=nonstopmode", f"{supp_stem}.tex"], "supp2"),
        (["pdflatex", "-interaction=nonstopmode", f"{main_stem}.tex"], "main2"),
        (["pdflatex", "-interaction=nonstopmode", f"{supp_stem}.tex"], "supp3"),
        (["pdflatex", "-interaction=nonstopmode", f"{main_stem}.tex"], "main3"),
        (["pdflatex", "-interaction=nonstopmode", f"{supp_stem}.tex"], "supp4"),
        (["pdflatex", "-interaction=nonstopmode", f"{main_stem}.tex"], "main4"),
    ]
    outputs = {}
    for cmd, tag in steps:
        res = run(cmd, d)
        outputs[tag] = res.stdout
        if res.returncode != 0 and not tag.startswith("bib_"):
            print(f"[{label} {tag}] EXIT {res.returncode}")
            for line in res.stdout.splitlines():
                if line.startswith("!") or "Error" in line:
                    print("  ", line)

    print(f"\n================ {label} BUILD AUDIT ================")
    for btag in ("bib_main", "bib_supp"):
        btxt = outputs[btag]
        bwarns = [l for l in btxt.splitlines() if re.search(r"Warning--|error message", l, re.I)]
        print(f"--- {btag}: BibTeX warnings/errors = {len(bwarns)} ---")
        for bw in bwarns[:15]:
            print("  ", bw)
        if bwarns:
            raise RuntimeError(f"[{label} {btag}] Expected 0 BibTeX warnings, found {len(bwarns)}")

    for tag in ("main4", "supp4"):
        txt = outputs[tag]
        out_line = [l for l in txt.splitlines() if "Output written on" in l]
        warns = [l for l in txt.splitlines()
                 if re.search(r"Warning|Error|Overfull \\hbox|Overfull \\vbox|Underfull \\vbox|multiply|undefined|Missing character", l)
                 and "MiKTeX updates" not in l and "lineno Warning" not in l]
        print(f"--- {tag}: {out_line[-1] if out_line else 'NO OUTPUT'} (warnings={len(warns)}) ---")
        for w in warns[:15]:
            print("  ", w)

    if suffix == "_anonymous":
        for stem in (main_stem, supp_stem):
            pdf = d / f"{stem}.pdf"
            hits = audit_anonymity(pdf)
            print(f"--- anonymity audit ({stem}.pdf): {'PASS (0 leaks)' if not hits else 'LEAK: ' + ', '.join(hits)} ---")
            if hits:
                raise RuntimeError(f"Anonymity leak in {pdf}: {hits}")

    if render_png and shutil.which("pdftoppm"):
        pdir = PREVIEW_ROOT / f"{venue}{suffix}"
        if pdir.exists():
            shutil.rmtree(pdir)
        pdir.mkdir(parents=True, exist_ok=True)
        for stem in (main_stem, supp_stem):
            pdf = d / f"{stem}.pdf"
            if pdf.exists():
                run(["pdftoppm", "-png", "-r", "140", str(pdf), str(pdir / stem)], d)
        pngs = sorted(pdir.glob("*.png"))
        print(f"Rendered {len(pngs)} preview PNGs -> {pdir}")

    # Clean LaTeX auxiliary files after verified build so repo tree stays spotless
    for ext in ("aux", "bbl", "blg", "brf", "out", "toc", "log"):
        for stem in (main_stem, supp_stem):
            p = d / f"{stem}.{ext}"
            if p.exists():
                p.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("venues", nargs="*", default=["cvpr27", "iccv27", "acmmm27"])
    ap.add_argument("--mode", choices=["both", "named", "anon"], default="both")
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()
    suffixes = [""] if args.mode == "named" else (["_anonymous"] if args.mode == "anon" else ["", "_anonymous"])
    for v in args.venues:
        for s in suffixes:
            build_pair(v, s, render_png=args.png)
