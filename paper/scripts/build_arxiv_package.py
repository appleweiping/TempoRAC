"""Build and AutoTeX-verify a self-contained arXiv LaTeX submission archive (.tar.gz) for TempoRAC.

All custom \\tabinput{} table fragments and metrics_macros.tex are expanded inline into standard
LaTeX so arXiv Submission v1.5's static dependency scanner recognizes 100% of archived files as
'Used by: main.tex' with zero false 'Not used' deletion prompts.
"""
from __future__ import annotations
import re, shutil, subprocess, tarfile
from pathlib import Path

REPO = Path(r"E:\ICASSP_TempoRAC\TempoRAC-CVPR")
CVPR_DIR = REPO / "paper" / "cvpr27"
SHARED_FIGS = REPO / "paper" / "shared_figs"
SHARED_TABS = REPO / "paper" / "shared_tabs"
SHARED_BIB = REPO / "paper" / "shared_bib"

STAGE_DIR = REPO / "tmp" / "arxiv_stage"
SIM_DIR = REPO / "tmp" / "arxiv_autotex_sim"
PREVIEW_DIR = REPO / "tmp" / "pdf_previews" / "arxiv"
OUT_DIR = REPO / "paper" / "arxiv"
OUT_TAR = OUT_DIR / "TempoRAC_arXiv.tar.gz"
OUT_PREVIEW_PDF = OUT_DIR / "TempoRAC_arXiv_preview.pdf"

USED_FIGS = [
    "fig_intro.pdf",
    "fig_framework.png",
    "fig_analysis.pdf",
    "fig_qualitative.pdf",
]

SEC_FILES = [
    "0_abstract.tex",
    "1_intro.tex",
    "2_related.tex",
    "3_method.tex",
    "4_experiments.tex",
    "4b_analysis.tex",
    "5_conclusion.tex",
    "6_appendix.tex",
]

ARXIV_MAIN_TEX = r"""\pdfoutput=1
\documentclass[10pt,twocolumn,letterpaper]{article}
\usepackage[pagenumbers]{cvpr}
\usepackage{placeins}
\input{preamble}
\definecolor{cvprblue}{rgb}{0.21,0.49,0.74}
\usepackage[pagebackref,breaklinks,colorlinks,allcolors=cvprblue]{hyperref}

\title{TempoRAC: Multi-Rate Two-Depth Token Pyramids for Tempo-Robust Repetition Counting}

\author{Weiping Yan\\
Departments of Computer Science \& Engineering and Electrical \& Computer Engineering\\
University of Minnesota, Twin Cities, Minneapolis, MN, USA}

\begin{document}
\maketitle
\input{sec/0_abstract}
\input{sec/1_intro}
\input{sec/2_related}
\input{sec/3_method}
\input{sec/4_experiments}
\input{sec/4b_analysis}
\input{sec/5_conclusion}

\clearpage
\raggedbottom
{
    \small
    \linespread{0.93}\selectfont
    \setlength{\bibsep}{0pt}
    \bibliographystyle{ieeenat_fullname}
    \bibliography{main}
}

\clearpage
\appendix
\setcounter{section}{0}
\setcounter{table}{0}
\setcounter{figure}{0}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\theHsection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\theHtable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\theHfigure}{S\arabic{figure}}
\twocolumn[{%
  \begin{center}
    {\Large\bf TempoRAC: Multi-Rate Two-Depth Token Pyramids for Tempo-Robust\\Repetition Counting \par}
    \vspace{0.5em}
    {\large\bf Supplementary Material \par}
    \vspace{1.2em}
  \end{center}
}]
\input{sec/6_appendix}
\FloatBarrier
\end{document}
"""


def run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")


def inline_tabinputs(text: str) -> str:
    """Replace every \\tabinput{../shared_tabs/<name>} with the verbatim table row lines."""
    def _repl(m: re.Match) -> str:
        stem = m.group(1)
        fp = SHARED_TABS / f"{stem}.tex"
        assert fp.exists(), f"Missing table fragment: {fp}"
        return fp.read_text(encoding="utf-8").rstrip("\r\n")

    text = re.sub(r"\\tabinput\{\.\./shared_tabs/([A-Za-z0-9_\-]+)\}", _repl, text)
    text = text.replace("../shared_figs/", "figs/")
    text = text.replace("../shared_bib/main", "main")
    return text


def main() -> None:
    for d in (STAGE_DIR, SIM_DIR, PREVIEW_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Populate clean self-contained staging directory (zero ../ paths, zero \tabinput)
    (STAGE_DIR / "sec").mkdir()
    (STAGE_DIR / "figs").mkdir()

    (STAGE_DIR / "main.tex").write_text(ARXIV_MAIN_TEX, encoding="utf-8", newline="\n")

    # Clean preamble: remove xr, remove \tabinput macro, inline metrics_macros.tex directly
    pre = (CVPR_DIR / "preamble.tex").read_text(encoding="utf-8")
    pre = re.sub(r"^\s*\\usepackage\{xr\}\s*\r?\n", "", pre, flags=re.MULTILINE)
    pre = re.sub(r"^.*\\newcommand\{\\tabinput\}.*\r?\n", "", pre, flags=re.MULTILINE)
    macros = (SHARED_TABS / "metrics_macros.tex").read_text(encoding="utf-8").rstrip("\r\n")
    pre = pre.replace(r"\input{../shared_tabs/metrics_macros}", macros)
    (STAGE_DIR / "preamble.tex").write_text(pre, encoding="utf-8", newline="\n")

    shutil.copy2(CVPR_DIR / "cvpr.sty", STAGE_DIR / "cvpr.sty")
    # Temporary for BibTeX generation only (omitted from final archive since main.bbl is bundled)
    shutil.copy2(CVPR_DIR / "ieeenat_fullname.bst", STAGE_DIR / "ieeenat_fullname.bst")
    shutil.copy2(SHARED_BIB / "main.bib", STAGE_DIR / "main.bib")

    for name in SEC_FILES:
        txt = (CVPR_DIR / "sec" / name).read_text(encoding="utf-8")
        txt = inline_tabinputs(txt)
        (STAGE_DIR / "sec" / name).write_text(txt, encoding="utf-8", newline="\n")

    for name in USED_FIGS:
        shutil.copy2(SHARED_FIGS / name, STAGE_DIR / "figs" / name)

    # 2) Compile in STAGE_DIR with BibTeX to produce exact main.bbl
    for cmd, tag in [
        (["pdflatex", "-interaction=nonstopmode", "main.tex"], "p1"),
        (["bibtex", "main"], "bib"),
        (["pdflatex", "-interaction=nonstopmode", "main.tex"], "p2"),
        (["pdflatex", "-interaction=nonstopmode", "main.tex"], "p3"),
    ]:
        res = run(cmd, STAGE_DIR)
        if res.returncode != 0:
            print(f"[STAGE {tag}] FAILED exit={res.returncode}")
            print(res.stdout[-3000:])
            raise SystemExit(1)

    assert (STAGE_DIR / "main.bbl").exists(), "main.bbl missing after BibTeX!"

    # 3) Package clean POSIX .tar.gz with ONLY files directly referenced via standard LaTeX
    include_files = [
        "main.tex",
        "main.bbl",
        "preamble.tex",
        "cvpr.sty",
    ]
    include_files += [f"sec/{n}" for n in SEC_FILES]
    include_files += [f"figs/{n}" for n in USED_FIGS]

    for rel in include_files:
        fp = STAGE_DIR / rel
        assert fp.exists(), f"Missing {fp}"
        if rel.endswith(".tex"):
            body = fp.read_text(encoding="utf-8")
            assert "../" not in body, f"Forbidden relative parent path in {rel}"
            assert "\\tabinput" not in body, f"Unexpanded \\tabinput in {rel}"

    with tarfile.open(OUT_TAR, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        for rel in include_files:
            tf.add(STAGE_DIR / rel, arcname=rel)

    print(f"Created arXiv archive: {OUT_TAR} ({OUT_TAR.stat().st_size / 1024 / 1024:.2f} MB, {len(include_files)} files)")

    # 4) STRICT arXiv AutoTeX simulation: extract .tar.gz into empty SIM_DIR and run pdflatex ONLY (NO bibtex!)
    with tarfile.open(OUT_TAR, "r:gz") as tf:
        tf.extractall(SIM_DIR)

    last_out = ""
    for i in range(1, 4):
        res = run(["pdflatex", "-interaction=nonstopmode", "main.tex"], SIM_DIR)
        last_out = res.stdout
        if res.returncode != 0:
            print(f"[AutoTeX SIM pass {i}] FAILED exit={res.returncode}")
            print(res.stdout[-3000:])
            raise SystemExit(1)

    out_lines = [l for l in last_out.splitlines() if "Output written on" in l]
    warns = [l for l in last_out.splitlines()
             if re.search(r"Warning|Error|Overfull \\hbox|Underfull \\vbox|multiply|undefined|Missing character|destination with the same", l)
             and "Unused \\captionsetup" not in l and "MiKTeX updates" not in l]

    print(f"\n================ ARXIV AUTOTEX SIMULATION AUDIT ================")
    print(f"Output: {out_lines[-1] if out_lines else 'NONE'} (warnings={len(warns)})")
    for w in warns[:25]:
        print("  ", w)

    if shutil.which("pdftotext"):
        txt = run(["pdftotext", str(SIM_DIR / "main.pdf"), "-"], SIM_DIR).stdout
        bad_q = re.findall(r"\[?\?\]|\?\?", txt)
        print(f"Text check ([?] / ?? occurrences): {len(bad_q)}")

    shutil.copy2(SIM_DIR / "main.pdf", OUT_PREVIEW_PDF)

    if shutil.which("pdftoppm"):
        run(["pdftoppm", "-png", "-r", "140", str(OUT_PREVIEW_PDF), str(PREVIEW_DIR / "arxiv")], SIM_DIR)
        pngs = sorted(PREVIEW_DIR.glob("*.png"))
        print(f"Rendered {len(pngs)} preview PNGs -> {PREVIEW_DIR}")


if __name__ == "__main__":
    main()
