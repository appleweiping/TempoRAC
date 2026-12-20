# TempoRAC: Multi-Rate Two-Depth Token Pyramids for Tempo-Robust Repetition Counting

![TempoRAC Framework](paper/shared_figs/fig_framework.png)

**TempoRAC** is a lightweight whole-video RGB repetitive action counting framework built on a frozen ST-MAE ViT-B/16 multi-rate two-depth token pyramid (`s in {2, 4, 8}`, blocks 8 and 12), an exact algebraic cached `2x` pyramid shift (`{4, 8, 16}`), heterogeneous weak-count supervision (`H1b`), and mass-conserving `1x/2x` density contraction equivariance (`H3`).

With only **3.88M trainable parameters**, two-view TempoRAC executes in **12.11 decoder GFLOPs**, **10.30 ms latency**, and **105.24 MB peak VRAM** at `T = 900` frames (**38.96x fewer decoder FLOPs**, **7.34x lower latency**, and **12.98x lower peak VRAM** than ESCounts, and over **1,800x smaller** than 7B CountLLM).

## Unified-Protocol Cross-Benchmark Results (Held-Out Test Splits)

All models below receive identical test inputs and identical positive-count scoring (`MAE` with denominator `c_i + 0.1` and `OBO`, rounded counts; TempoRAC reports `Mean ± SD` across five independent runs):

| Method | Training Data | RepCount-A (MAE↓ / OBO↑) | UCFRep (MAE↓ / OBO↑) | Countix (MAE↓ / OBO↑) | QUVA Zero-Shot (MAE↓ / OBO↑) |
|---|---|---:|---:|---:|---:|
| RepNet | Synthetic, Countix | `0.2871 / 0.4106` | `0.3117 / 0.5714` | `0.3572 / 0.5972` | `0.2405 / 0.5200` |
| ESCounts | RepCount-A | `0.2151 / 0.5563` | `0.3416 / 0.4667` | `0.4004 / 0.4865` | `0.2991 / 0.3000` |
| TransRAC | RepCount-A | `0.5398 / 0.2318` | `0.7639 / 0.3048` | `0.7818 / 0.3017` | `0.5401 / 0.1900` |
| DeTRC | RepCount-A | `0.6551 / 0.2119` | `0.4796 / 0.4476` | `0.5245 / 0.3945` | `0.4228 / 0.2800` |
| **TempoRAC (Ours)** | RepCount-A, UCFRep, Countix | **`0.1274 ± 0.0070 / 0.7576 ± 0.0313`** | **`0.1871 ± 0.0121 / 0.7257 ± 0.0281`** | **`0.2305 ± 0.0198 / 0.6758 ± 0.0411`** | **`0.1902 ± 0.0085 / 0.5380 ± 0.0349`** |
| **Relative improvement** | vs. strongest baseline | **`+40.79% / +36.19%`** | **`+39.98% / +27.00%`** | **`+35.45% / +13.17%`** | **`+20.89% / +3.46%`** |

### Additional Highlights
- **Published RepCount-A Benchmark**: Outperforms 7B CountLLM (`0.162 / 0.639`) by **`+21.39%`** MAE and **`+18.56%`** OBO (`0.1307 ± 0.0070` under `c_i`-normalized MAE, `+19.35%`) and best published RGB baseline ESCounts (`0.213 / 0.563`) by **`+40.21%`** MAE.
- **Standard 421-Video UCFRep Refit**: Achieves **`0.1885 ± 0.0137`** MAE and **`0.7371 ± 0.0248`** OBO across five independent runs.
- **Non-Stationary Tempo-Warp Stress Test (`0.5x–2.0x` on RepCount-A)**: Achieves **`0.1616`** MAE / **`0.5762`** OBO (`0.1562` MAE / `0.6305` OBO in single-view mode), reducing warped error by **`+45.48%`** vs. ESCounts (`0.2965`) and **`+50.32%`** vs. RepNet (`0.3253`).

## Repository Structure & Reproducible Build Pipeline

- `temporac_cvpr/`: Core model architecture (`models.py`), multi-rate feature extraction (`extract_features.py`, `pool_features.py`), training/evaluation pipeline (`train.py`, `metrics.py`), non-stationary tempo-warp benchmark (`make_warp.py`), and automated evidence/LaTeX table generator (`final_tables_2027.py`).
- `docs/evidence/`: Verified evaluation JSONs across all benchmarks, ablations, tempo-warp stress tests, stream knockouts, and RTX 4090D efficiency profiling.
- `paper/shared_tabs/` & `paper/shared_bib/main.bib`: Auto-synchronized LaTeX table fragments, quantitative macros, and DBLP-verified bibliography shared across all manuscripts.
- `paper/{cvpr27,iccv27,acmmm27}/`: Camera-ready and double-blind (`*_anonymous`) LaTeX sources and compiled PDFs for main papers and supplementary materials, plus `paper/arxiv/TempoRAC_arXiv.tar.gz`.
- `paper/scripts/`: Automated table/figure generators and multi-pass PDF/arXiv builders:
  ```bash
  python temporac_cvpr/final_tables_2027.py
  python paper/scripts/build_paper.py
  python paper/scripts/build_arxiv_package.py
  ```
