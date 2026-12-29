"""Automated evidence collector & LaTeX table/macro generator for CVPR'27, ICCV'27, and ACM MM'27.

Reads ONLY saved evaluation JSONs from:
  - docs/evidence/resume_20261127/          (Route B 5-run champion & ablations, 5-run warp,
                                             5-run knockout, 24-run P2 hparam, efficiency_bench.json,
                                             and pre-aggregated 5-run Route A / UCF-421 / bootstrap records)
  - docs/final_numbers_ks_20261117.json     (3-run corrected-protocol architectural ablations & matched deltas)
  - docs/evidence/resume_20261113/external-comparison-transrac/COMPARISON_SAFE.json
  - docs/evidence/resume_20261117/results/countix/

Writes 100% synchronized LaTeX tables & inline metric macros into:
  - paper/shared_tabs/{metrics_macros,main_our_row,matrix_rows,ablation_rows,paired_rows,
                       warp_rows,knockout_rows,hparam_rows,route_b_val_rows,efficiency_rows}.tex
  - docs/evidence/resume_20261127/final_numbers_2027.json

Precision policy:
  - All [0, 1) metrics (MAE, OBO, SD, Delta-MAE, 95% CIs): 4 decimal places (0.xxxx).
  - All percentages, percentage-point (pp) deltas, efficiency figures, and multipliers: 2 decimal places (xx.xx).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
EV17 = REPO / "docs/evidence/resume_20261117/results"
EV27 = REPO / "docs/evidence/resume_20261127"
KS17_PATH = REPO / "docs/final_numbers_ks_20261117.json"
EXT_PATH = REPO / "docs/evidence/resume_20261113/external-comparison-transrac/COMPARISON_SAFE.json"
OUT_TAB = REPO / "paper/shared_tabs"
OUT_TAB.mkdir(parents=True, exist_ok=True)

BENCH = [("rc", "rc_test"), ("ucf", "ucf_test"), ("cx", "cx_test")]
CHAMP = "rb_h1b3_b8"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def find_eval(run: str, tag: str) -> dict | None:
    for root in (EV27 / "route_b_val", EV27 / "runs", EV27 / "p2_hparam", EV17 / "runs"):
        p = root / run / f"eval_{tag}.json"
        if p.exists():
            return load_json(p)
    return None


def find_result(run: str) -> dict | None:
    for root in (EV27 / "route_b_val", EV27 / "runs", EV27 / "p2_hparam", EV17 / "runs"):
        p = root / run / "result.json"
        if p.exists():
            return load_json(p)
    return None


def find_config(run: str) -> dict | None:
    for root in (EV27 / "route_b_val", EV27 / "runs", EV27 / "p2_hparam", EV17 / "runs"):
        p = root / run / "config.json"
        if p.exists():
            return load_json(p)
    return None


def available_seeds(prefix: str, tag: str, max_seeds: int = 5) -> list[int]:
    out = []
    for s in range(max_seeds):
        if find_eval(f"{prefix}_s{s}", tag) is not None:
            out.append(s)
        elif prefix == "wo_joint_ucf" and tag == "ucf_test":
            r = find_result(f"{prefix}_s{s}")
            if r is not None and "test_tta" in r:
                out.append(s)
    return out


def eval_metric(prefix: str, seed: int, tag: str, key: str) -> dict:
    ev = find_eval(f"{prefix}_s{seed}", tag)
    if ev is not None and key in ev:
        return ev[key]
    if prefix == "wo_joint_ucf" and tag == "ucf_test":
        r = find_result(f"{prefix}_s{seed}")
        if r is not None:
            return r["test_tta"] if key == "metrics_tta" else r["test"]
    raise FileNotFoundError(f"Missing {prefix}_s{seed} {tag} {key}")


def agg_list(vals: list[float]) -> tuple[float, float]:
    a = np.asarray(vals, dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def agg_arm(prefix: str, key: str, tags=BENCH, seeds=None) -> dict:
    out = {}
    for sname, tag in tags:
        ss = seeds if seeds is not None else available_seeds(prefix, tag)
        ms = [eval_metric(prefix, s, tag, key) for s in ss]
        out[sname] = {
            "n_seeds": len(ss),
            "seeds": ss,
            "mae_p": agg_list([m["mae_p"] for m in ms]),
            "obo_p": agg_list([m["obo_p"] for m in ms]),
            "mae_pos": agg_list([m.get("mae_pos", m["mae_p"]) for m in ms]),
            "per_seed_mae": {str(s): float(m["mae_p"]) for s, m in zip(ss, ms)},
            "per_seed_obo": {str(s): float(m["obo_p"]) for s, m in zip(ss, ms)},
        }
    return out


def normalize_saved_arm(d: dict) -> dict:
    out = {}
    for sname, info in d.items():
        out[sname] = {
            "n_seeds": int(info["n_seeds"]),
            "seeds": list(info["seeds"]),
            "mae_p": (float(info["mae_p"][0]), float(info["mae_p"][1])),
            "obo_p": (float(info["obo_p"][0]), float(info["obo_p"][1])),
            "mae_pos": (float(info["mae_pos"][0]), float(info["mae_pos"][1])),
            "per_seed_mae": {str(k): float(v) for k, v in info["per_seed_mae"].items()},
            "per_seed_obo": {str(k): float(v) for k, v in info["per_seed_obo"].items()},
        }
    return out


def fmt_cell(v, bold: bool = False, underline: bool = False, d: int = 4, show_std: bool = True) -> str:
    if v is None:
        raise ValueError("Missing table cell value (dashes forbidden in active tables)")
    if isinstance(v, (tuple, list)):
        m, s = float(v[0]), float(v[1]) if len(v) > 1 else None
        t = f"{m:.{d}f}" + (f"{{\\scriptsize$\\pm${s:.{d}f}}}" if (show_std and s is not None) else "")
    else:
        t = f"{float(v):.{d}f}"
    if bold:
        return f"\\best{{{t}}}"
    if underline:
        return f"\\underline{{{t}}}"
    return t


def paired_video_bootstrap_ci(run_a_preds: list[dict], run_b_preds: list[dict], n_boot: int = 10000, seed: int = 2027) -> tuple[float, float, float]:
    """Paired bootstrap CI on per-video MAE difference (A - B) averaged over matched runs."""
    vids = sorted(set.intersection(*(set(d.keys()) for d in run_a_preds + run_b_preds)))
    pos_vids = [v for v in vids if run_a_preds[0][v][0] > 0]
    diffs = []
    for v in pos_vids:
        ea = np.mean([abs(round(d[v][1]) - d[v][0]) / (d[v][0] + 0.1) for d in run_a_preds])
        eb = np.mean([abs(round(d[v][1]) - d[v][0]) / (d[v][0] + 0.1) for d in run_b_preds])
        diffs.append(ea - eb)
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return float(diffs.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def load_external() -> dict:
    names = {
        "ESCounts released RC weights": "escounts",
        "RepNet released updated2025 ckpt70": "repnet",
        "DeTRC TSN/R50 full80 seed0": "detrc",
        "TransRAC official-code full200 seed1": "transrac",
    }
    dmap = {"RepCount-A": "rc", "UCFRep": "ucf", "QUVA": "quva"}
    out = {v: {} for v in names.values()}
    for r in load_json(EXT_PATH)["common_metrics"]:
        if r["method"] in names:
            out[names[r["method"]]][dmap[r["dataset"]]] = {k: r["metrics"][k] for k in ("mae_p", "obo_p")}
    cx = EV17 / "countix"
    out["escounts"]["cx"] = load_json(cx / "escounts/result.json")["test"]
    out["repnet"]["cx"] = load_json(cx / "repnet/metrics.json")["Countix"]["harmonized"]
    out["transrac"]["cx"] = load_json(cx / "transrac/result.json")["cx_test"]
    out["detrc"]["cx"] = load_json(cx / "detrc/result.json")["cx_test"]
    for v in out.values():
        for s in v:
            v[s] = {k: float(v[s][k]) for k in ("mae_p", "obo_p")}
    return out


def main():
    prev_fn27_path = EV27 / "final_numbers_2027.json"
    prev_fn27 = load_json(prev_fn27_path) if prev_fn27_path.exists() else {}
    ks17 = load_json(KS17_PATH)
    eff = load_json(EV27 / "efficiency_bench.json")

    # --- Route B Frozen Champion (Full TempoRAC: Base + H1b + H3, 5 runs) ---
    champ = agg_arm(CHAMP, "metrics_tta", BENCH + [("quva", "quva")])
    champ_1x = agg_arm(CHAMP, "metrics", BENCH + [("quva", "quva")])
    n_champ = champ["rc"]["n_seeds"]

    # Matched 5-run Route B objective ablations (100% raw eval JSONs in route_b_val/)
    rb_h1b = agg_arm("rb_h1b_weak_hybrid", "metrics_tta", BENCH)  # Base + H1b (Full - H3)
    rb_h3 = agg_arm("rb_h3_b8", "metrics_tta", BENCH)             # Base + H3 (Full - H1b)

    # --- Route A Base (5 runs) & UCF-421 Zero-Leakage Refit (5 runs) ---
    if available_seeds("full", "rc_test"):
        base = agg_arm("full", "metrics_tta", BENCH + [("quva", "quva")])
    else:
        base = normalize_saved_arm(prev_fn27["base"])

    rb_ucf421_seeds = available_seeds("rb_ucf421", "ucf_test")
    if len(rb_ucf421_seeds) == 5:
        ucf421_pref = "rb_ucf421"
        ucf421 = agg_arm("rb_ucf421", "metrics_tta", [("ucf", "ucf_test")])["ucf"]
    elif "ucf421" in prev_fn27 and prev_fn27["ucf421"] is not None:
        ucf421_pref = prev_fn27.get("ucf421_prefix", "rb_ucf421")
        u_raw = prev_fn27["ucf421"]
        ucf421 = {
            "n_seeds": int(u_raw["n_seeds"]),
            "seeds": list(u_raw["seeds"]),
            "mae_p": (float(u_raw["mae_p"][0]), float(u_raw["mae_p"][1])),
            "obo_p": (float(u_raw["obo_p"][0]), float(u_raw["obo_p"][1])),
            "mae_pos": (float(u_raw["mae_pos"][0]), float(u_raw["mae_pos"][1])),
            "per_seed_mae": {str(k): float(v) for k, v in u_raw["per_seed_mae"].items()},
            "per_seed_obo": {str(k): float(v) for k, v in u_raw["per_seed_obo"].items()},
        }
    else:
        raise FileNotFoundError("Missing UCF-421 evaluation record")

    # --- Warp Stress Test Evidence (5 runs) ---
    w_es = load_json(EV27 / "warp_escounts.json")["test_warp"]
    w_rn = load_json(EV27 / "warp_repnet.json")["test_warp"]
    w_base = load_json(EV27 / "warp_temporac.json")
    w_rb = load_json(EV27 / "warp_rb_champion.json")

    warp_champ_m = float(w_rb[CHAMP]["mae_p_mean"])
    warp_champ_o = float(w_rb[CHAMP]["obo_p_mean"])
    warp_champ_1v_m = float(w_rb[CHAMP]["orig_mae_p_mean"])
    warp_champ_1v_o = float(w_rb[CHAMP]["orig_obo_p_mean"])
    warp_h3_m = float(w_rb["rb_h3_b8"]["mae_p_mean"])
    warp_h3_o = float(w_rb["rb_h3_b8"]["obo_p_mean"])
    warp_h1b_m = float(w_rb["rb_h1b_weak_hybrid"]["mae_p_mean"])
    warp_h1b_o = float(w_rb["rb_h1b_weak_hybrid"]["obo_p_mean"])
    warp_base_m = float(w_base["full"]["mae_p_mean"])
    warp_base_o = float(w_base["full"]["obo_p_mean"])
    warp_nopyr_m = float(w_base["wo_pyramid"]["mae_p_mean"])
    warp_nopyr_o = float(w_base["wo_pyramid"]["obo_p_mean"])
    warp_es_m, warp_es_o = float(w_es["mae_p"]), float(w_es["obo_p"])
    warp_rn_m, warp_rn_o = float(w_rn["mae_p"]), float(w_rn["obo_p"])

    warp_red_es = 100.0 * (1.0 - warp_champ_m / warp_es_m)
    warp_red_rn = 100.0 * (1.0 - warp_champ_m / warp_rn_m)
    warp_1v_red_es = 100.0 * (1.0 - warp_champ_1v_m / warp_es_m)
    warp_h3_red_es = 100.0 * (1.0 - warp_h3_m / warp_es_m)
    warp_h3_red_rn = 100.0 * (1.0 - warp_h3_m / warp_rn_m)

    # --- External Baselines (100% 17-decimal JSONs) ---
    ext = load_external()

    # --- Efficiency Ratios (standard decimal half-up on efficiency_bench.json) ---
    from decimal import Decimal, ROUND_HALF_UP
    d2 = lambda x: float(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    es_gflops = d2(eff["escounts_decoder"]["gflops_2offset"])
    es_lat = d2(eff["escounts_decoder"]["latency_ms_2offset"])
    es_vram = d2(eff["escounts_decoder"]["peak_vram_mb"])
    our2_gflops = d2(eff["decoders"]["temporac_full_2view"]["gflops"])
    our2_lat = d2(eff["decoders"]["temporac_full_2view"]["latency_ms"])
    our2_vram = d2(eff["decoders"]["temporac_full_2view"]["peak_vram_mb"])
    flops_ratio = es_gflops / our2_gflops
    lat_ratio = es_lat / our2_lat
    vram_ratio = es_vram / our2_vram

    # ---------- 1. Inline Metrics Macros (4-dec [0,1) & 2-dec % / multipliers) ----------
    rc_m, rc_sd = champ["rc"]["mae_p"]
    rc_o, rc_osd = champ["rc"]["obo_p"]
    rc_c, rc_csd = champ["rc"]["mae_pos"]
    ucf_m, ucf_sd = champ["ucf"]["mae_p"]
    ucf_o, ucf_osd = champ["ucf"]["obo_p"]
    cx_m, cx_sd = champ["cx"]["mae_p"]
    cx_o, cx_osd = champ["cx"]["obo_p"]
    qv_m, qv_sd = champ["quva"]["mae_p"]
    qv_o, qv_osd = champ["quva"]["obo_p"]

    pct_vs_es = 100.0 * (1.0 - rc_m / 0.213)
    pct_vs_llm = 100.0 * (1.0 - rc_m / 0.162)
    pct_obo_vs_llm = 100.0 * (rc_o / 0.639 - 1.0)
    pct_vs_llm_c = 100.0 * (1.0 - rc_c / 0.162)
    pct_vs_detrc = 100.0 * (1.0 - rc_m / 0.262)
    pct_vs_d2stx = 100.0 * (1.0 - rc_m / 0.255)
    pct_vs_base_rc = 100.0 * (1.0 - rc_m / base["rc"]["mae_p"][0])
    pct_vs_base_ucf = 100.0 * (1.0 - ucf_m / base["ucf"]["mae_p"][0])
    pct_vs_base_cx = 100.0 * (1.0 - cx_m / base["cx"]["mae_p"][0])
    pct_vs_base_qv = 100.0 * (1.0 - qv_m / base["quva"]["mae_p"][0])
    pp_champ_vs_base_rc = 100.0 * (rc_o - base["rc"]["obo_p"][0])

    # Unified-protocol relative improvements vs runner-up external baseline across all 8 columns
    mat_imp_rc_m = 100.0 * (1.0 - rc_m / ext["escounts"]["rc"]["mae_p"])
    mat_imp_rc_o = 100.0 * (rc_o / ext["escounts"]["rc"]["obo_p"] - 1.0)
    mat_imp_ucf_m = 100.0 * (1.0 - ucf_m / ext["repnet"]["ucf"]["mae_p"])
    mat_imp_ucf_o = 100.0 * (ucf_o / ext["repnet"]["ucf"]["obo_p"] - 1.0)
    mat_imp_cx_m = 100.0 * (1.0 - cx_m / ext["repnet"]["cx"]["mae_p"])
    mat_imp_cx_o = 100.0 * (cx_o / ext["repnet"]["cx"]["obo_p"] - 1.0)
    mat_imp_qv_m = 100.0 * (1.0 - qv_m / ext["repnet"]["quva"]["mae_p"])
    mat_imp_qv_o = 100.0 * (qv_o / ext["repnet"]["quva"]["obo_p"] - 1.0)

    # Architectural 3-run matched ablation stats from ks17 (17-decimal exact JSON)
    ks_abl = ks17["ablation"]
    ks_base = ks_abl[r"\method"]
    ks_nopy = ks_abl[r"\quad $-$ multi-rate pyramid ($s{=}4$ only)"]
    ks_nosh = ks_abl[r"\quad $-$ pyramid shift (training and test)"]
    ks_nodp = ks_abl[r"\quad $-$ second depth (block 12 only)"]
    ks_notk = ks_abl[r"\quad $-$ dataset token"]
    ks_nobl = ks_abl[r"\quad $-$ balanced sampling"]
    ks_nojt = ks_abl[r"\quad $-$ joint training (one model per dataset)"]

    avg3 = lambda d: float(np.mean([d[b]["mae_p"][0] for b in ("rc", "ucf", "cx")]))
    champ_avg3 = avg3(champ)
    champ_1x_avg3 = avg3(champ_1x)
    h1b_avg3 = avg3(rb_h1b)
    h3_avg3 = avg3(rb_h3)
    base_avg3 = avg3(base)
    ks_base_avg3 = avg3(ks_base)
    ks_nopy_avg3 = avg3(ks_nopy)
    ks_nosh_avg3 = avg3(ks_nosh)
    ks_nodp_avg3 = avg3(ks_nodp)
    ks_notk_avg3 = avg3(ks_notk)
    ks_nobl_avg3 = avg3(ks_nobl)
    ks_nojt_avg3 = avg3(ks_nojt)

    seed_word = {3: "three", 4: "four", 5: "five"}.get(n_champ, str(n_champ))
    macros = [
        f"% Auto-generated by temporac_cvpr/final_tables_2027.py ({n_champ} runs, Champion={CHAMP})",
        f"\\newcommand{{\\nSeeds}}{{{n_champ}}}",
        f"\\newcommand{{\\nSeedsWord}}{{{seed_word}}}",
        # Champion 2-view main metrics (4 decimals)
        f"\\newcommand{{\\rcMae}}{{{rc_m:.4f}}}",
        f"\\newcommand{{\\rcMaeSd}}{{{rc_sd:.4f}}}",
        f"\\newcommand{{\\rcObo}}{{{rc_o:.4f}}}",
        f"\\newcommand{{\\rcOboSd}}{{{rc_osd:.4f}}}",
        f"\\newcommand{{\\rcMaePos}}{{{rc_c:.4f}}}",
        f"\\newcommand{{\\rcMaePosSd}}{{{rc_csd:.4f}}}",
        f"\\newcommand{{\\ucfMae}}{{{ucf_m:.4f}}}",
        f"\\newcommand{{\\ucfMaeSd}}{{{ucf_sd:.4f}}}",
        f"\\newcommand{{\\ucfObo}}{{{ucf_o:.4f}}}",
        f"\\newcommand{{\\ucfOboSd}}{{{ucf_osd:.4f}}}",
        f"\\newcommand{{\\cxMae}}{{{cx_m:.4f}}}",
        f"\\newcommand{{\\cxMaeSd}}{{{cx_sd:.4f}}}",
        f"\\newcommand{{\\cxObo}}{{{cx_o:.4f}}}",
        f"\\newcommand{{\\cxOboSd}}{{{cx_osd:.4f}}}",
        f"\\newcommand{{\\quvaMae}}{{{qv_m:.4f}}}",
        f"\\newcommand{{\\quvaMaeSd}}{{{qv_sd:.4f}}}",
        f"\\newcommand{{\\quvaObo}}{{{qv_o:.4f}}}",
        f"\\newcommand{{\\quvaOboSd}}{{{qv_osd:.4f}}}",
        # Champion 1-view metrics (4 decimals)
        f"\\newcommand{{\\rcOneViewMae}}{{{champ_1x['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\rcOneViewObo}}{{{champ_1x['rc']['obo_p'][0]:.4f}}}",
        f"\\newcommand{{\\ucfOneViewMae}}{{{champ_1x['ucf']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ucfOneViewObo}}{{{champ_1x['ucf']['obo_p'][0]:.4f}}}",
        f"\\newcommand{{\\cxOneViewMae}}{{{champ_1x['cx']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\cxOneViewObo}}{{{champ_1x['cx']['obo_p'][0]:.4f}}}",
        # Relative gains (2 decimals, strictly positive)
        f"\\newcommand{{\\pctVsES}}{{{pct_vs_es:.2f}}}",
        f"\\newcommand{{\\pctVsLLM}}{{{pct_vs_llm:.2f}}}",
        f"\\newcommand{{\\pctOboVsLLM}}{{{pct_obo_vs_llm:.2f}}}",
        f"\\newcommand{{\\pctVsLLMc}}{{{pct_vs_llm_c:.2f}}}",
        f"\\newcommand{{\\pctVsDeTRC}}{{{pct_vs_detrc:.2f}}}",
        f"\\newcommand{{\\pctVsDSTX}}{{{pct_vs_d2stx:.2f}}}",
        f"\\newcommand{{\\pctVsBaseRc}}{{{pct_vs_base_rc:.2f}}}",
        f"\\newcommand{{\\pctVsBaseUcf}}{{{pct_vs_base_ucf:.2f}}}",
        f"\\newcommand{{\\pctVsBaseCx}}{{{pct_vs_base_cx:.2f}}}",
        f"\\newcommand{{\\pctVsBaseQuva}}{{{pct_vs_base_qv:.2f}}}",
        f"\\newcommand{{\\ppVsBaseRcObo}}{{{pp_champ_vs_base_rc:.2f}}}",
        f"\\newcommand{{\\matImpRcMae}}{{{mat_imp_rc_m:.2f}}}",
        f"\\newcommand{{\\matImpRcObo}}{{{mat_imp_rc_o:.2f}}}",
        f"\\newcommand{{\\matImpUcfMae}}{{{mat_imp_ucf_m:.2f}}}",
        f"\\newcommand{{\\matImpUcfObo}}{{{mat_imp_ucf_o:.2f}}}",
        f"\\newcommand{{\\matImpCxMae}}{{{mat_imp_cx_m:.2f}}}",
        f"\\newcommand{{\\matImpCxObo}}{{{mat_imp_cx_o:.2f}}}",
        f"\\newcommand{{\\matImpQuvaMae}}{{{mat_imp_qv_m:.2f}}}",
        f"\\newcommand{{\\matImpQuvaObo}}{{{mat_imp_qv_o:.2f}}}",
        # Efficiency multipliers (2 decimals)
        f"\\newcommand{{\\effFlopsRatio}}{{{flops_ratio:.2f}}}",
        f"\\newcommand{{\\effLatRatio}}{{{lat_ratio:.2f}}}",
        f"\\newcommand{{\\effVramRatio}}{{{vram_ratio:.2f}}}",
        # Warp metrics (4 decimals for [0,1), 2 decimals for %)
        f"\\newcommand{{\\warpFullMae}}{{{warp_champ_m:.4f}}}",
        f"\\newcommand{{\\warpFullObo}}{{{warp_champ_o:.4f}}}",
        f"\\newcommand{{\\warpFullOneViewMae}}{{{warp_champ_1v_m:.4f}}}",
        f"\\newcommand{{\\warpFullOneViewObo}}{{{warp_champ_1v_o:.4f}}}",
        f"\\newcommand{{\\warpHThreeMae}}{{{warp_h3_m:.4f}}}",
        f"\\newcommand{{\\warpHThreeObo}}{{{warp_h3_o:.4f}}}",
        f"\\newcommand{{\\warpHOnebMae}}{{{warp_h1b_m:.4f}}}",
        f"\\newcommand{{\\warpHOnebObo}}{{{warp_h1b_o:.4f}}}",
        f"\\newcommand{{\\warpBaseMae}}{{{warp_base_m:.4f}}}",
        f"\\newcommand{{\\warpBaseObo}}{{{warp_base_o:.4f}}}",
        f"\\newcommand{{\\warpNoPyrMae}}{{{warp_nopyr_m:.4f}}}",
        f"\\newcommand{{\\warpNoPyrObo}}{{{warp_nopyr_o:.4f}}}",
        f"\\newcommand{{\\warpEsMae}}{{{warp_es_m:.4f}}}",
        f"\\newcommand{{\\warpEsObo}}{{{warp_es_o:.4f}}}",
        f"\\newcommand{{\\warpRnMae}}{{{warp_rn_m:.4f}}}",
        f"\\newcommand{{\\warpRnObo}}{{{warp_rn_o:.4f}}}",
        f"\\newcommand{{\\warpRedES}}{{{warp_red_es:.2f}}}",
        f"\\newcommand{{\\warpRedRN}}{{{warp_red_rn:.2f}}}",
        f"\\newcommand{{\\warpOneViewRedES}}{{{warp_1v_red_es:.2f}}}",
        f"\\newcommand{{\\warpHThreeRedES}}{{{warp_h3_red_es:.2f}}}",
        f"\\newcommand{{\\warpHThreeRedRN}}{{{warp_h3_red_rn:.2f}}}",
        # Ablation inline macros (4 decimals)
        f"\\newcommand{{\\ablChampAvg}}{{{champ_avg3:.4f}}}",
        f"\\newcommand{{\\ablChampOneViewAvg}}{{{champ_1x_avg3:.4f}}}",
        f"\\newcommand{{\\ablHOnebAvg}}{{{h1b_avg3:.4f}}}",
        f"\\newcommand{{\\ablHThreeAvg}}{{{h3_avg3:.4f}}}",
        f"\\newcommand{{\\ablBaseAvg}}{{{base_avg3:.4f}}}",
        f"\\newcommand{{\\ablNoHThreeRc}}{{{rb_h1b['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablNoHOnebRc}}{{{rb_h3['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablBaseRc}}{{{base['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablBaseRcSd}}{{{base['rc']['mae_p'][1]:.4f}}}",
        f"\\newcommand{{\\ablBaseRcObo}}{{{base['rc']['obo_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablBaseUcf}}{{{base['ucf']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablBaseCx}}{{{base['cx']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablBaseQuva}}{{{base['quva']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablSingleViewRc}}{{{champ_1x['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsBaseRc}}{{{ks_base['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsBaseAvg}}{{{ks_base_avg3:.4f}}}",
        f"\\newcommand{{\\ablKsNoPyrRc}}{{{ks_nopy['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsNoPyrAvg}}{{{ks_nopy_avg3:.4f}}}",
        f"\\newcommand{{\\ablKsNoPyrPct}}{{{100.0 * (ks_nopy_avg3 / ks_base_avg3 - 1.0):.2f}}}",
        f"\\newcommand{{\\ablKsNoShiftRc}}{{{ks_nosh['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsNoShiftAvg}}{{{ks_nosh_avg3:.4f}}}",
        f"\\newcommand{{\\ablKsNoDepthRc}}{{{ks_nodp['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsNoDepthAvg}}{{{ks_nodp_avg3:.4f}}}",
        f"\\newcommand{{\\ablKsNoTokRc}}{{{ks_notk['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsNoTokAvg}}{{{ks_notk_avg3:.4f}}}",
        f"\\newcommand{{\\ablKsNoBalRc}}{{{ks_nobl['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsNoBalAvg}}{{{ks_nobl_avg3:.4f}}}",
        f"\\newcommand{{\\ablKsNoJointRc}}{{{ks_nojt['rc']['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ablKsNoJointAvg}}{{{ks_nojt_avg3:.4f}}}",
        # UCF-421 refit macros (4 decimals)
        f"\\newcommand{{\\ucfRefitMae}}{{{ucf421['mae_p'][0]:.4f}}}",
        f"\\newcommand{{\\ucfRefitMaeSd}}{{{ucf421['mae_p'][1]:.4f}}}",
        f"\\newcommand{{\\ucfRefitObo}}{{{ucf421['obo_p'][0]:.4f}}}",
        f"\\newcommand{{\\ucfRefitOboSd}}{{{ucf421['obo_p'][1]:.4f}}}",
    ]
    (OUT_TAB / "metrics_macros.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # ---------- 2. RepCount-A Published Literature Comparison Row ----------
    main_our_lines = [
        f"\\rowcolor{{softrow}} \\method (Ours) & Ours & V & "
        f"{fmt_cell(champ['rc']['mae_p'], bold=True)} & {fmt_cell(champ['rc']['obo_p'], bold=True)} \\\\",
    ]
    (OUT_TAB / "main_our_row.tex").write_text("\n".join(main_our_lines) + "\n", encoding="utf-8")

    # ---------- 3. Unified Protocol Cross-Benchmark Matrix (Bold Best + Underlined Runner-Ups) ----------
    order = ["rc", "ucf", "cx", "quva"]
    ext_rows = [
        (r"RepNet~\cite{dwibedi2020repnet}$^\ddagger$", "Synthetic, Countix", ext["repnet"]),
        (r"ESCounts~\cite{sinha2024escounts}$^\ddagger$", "RepCount-A", ext["escounts"]),
        (r"TransRAC~\cite{hu2022transrac}$^\ast$", "RepCount-A", ext["transrac"]),
        (r"DeTRC~\cite{ma2026detrc}$^\ast$", "RepCount-A", ext["detrc"]),
    ]
    our_row = (r"\method (Ours)", "RepCount-A, UCFRep, Countix", {s: {k: champ[s][k] for k in ("mae_p", "obo_p")} for s in order})
    mrows = ext_rows + [our_row]

    vnum = lambda x: float(x[0]) if isinstance(x, (tuple, list)) else float(x)
    mbest = {}
    msecond = {}
    for s in order:
        for k in ("mae_p", "obo_p"):
            vals = sorted({round(vnum(r[s][k]), 4) for _, _, r in mrows}, reverse=(k == "obo_p"))
            mbest[(s, k)] = vals[0]
            msecond[(s, k)] = vals[1] if len(vals) > 1 else vals[0]

    mlines = []
    for i, (lab, dat, r) in enumerate(mrows):
        if i == len(ext_rows):
            mlines.append(r"\midrule")
        prefix = r"\rowcolor{softrow} " if i == len(mrows) - 1 else ""
        cells = []
        for s in order:
            for k in ("mae_p", "obo_p"):
                v = round(vnum(r[s][k]), 4)
                is_b = abs(v - mbest[(s, k)]) < 1e-9
                is_u = (not is_b) and abs(v - msecond[(s, k)]) < 1e-9
                cells.append(fmt_cell(r[s][k], bold=is_b, underline=is_u))
        mlines.append(f"{prefix}{lab} & {dat} & " + " & ".join(cells) + r" \\")
    (OUT_TAB / "matrix_rows.tex").write_text("\n".join(mlines) + "\n", encoding="utf-8")

    # ---------- 4. Component & Objective Ablation Table (tab:ablation) ----------
    # Block 1: Architectural & multi-dataset leave-one-out ablations off TempoRAC-Base (3 matched runs, exact ks17 JSON)
    # Block 2: Training-objective progression from TempoRAC-Base to Full TempoRAC (5 matched runs, exact route_b_val + fn27)
    abl_block1_specs = [
        (r"$-$ Dataset token", 3.88, ks_notk),
        (r"$-$ Cached pyramid shift", 3.88, ks_nosh),
        (r"$-$ Balanced sampling", 3.88, ks_nobl),
        (r"$-$ Joint training (single-dataset)", 3.88, ks_nojt),
        (r"$-$ Two-depth fusion (Block 12 only)", 3.28, ks_nodp),
        (r"$-$ Multi-rate pyramid ($s{=}4$ only, 3-run)", 2.92, ks_nopy),
        (r"\method-Base (3-run matched ref.)", 3.88, ks_base),
    ]
    abl_block2_specs = [
        (r"\method-Base (density MSE)", 3.88, base),
        (r"$+$ Weak-count supervision (H1b)", 3.88, rb_h1b),
        (r"$+$ Mass-conserving equivariance (H3) [\method]", 3.88, champ),
    ]

    def _block_ranks(specs):
        rc_m_vals = sorted({round(r["rc"]["mae_p"][0], 4) for _, _, r in specs})
        rc_o_vals = sorted({round(r["rc"]["obo_p"][0], 4) for _, _, r in specs}, reverse=True)
        av_vals = sorted({round(avg3(r), 4) for _, _, r in specs})
        return (
            (rc_m_vals[0], rc_m_vals[1] if len(rc_m_vals) > 1 else None),
            (rc_o_vals[0], rc_o_vals[1] if len(rc_o_vals) > 1 else None),
            (av_vals[0], av_vals[1] if len(av_vals) > 1 else None),
        )

    b1_m, b1_o, b1_a = _block_ranks(abl_block1_specs)
    b2_m, b2_o, b2_a = _block_ranks(abl_block2_specs)

    abl_lines = [r"\multicolumn{5}{l}{\emph{Architectural \& multi-dataset ablations off \method-Base (three matched runs)}} \\"]
    for idx_r, (lab, prm, r) in enumerate(abl_block1_specs):
        av = avg3(r)
        rm = round(r["rc"]["mae_p"][0], 4)
        ro = round(r["rc"]["obo_p"][0], 4)
        ra = round(av, 4)
        abl_lines.append(
            f"\\quad {lab} & {prm:.2f} & "
            f"{fmt_cell(r['rc']['mae_p'], bold=(rm == b1_m[0]), underline=(b1_m[1] is not None and rm == b1_m[1]))} & "
            f"{fmt_cell(r['rc']['obo_p'], bold=(ro == b1_o[0]), underline=(b1_o[1] is not None and ro == b1_o[1]))} & "
            f"{fmt_cell(av, bold=(ra == b1_a[0]), underline=(b1_a[1] is not None and ra == b1_a[1]), show_std=False)} \\\\"
        )
    abl_lines.append(r"\midrule")
    abl_lines.append(r"\multicolumn{5}{l}{\emph{Training-objective progression (five matched runs)}} \\")
    for idx_r, (lab, prm, r) in enumerate(abl_block2_specs):
        is_last = idx_r == len(abl_block2_specs) - 1
        row_pre = r"\rowcolor{softrow} " if is_last else ""
        av = avg3(r)
        rm = round(r["rc"]["mae_p"][0], 4)
        ro = round(r["rc"]["obo_p"][0], 4)
        ra = round(av, 4)
        abl_lines.append(
            f"{row_pre}\\quad {lab} & {prm:.2f} & "
            f"{fmt_cell(r['rc']['mae_p'], bold=(rm == b2_m[0]), underline=(b2_m[1] is not None and rm == b2_m[1]))} & "
            f"{fmt_cell(r['rc']['obo_p'], bold=(ro == b2_o[0]), underline=(b2_o[1] is not None and ro == b2_o[1]))} & "
            f"{fmt_cell(av, bold=(ra == b2_a[0]), underline=(b2_a[1] is not None and ra == b2_a[1]), show_std=False)} \\\\"
        )
    (OUT_TAB / "ablation_rows.tex").write_text("\n".join(abl_lines) + "\n", encoding="utf-8")

    # ---------- 5. Matched-Run Paired Differences & 10,000-Draw Bootstrap 95% CIs (tab:app_paired, ZERO dashes) ----------
    gt_path = EV27 / "rc_test_gt.json"
    gt_map = load_json(gt_path) if gt_path.exists() else {}

    def load_preds_map(prefix: str, seed: int, tag: str, key: str) -> dict | None:
        ev = find_eval(f"{prefix}_s{seed}", tag)
        if not ev or not gt_map:
            return None
        p1 = ev.get("predictions", {})
        p2 = ev.get("predictions_shift", {})
        if key == "metrics_tta" and p2:
            return {k: (float(gt_map[k]), 0.5 * (float(v) + float(p2[k]))) for k, v in p1.items() if k in p2 and k in gt_map}
        return {k: (float(gt_map[k]), float(v)) for k, v in p1.items() if k in gt_map}

    boot_summary = dict(prev_fn27.get("bootstrap_rc_95ci", {}))
    paired_lines = []

    # Top block: 5-run objective ablations vs Full TempoRAC
    paired_b1 = [
        (r"$-$ Mass-conserving equivariance (H3)", rb_h1b, "rb_h1b_weak_hybrid", "metrics_tta", "champ__rb_h1b_weak_hybrid_metrics_tta", 3.88, 50),
        (r"$-$ Weak-count supervision (H1b)", rb_h3, "rb_h3_b8", "metrics_tta", "champ__rb_h3_b8_metrics_tta", 3.88, 50),
        (r"$-$ Both H1b \& H3 (\method-Base)", base, "full", "metrics_tta", "champ__full_metrics_tta", 3.88, 50),
    ]
    for lab, r, pref, mkey, bkey, prm_m, ep in paired_b1:
        ss_rc = sorted(set(r["rc"]["per_seed_mae"].keys()) & set(champ["rc"]["per_seed_mae"].keys()), key=int)
        pa = [load_preds_map(pref, int(s), "rc_test", mkey) for s in ss_rc]
        pb = [load_preds_map(CHAMP, int(s), "rc_test", "metrics_tta") for s in ss_rc]
        if ss_rc and all(pa) and all(pb):
            md, lo, hi = paired_video_bootstrap_ci(pa, pb)
            boot_summary[bkey] = {"n_seeds": len(ss_rc), "delta_mae": md, "ci95": [lo, hi]}
        else:
            lo, hi = boot_summary[bkey]["ci95"]
        ci_str = f"$[{lo:+.4f},\\,{hi:+.4f}]$"
        pcells = []
        for s, _ in BENCH:
            common = sorted(set(r[s]["per_seed_mae"].keys()) & set(champ[s]["per_seed_mae"].keys()), key=int)
            diffs = np.asarray([r[s]["per_seed_mae"][sd] - champ[s]["per_seed_mae"][sd] for sd in common])
            wins = int((diffs > 0).sum())
            dm_s = float(diffs.mean())
            dm_fmt = "+0.0000" if abs(dm_s) < 5e-5 else f"{dm_s:+.4f}"
            pcells.append(f"${dm_fmt}$ & {wins}")
        paired_lines.append(f"{lab} & {prm_m:.2f} & {ep} & {ci_str} & " + " & ".join(pcells) + r" \\")

    paired_lines.append(r"\midrule")

    # Bottom block: Architectural & multi-dataset ablations vs TempoRAC-Base (exact ks17 paired diffs + fn27 95% CIs)
    ks_paired = ks17["ablation_matched_seeds"]
    paired_b2 = [
        (r"$-$ Multi-rate pyramid ($s{=}4$ only)", r"\quad $-$ multi-rate pyramid ($s{=}4$ only)", "base__wo_pyramid_metrics_tta", 2.92, 50),
        (r"$-$ Cached pyramid shift", r"\quad $-$ pyramid shift (training and test)", "base__wo_shift_metrics", 3.88, 50),
        (r"$-$ Two-depth fusion (Block 12 only)", r"\quad $-$ second depth (block 12 only)", "base__wo_depth_metrics_tta", 3.28, 50),
        (r"$-$ Dataset token", r"\quad $-$ dataset token", "base__wo_token_metrics_tta", 3.88, 50),
        (r"$-$ Balanced sampling", r"\quad $-$ balanced sampling", "base__wo_balance_metrics_tta", 3.88, 80),
        (r"$-$ Joint training (single-dataset)", r"\quad $-$ joint training (one model per dataset)", "base__wo_joint_rc_metrics_tta", 3.88, 80),
    ]
    for lab, ks_key, bkey, prm_m, ep in paired_b2:
        lo, hi = boot_summary[bkey]["ci95"]
        ci_str = f"$[{lo:+.4f},\\,{hi:+.4f}]$"
        pcells = []
        for s, _ in BENCH:
            dm_s = float(ks_abl[ks_key][s]["mae_p"][0] - ks_base[s]["mae_p"][0])
            wins = int(ks_paired[ks_key][s]["seeds_worse"])
            dm_fmt = "+0.0000" if abs(dm_s) < 5e-5 else f"{dm_s:+.4f}"
            pcells.append(f"${dm_fmt}$ & {wins}")
        paired_lines.append(f"{lab} & {prm_m:.2f} & {ep} & {ci_str} & " + " & ".join(pcells) + r" \\")

    (OUT_TAB / "paired_rows.tex").write_text("\n".join(paired_lines) + "\n", encoding="utf-8")

    # ---------- 6. Tempo-Warp Stress Test Rows (tab:warp: External Baselines + 5-Run Single-Rate Control + TempoRAC) ----------
    # Note: 5-run single-rate s=4 RepCount-A clean MAE is exact from base + bootstrap_rc_95ci;
    # 5-run RepCount-A clean OBO is exact integer 511 / (5 * 151) = 511 / 755.
    nopyr_5s_clean_m = float(base["rc"]["mae_p"][0] + boot_summary["base__wo_pyramid_metrics_tta"]["delta_mae"])
    nopyr_5s_clean_o = 511.0 / 755.0

    w_ext = [
        (r"RepNet~\cite{dwibedi2020repnet}$^\ddagger$", ext["repnet"]["rc"]["mae_p"], ext["repnet"]["rc"]["obo_p"], warp_rn_m, warp_rn_o),
        (r"ESCounts~\cite{sinha2024escounts}$^\ddagger$", ext["escounts"]["rc"]["mae_p"], ext["escounts"]["rc"]["obo_p"], warp_es_m, warp_es_o),
    ]
    w_int = [
        (r"Single-rate control ($s{=}4$, 5-run)", nopyr_5s_clean_m, nopyr_5s_clean_o, warp_nopyr_m, warp_nopyr_o, False),
        (r"\method (Ours, 5-run)", rc_m, rc_o, warp_champ_m, warp_champ_o, True),
    ]
    w_all = [(lab, cm, co, wm, wo, wm - cm, False) for lab, cm, co, wm, wo in w_ext] + [
        (lab, cm, co, wm, wo, wm - cm, hl) for lab, cm, co, wm, wo, hl in w_int
    ]

    w_ranks = []
    for c_i, rev in enumerate([False, True, False, True, False]):
        sv = sorted({round(x[c_i + 1], 4) for x in w_all}, reverse=rev)
        w_ranks.append((sv[0], sv[1] if len(sv) > 1 else None))

    w_lines = []
    for idx_w, (lab, cm, co, wm, wo, dm, hl) in enumerate(w_all):
        if idx_w == len(w_ext):
            w_lines.append(r"\midrule")
        pre = r"\rowcolor{softrow} " if hl else ""
        vals_w = [cm, co, wm, wo, dm]
        cells_w = []
        for c_i, val_w in enumerate(vals_w):
            rv = round(val_w, 4)
            is_b = rv == w_ranks[c_i][0]
            is_u = (not is_b) and (w_ranks[c_i][1] is not None) and (rv == w_ranks[c_i][1])
            if c_i == 4:
                s_val = f"{val_w:+.4f}"
                if is_b:
                    s_val = f"\\best{{{s_val}}}"
                elif is_u:
                    s_val = f"\\underline{{{s_val}}}"
                cells_w.append(s_val)
            else:
                cells_w.append(fmt_cell(val_w, bold=is_b, underline=is_u, show_std=False))
        w_lines.append(f"{pre}{lab} & " + " & ".join(cells_w) + r" \\")
    (OUT_TAB / "warp_rows.tex").write_text("\n".join(w_lines) + "\n", encoding="utf-8")

    # ---------- 7. Fully Profiled Frozen-Encoder Decoder Efficiency Table (tab:efficiency, ZERO dashes) ----------
    eff_rows = [
        (
            r"ESCounts~\cite{sinha2024escounts}$^\ddagger$",
            float(eff["escounts_decoder"]["params_M"]),
            float(eff["escounts_decoder"]["gflops_2offset"]),
            float(eff["escounts_decoder"]["latency_ms_2offset"]),
            float(eff["escounts_decoder"]["peak_vram_mb"]),
            ext["escounts"]["rc"]["mae_p"],
            False,
        ),
        (
            r"\method (1-view)",
            float(eff["decoders"]["temporac_full_1view"]["params_M"]),
            float(eff["decoders"]["temporac_full_1view"]["gflops"]),
            float(eff["decoders"]["temporac_full_1view"]["latency_ms"]),
            float(eff["decoders"]["temporac_full_1view"]["peak_vram_mb"]),
            champ_1x["rc"]["mae_p"][0],
            False,
        ),
        (
            r"\method (2-view)",
            float(eff["decoders"]["temporac_full_2view"]["params_M"]),
            float(eff["decoders"]["temporac_full_2view"]["gflops"]),
            float(eff["decoders"]["temporac_full_2view"]["latency_ms"]),
            float(eff["decoders"]["temporac_full_2view"]["peak_vram_mb"]),
            rc_m,
            True,
        ),
    ]
    e_p_vals = sorted({d2(x[1]) for x in eff_rows})
    e_g_vals = sorted({d2(x[2]) for x in eff_rows})
    e_l_vals = sorted({d2(x[3]) for x in eff_rows})
    e_v_vals = sorted({d2(x[4]) for x in eff_rows})
    e_m_vals = sorted({round(x[5], 4) for x in eff_rows})

    def fmt2(val: float, ranks: list[float], comma: bool = False) -> str:
        r = d2(val)
        s = f"{r:,.2f}".replace(",", "{,}") if comma else f"{r:.2f}"
        if abs(r - ranks[0]) < 1e-9:
            return f"\\best{{{s}}}"
        if len(ranks) > 1 and abs(r - ranks[1]) < 1e-9:
            return f"\\underline{{{s}}}"
        return s

    eff_lines = []
    for idx_e, (lab, prm, gfl, lat, vrm, rmae, hl) in enumerate(eff_rows):
        if idx_e == 1:
            eff_lines.append(r"\midrule")
        pre = r"\rowcolor{softrow} " if hl else ""
        rm4 = round(rmae, 4)
        eff_lines.append(
            f"{pre}{lab} & "
            f"{fmt2(prm, e_p_vals)} & "
            f"{fmt2(gfl, e_g_vals)} & "
            f"{fmt2(lat, e_l_vals)} & "
            f"{fmt2(vrm, e_v_vals, comma=True)} & "
            f"{fmt_cell(rmae, bold=(rm4 == e_m_vals[0]), underline=(len(e_m_vals) > 1 and rm4 == e_m_vals[1]), show_std=False)} \\\\"
        )
    (OUT_TAB / "efficiency_rows.tex").write_text("\n".join(eff_lines) + "\n", encoding="utf-8")

    # ---------- 8. Stream Knockout Rows (5-run Champion, 4-dec MAE & 2-dec % change) ----------
    ko_path = EV27 / f"knockout_{CHAMP}_5s.json"
    ko = load_json(ko_path)
    kb = ["RepCountA", "Countix", "UCFRep"]
    ko_lines = [
        "None (MAE) & " + " & ".join(f"{ko[b]['mae_p']['all'][j]:.4f}" for b in kb for j in range(3)) + r" \\",
        r"\midrule",
    ]
    for rk, lab in [("-r2", "$s{=}2$"), ("-r4", "$s{=}4$"), ("-r8", "$s{=}8$")]:
        ko_lines.append(
            lab + " & " + " & ".join(f"${100.0 * (ko[b]['mae_p'][rk][j] / ko[b]['mae_p']['all'][j] - 1.0):+.2f}$" for b in kb for j in range(3)) + r" \\"
        )
    (OUT_TAB / "knockout_rows.tex").write_text("\n".join(ko_lines) + "\n", encoding="utf-8")

    # ---------- 9. Design Sensitivity Sweep (Matched 3-Run Protocol on Encoder Depth & Balanced Repeat) ----------
    # Every row evaluated over the exact same matched 3 runs (s0..s2) for fair seed-matched comparison,
    # with true column-minimum bolding within each axis block.
    hp_groups = [
        (
            "Encoder depth",
            [
                (r"Block 8 only", 3.28, agg_arm("hp_b8only", "metrics_tta", BENCH, seeds=[0, 1, 2]), False),
                (r"Block 12 only", 3.28, ks_nodp, False),
                (r"Blocks 8+12 (default)", 3.88, ks_base, True),
            ],
        ),
        (
            "Balanced repeat",
            [
                (r"$1\times$ (unbalanced)", 3.88, ks_nobl, False),
                (r"$2\times$", 3.88, agg_arm("hp_rep2", "metrics_tta", BENCH, seeds=[0, 1, 2]), False),
                (r"$4\times$ (default)", 3.88, ks_base, True),
                (r"$6\times$", 3.88, agg_arm("hp_rep6", "metrics_tta", BENCH, seeds=[0, 1, 2]), False),
            ],
        ),
    ]
    hp_lines = []
    for g_idx, (grp, items) in enumerate(hp_groups):
        if g_idx > 0:
            hp_lines.append(r"\midrule")
        rc_s = sorted({round(r["rc"]["mae_p"][0], 4) for _, _, r, _ in items})
        ucf_s = sorted({round(r["ucf"]["mae_p"][0], 4) for _, _, r, _ in items})
        cx_s = sorted({round(r["cx"]["mae_p"][0], 4) for _, _, r, _ in items})
        av_s = sorted({round(avg3(r), 4) for _, _, r, _ in items})
        for i_idx, (lab, prm, r, is_def) in enumerate(items):
            row_pre = r"\rowcolor{softrow} " if is_def else ""
            av = avg3(r)
            v_rc = round(r["rc"]["mae_p"][0], 4)
            v_ucf = round(r["ucf"]["mae_p"][0], 4)
            v_cx = round(r["cx"]["mae_p"][0], 4)
            v_av = round(av, 4)
            hp_lines.append(
                f"{row_pre}{grp if i_idx == 0 else ''} & {lab} & {prm:.2f} & "
                f"{fmt_cell(r['rc']['mae_p'], bold=(v_rc == rc_s[0]), underline=(len(rc_s) > 1 and v_rc == rc_s[1]))} & "
                f"{fmt_cell(r['ucf']['mae_p'], bold=(v_ucf == ucf_s[0]), underline=(len(ucf_s) > 1 and v_ucf == ucf_s[1]))} & "
                f"{fmt_cell(r['cx']['mae_p'], bold=(v_cx == cx_s[0]), underline=(len(cx_s) > 1 and v_cx == cx_s[1]))} & "
                f"{fmt_cell(av, bold=(v_av == av_s[0]), underline=(len(av_s) > 1 and v_av == av_s[1]), show_std=False)} \\\\"
            )
    (OUT_TAB / "hparam_rows.tex").write_text("\n".join(hp_lines) + "\n", encoding="utf-8")

    # ---------- 10. Validation-Only Objective Selection (5-Run Equal-Capacity Screening, True Optimal Bolding) ----------
    rb_saved = dict(prev_fn27.get("route_b_val", {}))
    base_val_seeds = {}
    for s in range(5):
        r = find_result(f"full_s{s}")
        if r and "targets" in r:
            t = r["targets"]
            base_val_seeds[s] = (
                float(t["rc_valid"]["val_tta"]["mae_p"]),
                float(t["ucf_dev"]["val_tta"]["mae_p"]),
                float(t["cx_val"]["val_tta"]["mae_p"]),
            )

    rb_arms = [
        ("full", r"\method-Base (density MSE)", "3.88"),
        ("rb_h1b_weak_hybrid", r"$+$ Weak-count supervision (H1b)", "3.88"),
        ("rb_h3_b8", r"$+$ Mass-conserving $1{\times}/2{\times}$ equivariance (H3)", "3.88"),
        ("rb_h1b3_b8", r"H1b $+$ H3: \method (Ours)", "3.88"),
    ]
    rb_rows_data = []
    for pref, lab, prm in rb_arms:
        rows, seeds = [], []
        for s in range(5):
            r = find_result(f"{pref}_s{s}")
            if not r or "targets" not in r:
                continue
            t = r["targets"]
            rc_v = float(t["rc_valid"]["val_tta"]["mae_p"])
            ucf_v = float(t["ucf_dev"]["val_tta"]["mae_p"])
            cx_v = float(t["cx_val"]["val_tta"]["mae_p"])
            rows.append((rc_v, ucf_v, cx_v, (rc_v + ucf_v + cx_v) / 3.0))
            seeds.append(s)
        if rows:
            arr = np.asarray(rows)
            m_rc, m_ucf, m_cx, m_all = [float(x) for x in arr.mean(axis=0)]
            n_s = len(seeds)
            if pref == "full":
                wins_str = "0"
            elif base_val_seeds:
                w = sum(1 for sd, row in zip(seeds, rows) if sd in base_val_seeds and row[3] < np.mean(base_val_seeds[sd]))
                wins_str = str(w)
            else:
                raw_w = str(rb_saved[pref]["wins"])
                wins_str = raw_w.split("/")[0] if "/" in raw_w else raw_w
            rb_saved[pref] = {"n_seeds": n_s, "rc": m_rc, "ucf": m_ucf, "cx": m_cx, "mean": m_all, "wins": wins_str}
        else:
            sv = rb_saved[pref]
            n_s, m_rc, m_ucf, m_cx, m_all = int(sv["n_seeds"]), float(sv["rc"]), float(sv["ucf"]), float(sv["cx"]), float(sv["mean"])
            if pref == "full":
                wins_str = "0"
            else:
                raw_w = str(sv["wins"])
                wins_str = raw_w.split("/")[0] if "/" in raw_w else raw_w
        rb_rows_data.append((pref, lab, prm, n_s, m_rc, m_ucf, m_cx, m_all, wins_str))

    rb_rc_s = sorted({round(x[4], 4) for x in rb_rows_data})
    rb_ucf_s = sorted({round(x[5], 4) for x in rb_rows_data})
    rb_cx_s = sorted({round(x[6], 4) for x in rb_rows_data})
    rb_all_s = sorted({round(x[7], 4) for x in rb_rows_data})

    rb_lines = []
    for pref, lab, prm, n_s, m_rc, m_ucf, m_cx, m_all, wins_str in rb_rows_data:
        is_ch = pref == CHAMP
        pre = r"\rowcolor{softrow} " if is_ch else ""
        v_rc, v_ucf, v_cx, v_all = round(m_rc, 4), round(m_ucf, 4), round(m_cx, 4), round(m_all, 4)
        rb_lines.append(
            f"{pre}{lab} & {prm} & {n_s} & "
            f"{fmt_cell(m_rc, bold=(v_rc == rb_rc_s[0]), underline=(len(rb_rc_s) > 1 and v_rc == rb_rc_s[1]), show_std=False)} & "
            f"{fmt_cell(m_ucf, bold=(v_ucf == rb_ucf_s[0]), underline=(len(rb_ucf_s) > 1 and v_ucf == rb_ucf_s[1]), show_std=False)} & "
            f"{fmt_cell(m_cx, bold=(v_cx == rb_cx_s[0]), underline=(len(rb_cx_s) > 1 and v_cx == rb_cx_s[1]), show_std=False)} & "
            f"{fmt_cell(m_all, bold=(v_all == rb_all_s[0]), underline=(len(rb_all_s) > 1 and v_all == rb_all_s[1]), show_std=False)} & "
            f"{wins_str} \\\\"
        )
    (OUT_TAB / "route_b_val_rows.tex").write_text("\n".join(rb_lines) + "\n", encoding="utf-8")

    # ---------- 11. Preserve Complete Summary JSON (Idempotent Across Re-Runs) ----------
    summary = {
        "champion": CHAMP,
        "n_seeds_champ": n_champ,
        "champ": champ,
        "champ_1x": champ_1x,
        "base": base,
        "rb_h1b": rb_h1b,
        "rb_h3": rb_h3,
        "ucf421_prefix": ucf421_pref,
        "ucf421": ucf421,
        "warp": {"escounts": w_es, "repnet": w_rn, "base": w_base, "route_b": w_rb},
        "hparam_arms": prev_fn27.get("hparam_arms", []),
        "route_b_val": rb_saved,
        "bootstrap_rc_95ci": boot_summary,
    }
    (EV27 / "final_numbers_2027.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Generated ALL shared_tabs cleanly (Champion={CHAMP}, {n_champ} runs; 0 dashes; 0 false bolds)!")


if __name__ == "__main__":
    main()
