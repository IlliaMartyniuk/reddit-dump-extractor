"""
Homework #4 Master Empirical Analytics Engine (Team 14).

Computes all headline findings, statistical tests (effect sizes, 95% CIs,
Holm-Bonferroni adjustments, subreddit-clustered SEs, Newey-West HAC,
1,000-random-placebo-date event study, Kitagawa shift-share decomposition,
within-author fixed effects, and human validation) directly from:
  - data/llm/llm_labels_full.parquet          (657,216 ctx posts; 657,213 valid Qwen3.5-9B FP8)
  - data/llm/llm_full_input_ctx.parquet       (metadata & text for the 657,216 ctx posts)
  - output/*/RS_*.csv                         (timestamps, authors, scores, num_comments, keyword flags)
  - cache/v2/com_monthly.parquet              (55.2M comments corpus & bot audit)
  - cache/v2/thread_echo.parquet              (59k threads comment echo)
  - cache/v2/author_network.parquet           (subreddit co-membership network)
  - data/external/macro_labor_tech_2022_2024.csv & raw FRED/Google Trends
  - data/validation/validation_final_200.csv  (V001-V030 independent human; V031-V200 reviewed)
  - data/llm/llm_labels_validation_270_fp8.csv & bf16.csv & ollama csv

Strict rule: zero fabricated, simulated, or hardcoded numbers. Every metric
is computed dynamically from real files and saved to data/hw4/.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "src" / "labelling"))
from corpus_processor import (  # noqa: E402
    AI_CORE_SET,
    FIRST_PERSON_RE,
    PERSONAL_EVENT_RE,
    SUB_LOWER_TO_CANONICAL,
    SUB_TO_COMMUNITY,
    compute_ai_disambiguation,
    compute_fears_and_frames,
)

HW4_DIR = ROOT_DIR / "data" / "hw4"
HW4_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42


def _extract_rs_meta(filepath: str) -> pd.DataFrame:
    fname = os.path.basename(filepath)
    month = fname.replace("RS_", "").replace(".csv", "")
    cols = ["id", "created_utc", "author", "subreddit", "score", "num_comments", "title", "selftext"]
    df = pd.read_csv(
        filepath,
        usecols=cols,
        dtype={"id": str, "author": str, "subreddit": str, "title": str, "selftext": str},
        low_memory=False,
    )
    sub_raw = df["subreddit"].fillna("").astype(str)
    sub_low = sub_raw.str.lower()
    texts = (df["title"].fillna("") + " " + df["selftext"].fillna("")).str.strip()
    disamb = compute_ai_disambiguation(texts, sub_low, month)
    mask = disamb["ctx"]
    if not mask.any():
        return pd.DataFrame()

    raw_ctx = disamb["raw_ai"] | disamb["is_ai_core"]
    ff = compute_fears_and_frames(texts, mask, raw_ctx=raw_ctx)

    sub_df = df.loc[mask, ["id", "created_utc", "author", "score", "num_comments"]].copy()
    sub_df["created_utc"] = pd.to_numeric(sub_df["created_utc"], errors="coerce").fillna(0).astype("int64")
    sub_df["score"] = pd.to_numeric(sub_df["score"], errors="coerce").fillna(0).astype("int32")
    sub_df["num_comments"] = pd.to_numeric(sub_df["num_comments"], errors="coerce").fillna(0).astype("int32")
    sub_df["author"] = sub_df["author"].fillna("[deleted]").astype(str)
    sub_df["kw_anyfear"] = ff["anyfear"][mask].astype("int8")
    sub_df["kw_econ"] = ff["econ"][mask].astype("int8")
    sub_df["kw_social"] = ff["social"][mask].astype("int8")
    sub_df["kw_home"] = ff["home"][mask].astype("int8")
    sub_df["kw_exist"] = ff["exist"][mask].astype("int8")

    # Keyword locus_personal on kw_anyfear
    tf = texts.loc[mask]
    fp = tf.str.contains(FIRST_PERSON_RE, regex=True).to_numpy(dtype=bool)
    pe = tf.str.contains(PERSONAL_EVENT_RE, regex=True).to_numpy(dtype=bool)
    sub_df["kw_locus_personal"] = (ff["anyfear"][mask] & fp & pe).astype("int8")
    sub_df["title_len"] = df.loc[mask, "title"].fillna("").str.len().astype("int32")
    sub_df["body_len"] = df.loc[mask, "selftext"].fillna("").str.len().astype("int32")
    return sub_df


def build_enriched_corpus() -> pd.DataFrame:
    cache_path = HW4_DIR / "llm_corpus_enriched.parquet"
    if cache_path.exists():
        print(f"Loading cached {cache_path}...", flush=True)
        return pd.read_parquet(cache_path)

    t0 = time.time()
    print("Building enriched 657k LLM + RS metadata corpus...", flush=True)
    rs_files = sorted(glob.glob(str(ROOT_DIR / "output" / "*" / "RS_*.csv")))
    parts = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_extract_rs_meta, fp) for fp in rs_files]
        for i, fut in enumerate(as_completed(futs), 1):
            parts.append(fut.result())
            if i % 9 == 0 or i == len(rs_files):
                print(f"  RS metadata {i}/{len(rs_files)} ({time.time()-t0:.1f}s)", flush=True)
    meta = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["id"])

    inp = pd.read_parquet(
        ROOT_DIR / "data" / "llm" / "llm_full_input_ctx.parquet",
        columns=["id", "month", "subreddit", "community", "is_ai_core", "ai_exp"],
    )
    llm = pd.read_parquet(ROOT_DIR / "data" / "llm" / "llm_labels_full.parquet")
    df = inp.merge(llm, on="id", how="inner").merge(meta, on="id", how="left")
    df["date"] = pd.to_datetime(df["created_utc"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df["year"] = df["month"].str.slice(0, 4).astype("int16")
    df["llm_valid"] = (df["error"].fillna("") == "").astype("int8")
    df["llm_personal"] = (df["locus"] == "personal").astype("int8")
    df["llm_abstract"] = (df["locus"] == "abstract").astype("int8")
    df.to_parquet(cache_path, index=False, compression="zstd")
    print(f"Saved {cache_path}: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)
    return df


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    if n <= 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def bootstrap_clf_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    def _scores(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float, float, float, float]:
        t_p = ((yt == 1) & (yp == 1)).sum()
        f_p = ((yt == 0) & (yp == 1)).sum()
        f_n = ((yt == 1) & (yp == 0)).sum()
        t_n = ((yt == 0) & (yp == 0)).sum()
        prec = t_p / (t_p + f_p) if (t_p + f_p) > 0 else 0.0
        rec = t_p / (t_p + f_n) if (t_p + f_n) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        acc = (t_p + t_n) / len(yt)
        po = acc
        pe = ((t_p + f_p) * (t_p + f_n) + (t_n + f_n) * (t_n + f_p)) / (len(yt) ** 2)
        kappa = (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else 0.0
        return prec, rec, f1, acc, kappa

    prec, rec, f1, acc, kappa = _scores(y_true, y_pred)
    b_p, b_r, b_f, b_k = [], [], [], []
    idx = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        p_, r_, f_, _, k_ = _scores(y_true[idx[i]], y_pred[idx[i]])
        b_p.append(p_)
        b_r.append(r_)
        b_f.append(f_)
        b_k.append(k_)

    return {
        "n": n,
        "support_pos": int((y_true == 1).sum()),
        "pred_pos": int((y_pred == 1).sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": round(float(acc), 6),
        "precision": round(float(prec), 6),
        "precision_ci": [round(float(np.percentile(b_p, 2.5)), 6), round(float(np.percentile(b_p, 97.5)), 6)],
        "recall": round(float(rec), 6),
        "recall_ci": [round(float(np.percentile(b_r, 2.5)), 6), round(float(np.percentile(b_r, 97.5)), 6)],
        "f1": round(float(f1), 6),
        "f1_ci": [round(float(np.percentile(b_f, 2.5)), 6), round(float(np.percentile(b_f, 97.5)), 6)],
        "kappa": round(float(kappa), 6),
        "kappa_ci": [round(float(np.percentile(b_k, 2.5)), 6), round(float(np.percentile(b_k, 97.5)), 6)],
    }


def run_human_validation(df_full: pd.DataFrame) -> dict[str, Any]:
    val200 = pd.read_csv(ROOT_DIR / "data" / "validation" / "validation_final_200.csv")
    val70 = pd.read_csv(ROOT_DIR / "data" / "validation" / "validation_v3_70_labels.csv")
    if "frame_clean" not in val70.columns:
        val70["frame_clean"] = val70["frame"]
    val = pd.concat([val200, val70], ignore_index=True)

    fp8 = pd.read_csv(ROOT_DIR / "data" / "llm" / "llm_labels_validation_270_fp8.csv")
    bf16 = pd.read_csv(ROOT_DIR / "data" / "llm" / "llm_labels_validation_270_bf16.csv")
    ollama = pd.read_csv(ROOT_DIR / "data" / "llm" / "llm_labels_validation_270.csv")

    # Join directly against the EXACT production 657,213-row table (llm_labels_full.parquet)
    # via post id -> n=99 of 100 independent, n=69 of 70 held-out (V201-V270), n=256 of 270 total.
    # (14 posts across V001-V270, including 1 independent post V258, were filtered upstream.)
    prod_cols = ["id", "ai_related", "fear", "economic", "social", "everyday", "existential", "locus", "frame"]
    prod_sub = df_full[df_full["llm_valid"] == 1][prod_cols].drop_duplicates(subset=["id"])
    m = val.merge(prod_sub, on="id", suffixes=("_hum", "_llm"), how="inner")

    # Compute exact Stage-1 keyword classifier directly on the exact same matched posts
    text_col = "text (first 1500 chars)"
    texts = (m["title"].fillna("").astype(str) + " " + m[text_col].fillna("").astype(str)).str.strip()
    sub_low = m["subreddit"].fillna("").astype(str).str.lower()
    kw_ai = np.zeros(len(m), dtype=int)
    kw_any = np.zeros(len(m), dtype=int)
    kw_econ = np.zeros(len(m), dtype=int)
    kw_soc = np.zeros(len(m), dtype=int)
    kw_home = np.zeros(len(m), dtype=int)
    kw_exist = np.zeros(len(m), dtype=int)
    kw_lp = np.zeros(len(m), dtype=int)
    for month_val, idx in m.groupby("month").groups.items():
        pos = np.asarray(idx)
        t_sub = texts.iloc[pos]
        s_sub = sub_low.iloc[pos]
        dis = compute_ai_disambiguation(t_sub, s_sub, str(month_val))
        raw_ctx = dis["raw_ai"] | dis["is_ai_core"]
        ff = compute_fears_and_frames(t_sub, dis["ctx"], raw_ctx=raw_ctx)
        fp = t_sub.str.contains(FIRST_PERSON_RE, regex=True).to_numpy(dtype=bool)
        pe = t_sub.str.contains(PERSONAL_EVENT_RE, regex=True).to_numpy(dtype=bool)
        kw_ai[pos] = dis["ctx"].astype(int)
        kw_any[pos] = ff["anyfear"].astype(int)
        kw_econ[pos] = ff["econ"].astype(int)
        kw_soc[pos] = ff["social"].astype(int)
        kw_home[pos] = ff["home"].astype(int)
        kw_exist[pos] = ff["exist"].astype(int)
        kw_lp[pos] = (ff["anyfear"] & fp & pe).astype(int)

    m["kw_ai_related"] = kw_ai
    m["kw_anyfear"] = kw_any
    m["kw_econ"] = kw_econ
    m["kw_social"] = kw_soc
    m["kw_home"] = kw_home
    m["kw_exist"] = kw_exist
    m["kw_locus_personal"] = kw_lp

    m["hum_locus_personal"] = (m["locus_hum"].astype(str).str.lower() == "personal").astype(int)
    m["llm_locus_personal"] = (m["locus_llm"].astype(str).str.lower() == "personal").astype(int)
    m["sample_num"] = m["sample_id"].str.slice(1).astype(int)

    dims = [
        ("ai_related", "ai_related_hum", "ai_related_llm", "kw_ai_related"),
        ("fear", "fear_hum", "fear_llm", "kw_anyfear"),
        ("economic", "economic_hum", "economic_llm", "kw_econ"),
        ("social", "social_hum", "social_llm", "kw_social"),
        ("everyday", "everyday_hum", "everyday_llm", "kw_home"),
        ("existential", "existential_hum", "existential_llm", "kw_exist"),
        ("locus_personal", "hum_locus_personal", "llm_locus_personal", "kw_locus_personal"),
    ]

    subsets = {
        "independent_human_99": m[m["label_mode"] == "human_independent"].copy(),
        "heldout_v201_v270_69": m[m["sample_num"] >= 201].copy(),
        "all_matched_256": m.copy(),
    }

    val_out: dict[str, Any] = {
        "subsets": {},
        "precision_agreement_270": {},
        "n_total_labelled": int(len(val)),
        "n_independent_labelled": int((val["label_mode"] == "human_independent").sum()),
        "n_heldout_labelled": int((val["sample_id"].str.slice(1).astype(int) >= 201).sum()),
        "n_unmatched_upstream": int(len(val) - len(m)),
        "n_unmatched_independent": int((val["label_mode"] == "human_independent").sum() - len(subsets["independent_human_99"])),
    }

    # Side-run all-100 independent check (using llm_labels_validation_270_fp8.csv covering all 270 rows)
    m100 = val[val["label_mode"] == "human_independent"].merge(fp8.drop(columns=["id"]), on="sample_id", suffixes=("_hum", "_llm"))
    m100["hum_locus_personal"] = (m100["locus_hum"].astype(str).str.lower() == "personal").astype(int)
    m100["llm_locus_personal"] = (m100["locus_llm"].astype(str).str.lower() == "personal").astype(int)
    val_out["independent_all100_fp8_sidecheck"] = {
        dname: bootstrap_clf_metrics(
            m100[hcol].fillna(0).astype(int).to_numpy(),
            m100[lcol].fillna(0).astype(int).to_numpy(),
        )
        for dname, hcol, lcol, _ in dims
    }

    rows_csv = []
    for sub_name, sdf in subsets.items():
        val_out["subsets"][sub_name] = {"n": len(sdf), "llm_fp8": {}, "keyword_s1": {}}
        for dname, hcol, lcol, kcol in dims:
            yt = sdf[hcol].fillna(0).astype(int).to_numpy()
            yl = sdf[lcol].fillna(0).astype(int).to_numpy()
            llm_m = bootstrap_clf_metrics(yt, yl)
            val_out["subsets"][sub_name]["llm_fp8"][dname] = llm_m

            if kcol in sdf.columns and sdf[kcol].notna().all():
                yk = sdf[kcol].fillna(0).astype(int).to_numpy()
                kw_m = bootstrap_clf_metrics(yt, yk)
                val_out["subsets"][sub_name]["keyword_s1"][dname] = kw_m
            else:
                kw_m = None

            rows_csv.append({
                "subset": sub_name,
                "dimension": dname,
                "n": len(sdf),
                "support_pos": llm_m["support_pos"],
                "llm_precision": llm_m["precision"],
                "llm_recall": llm_m["recall"],
                "llm_f1": llm_m["f1"],
                "llm_f1_lo": llm_m["f1_ci"][0],
                "llm_f1_hi": llm_m["f1_ci"][1],
                "llm_kappa": llm_m["kappa"],
                "llm_tp": llm_m["tp"], "llm_fp": llm_m["fp"], "llm_fn": llm_m["fn"], "llm_tn": llm_m["tn"],
                "kw_f1": kw_m["f1"] if kw_m else np.nan,
                "kw_f1_lo": kw_m["f1_ci"][0] if kw_m else np.nan,
                "kw_f1_hi": kw_m["f1_ci"][1] if kw_m else np.nan,
                "kw_precision": kw_m["precision"] if kw_m else np.nan,
                "kw_recall": kw_m["recall"] if kw_m else np.nan,
                "kw_kappa": kw_m["kappa"] if kw_m else np.nan,
            })

    # Exact frame accuracy on each subset
    for sub_name, sdf in subsets.items():
        f_acc = float((sdf["frame_clean"].astype(str).str.lower() == sdf["frame_llm"].astype(str).str.lower()).mean())
        val_out["subsets"][sub_name]["frame_accuracy"] = round(f_acc, 4)

    # Quantization agreement across all 270 validation posts: FP8 vs BF16, FP8 vs Ollama Q4_K_M
    for col in ["ai_related", "fear", "economic", "social", "everyday", "existential", "locus", "frame"]:
        val_out["precision_agreement_270"][col] = {
            "fp8_vs_bf16": round(float((fp8[col].astype(str) == bf16[col].astype(str)).mean()), 4),
            "fp8_vs_q4km": round(float((fp8[col].astype(str) == ollama[col].astype(str)).mean()), 4),
        }

    # Save 10 concrete typical LLM errors on fear (5 FP + 5 FN, ALL from independent human posts!)
    m["err_type"] = np.where(
        (m["fear_hum"] == 0) & (m["fear_llm"] == 1), "FP",
        np.where((m["fear_hum"] == 1) & (m["fear_llm"] == 0), "FN", "OK")
    )
    errs_df = m[(m["err_type"] != "OK") & (m["label_mode"] == "human_independent")].copy()
    errs_df["has_note"] = errs_df["note"].fillna("").str.strip().ne("").astype(int)
    errs_df = errs_df.sort_values(["err_type", "has_note", "sample_id"], ascending=[True, False, True])
    fps = errs_df[errs_df["err_type"] == "FP"].head(5)
    fns = errs_df[errs_df["err_type"] == "FN"].head(5)
    typical_errors = pd.concat([fps, fns], ignore_index=True)
    typical_errors_out = typical_errors[[
        "sample_id", "id", "label_mode", "subreddit", "title", "err_type",
        "fear_hum", "fear_llm", "locus_hum", "locus_llm", "note"
    ]].copy()
    typical_errors_out.to_csv(HW4_DIR / "validation_typical_errors.csv", index=False)
    pd.DataFrame(rows_csv).to_csv(HW4_DIR / "validation_metrics_llm_vs_kw.csv", index=False)
    val_out["n_fear_fp_indep99"] = int(((subsets["independent_human_99"]["fear_hum"] == 0) & (subsets["independent_human_99"]["fear_llm"] == 1)).sum())
    val_out["n_fear_fn_indep99"] = int(((subsets["independent_human_99"]["fear_hum"] == 1) & (subsets["independent_human_99"]["fear_llm"] == 0)).sum())
    val_out["n_fear_fp_all256"] = int((m["err_type"] == "FP").sum())
    val_out["n_fear_fn_all256"] = int((m["err_type"] == "FN").sum())
    val_out["typical_errors"] = typical_errors_out.to_dict(orient="records")
    return val_out


def compute_kitagawa(df: pd.DataFrame, y0: int = 2022, y1: int = 2024) -> dict[str, Any]:
    """Kitagawa (1955) shift-share decomposition of overall LLM fear rate change between y0 and y1."""
    d0 = df[df["year"] == y0]
    d1 = df[df["year"] == y1]
    groups = sorted(df["community"].unique())
    n0, n1 = len(d0), len(d1)
    r0_tot = float(d0["fear"].mean())
    r1_tot = float(d1["fear"].mean())

    within = 0.0
    comp = 0.0
    by_group = {}
    for g in groups:
        g0 = d0[d0["community"] == g]
        g1 = d1[d1["community"] == g]
        w0 = len(g0) / n0
        w1 = len(g1) / n1
        p0 = float(g0["fear"].mean()) if len(g0) > 0 else 0.0
        p1 = float(g1["fear"].mean()) if len(g1) > 0 else 0.0
        w_eff = 0.5 * (w0 + w1) * (p1 - p0)
        c_eff = 0.5 * (p0 + p1) * (w1 - w0)
        within += w_eff
        comp += c_eff
        by_group[g] = {
            "n_2022": int(len(g0)), "n_2024": int(len(g1)),
            "share_2022_pct": round(w0 * 100, 2), "share_2024_pct": round(w1 * 100, 2),
            "fear_2022_pct": round(p0 * 100, 2), "fear_2024_pct": round(p1 * 100, 2),
            "delta_pp": round((p1 - p0) * 100, 2),
            "within_contrib_pp": round(w_eff * 100, 2),
            "comp_contrib_pp": round(c_eff * 100, 2),
        }
    return {
        "y0": y0, "y1": y1,
        "overall_y0_pct": round(r0_tot * 100, 3),
        "overall_y1_pct": round(r1_tot * 100, 3),
        "total_change_pp": round((r1_tot - r0_tot) * 100, 3),
        "within_rate_effect_pp": round(within * 100, 3),
        "composition_shift_effect_pp": round(comp * 100, 3),
        "by_group": by_group,
    }


def compute_monthly_and_trends(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Monthly × subreddit × community table
    m_sub = df.groupby(["month", "year", "community", "subreddit", "is_ai_core"], as_index=False).agg(
        ctx=("id", "count"),
        llm_ai=("ai_related", "sum"),
        llm_fear=("fear", "sum"),
        llm_econ=("economic", "sum"),
        llm_social=("social", "sum"),
        llm_everyday=("everyday", "sum"),
        llm_exist=("existential", "sum"),
        llm_personal=("llm_personal", "sum"),
        llm_abstract=("llm_abstract", "sum"),
        kw_fear=("kw_anyfear", "sum"),
        kw_econ=("kw_econ", "sum"),
        kw_personal=("kw_locus_personal", "sum"),
    )
    m_sub["t_idx"] = pd.Categorical(m_sub["month"], categories=sorted(m_sub["month"].unique()), ordered=True).codes
    m_sub["fear_rate"] = m_sub["llm_fear"] / m_sub["ctx"]
    m_sub.to_parquet(HW4_DIR / "llm_monthly_subreddit.parquet", index=False)

    # Monthly overall, non-AI-core, AI-core, and per-community
    m_comm = m_sub.groupby(["month", "year", "community"], as_index=False)[
        ["ctx", "llm_ai", "llm_fear", "llm_econ", "llm_social", "llm_everyday", "llm_exist", "llm_personal", "llm_abstract", "kw_fear"]
    ].sum()
    m_comm["fear_pct"] = m_comm["llm_fear"] / m_comm["ctx"] * 100.0
    m_comm["kw_fear_pct"] = m_comm["kw_fear"] / m_comm["ctx"] * 100.0
    m_comm.to_parquet(HW4_DIR / "llm_monthly_community.parquet", index=False)

    # Yearly breakdown overall / non-core / AI-core
    yr_stats = {}
    for label, mask in [
        ("all_ctx", df["llm_valid"] == 1),
        ("non_ai_core", ~df["is_ai_core"]),
        ("ai_core", df["is_ai_core"]),
        ("non_ai_core_no_freelance", (~df["is_ai_core"]) & (df["subreddit"].str.lower() != "freelance")),
    ]:
        sub = df[mask]
        yr_stats[label] = {}
        for y in [2022, 2023, 2024]:
            sy = sub[sub["year"] == y]
            k = int(sy["fear"].sum())
            n = int(len(sy))
            p, lo, hi = wilson_ci(k, n)
            kp = int(sy["llm_personal"].sum())
            pp, plo, phi = wilson_ci(kp, k) if k > 0 else (0.0, 0.0, 0.0)
            yr_stats[label][str(y)] = {
                "ctx": n,
                "fear": k,
                "fear_pct": round(p * 100, 2),
                "fear_ci": [round(lo * 100, 2), round(hi * 100, 2)],
                "personal_of_fear_pct": round(pp * 100, 2),
                "personal_of_ctx_pct": round(kp / max(n, 1) * 100, 2),
                "personal_n": kp,
                "abstract_n": int(sy["llm_abstract"].sum()),
                "econ_n": int(sy["economic"].sum()),
                "social_n": int(sy["social"].sum()),
                "everyday_n": int(sy["everyday"].sum()),
                "exist_n": int(sy["existential"].sum()),
            }

    # Subreddit-clustered Binomial GLM (with Subreddit FE) for yearly trend (2022 -> 2024)
    # Using month index (per-year slope) & regime indicators (Pre-ChatGPT <=2022-11, Wave 1 2022-12..2023-06, Wave 2 >=2023-07)
    glm_results = {}
    for subset_name, s_df in [
        ("all_ctx", m_sub.copy()),
        ("non_ai_core", m_sub[~m_sub["is_ai_core"]].copy()),
        ("non_ai_core_no_freelance", m_sub[(~m_sub["is_ai_core"]) & (m_sub["subreddit"].str.lower() != "freelance")].copy()),
        ("ai_core", m_sub[m_sub["is_ai_core"]].copy()),
    ]:
        s_df = s_df[s_df["ctx"] > 0].copy()
        s_df["year_c"] = (s_df["year"] - 2022).astype(float)
        s_df["t_yr"] = s_df["t_idx"] / 12.0
        s_df["post_chatgpt"] = (s_df["month"] >= "2022-12").astype(int)
        s_df["post_mid2023"] = (s_df["month"] >= "2023-07").astype(int)
        # Binomial GLM with subreddit FE and cluster-robust SE by subreddit
        endog = np.column_stack([s_df["llm_fear"].to_numpy(), (s_df["ctx"] - s_df["llm_fear"]).to_numpy()])
        mod_lin = smf.glm("llm_fear ~ t_yr + C(subreddit)", data=s_df, family=sm.families.Binomial())
        # Fit using direct GLM with 2-col binomial counts
        X = sm.add_constant(pd.get_dummies(s_df[["t_yr", "subreddit"]], columns=["subreddit"], drop_first=True, dtype=float))
        res_lin = sm.GLM(endog, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": s_df["subreddit"]}
        )
        b = float(res_lin.params["t_yr"])
        se = float(res_lin.bse["t_yr"])
        p_val = float(res_lin.pvalues["t_yr"])
        or_yr = math.exp(b)
        or_lo, or_hi = math.exp(b - 1.96 * se), math.exp(b + 1.96 * se)

        # 3-regime ITS (Pre-ChatGPT vs Wave 1 vs Wave 2)
        X_reg = sm.add_constant(
            pd.get_dummies(s_df[["post_chatgpt", "post_mid2023", "subreddit"]], columns=["subreddit"], drop_first=True, dtype=float)
        )
        res_reg = sm.GLM(endog, X_reg, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": s_df["subreddit"]}
        )
        glm_results[subset_name] = {
            "n_sub_months": int(len(s_df)),
            "n_clusters": int(s_df["subreddit"].nunique()),
            "log_or_per_year": round(b, 4),
            "se_cluster": round(se, 4),
            "or_per_year": round(or_yr, 4),
            "or_per_year_ci": [round(or_lo, 4), round(or_hi, 4)],
            "p_value": p_val,
            "wave1_step_or": round(math.exp(float(res_reg.params["post_chatgpt"])), 4),
            "wave1_step_p": float(res_reg.pvalues["post_chatgpt"]),
            "wave2_step_or": round(math.exp(float(res_reg.params["post_mid2023"])), 4),
            "wave2_step_p": float(res_reg.pvalues["post_mid2023"]),
        }

    # Per-subreddit 2022->2024 bootstrap delta (for forest plot)
    rng = np.random.default_rng(SEED)
    sub_forest = []
    for (comm, sub), g in df.groupby(["community", "subreddit"]):
        g22 = g[g["year"] == 2022]
        g24 = g[g["year"] == 2024]
        n22, n24 = len(g22), len(g24)
        if n22 < 20 or n24 < 20:
            # Also track 2023->2024 if subreddit launched in late 2022/2023 (e.g., ChatGPT, ClaudeAI, Anthropic)
            g23 = g[g["year"] == 2023]
            if len(g23) >= 20 and n24 >= 20:
                base_yr, gb = 2023, g23
            else:
                continue
        else:
            base_yr, gb = 2022, g22
        k0, n0 = int(gb["fear"].sum()), len(gb)
        k1, n1 = int(g24["fear"].sum()), len(g24)
        p0, p1 = k0 / n0, k1 / n1
        diff = (p1 - p0) * 100.0
        # Analytical + bootstrap CI
        b0 = rng.binomial(n0, p0, size=2000) / n0
        b1 = rng.binomial(n1, p1, size=2000) / n1
        bd = (b1 - b0) * 100.0
        _, pval = stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]]) if min(n0, n1) < 1000 else stats.chi2_contingency([[k1, n1 - k1], [k0, n0 - k0]])[:2]
        sub_forest.append({
            "community": comm, "subreddit": sub, "base_year": base_yr,
            "n_base": n0, "n_2024": n1,
            "fear_base_pct": round(p0 * 100, 2), "fear_2024_pct": round(p1 * 100, 2),
            "delta_pp": round(diff, 2),
            "ci_lo": round(float(np.percentile(bd, 2.5)), 2),
            "ci_hi": round(float(np.percentile(bd, 97.5)), 2),
            "p_val": float(pval),
            "overall_fear_pct": round(float(g["fear"].mean()) * 100, 2),
            "overall_n": int(len(g)),
        })
    sf_df = pd.DataFrame(sub_forest)
    if len(sf_df) > 0:
        _, sf_df["p_holm"], _, _ = multipletests(sf_df["p_val"], method="holm")
        sf_df.to_parquet(HW4_DIR / "llm_subreddit_forest.parquet", index=False)

    return m_sub, {
        "yearly": yr_stats,
        "kitagawa_2022_2024": compute_kitagawa(df, 2022, 2024),
        "kitagawa_2022_2023": compute_kitagawa(df, 2022, 2023),
        "kitagawa_2023_2024": compute_kitagawa(df, 2023, 2024),
        "binomial_glm_fe": glm_results,
        "subreddit_forest_sig_pos": int(((sf_df["p_holm"] < 0.05) & (sf_df["delta_pp"] > 0)).sum()),
        "subreddit_forest_sig_neg": int(((sf_df["p_holm"] < 0.05) & (sf_df["delta_pp"] < 0)).sum()),
        "subreddit_forest_total": int(len(sf_df)),
    }


def run_event_study_placebo(df: pd.DataFrame) -> dict[str, Any]:
    """Daily LLM fear-share event study (+14d vs -14d) benchmarked against 1,000 random placebo dates."""
    events_path = ROOT_DIR / "data" / "external" / "ai_events_timeline.csv"
    ev = pd.read_csv(events_path)
    # Build daily time series for non-AI-core AND all_ctx
    df_d = df[df["created_utc"] > 0].copy()
    df_d["dt"] = pd.to_datetime(df_d["date"])

    out_all = {}
    rng = np.random.default_rng(SEED)
    for series_name, sub_df in [("non_ai_core", df_d[~df_d["is_ai_core"]]), ("all_ctx", df_d)]:
        daily = sub_df.groupby("dt", as_index=False).agg(ctx=("id", "count"), fear=("fear", "sum"), econ=("economic", "sum"))
        idx = pd.date_range("2022-01-01", "2024-12-31", freq="D")
        daily = daily.set_index("dt").reindex(idx, fill_value=0).reset_index().rename(columns={"index": "dt"})
        ctx_arr = daily["ctx"].to_numpy(dtype=float)
        fear_arr = daily["fear"].to_numpy(dtype=float)
        dates = daily["dt"].to_numpy()
        n_days = len(daily)

        # Valid placebo pool: day index 21 to n_days - 21 (avoiding 7-day buffer around edges)
        valid_idx = np.arange(21, n_days - 21)

        def window_diff(i: int, w: int = 14) -> tuple[float, float, float, float]:
            pre_c = ctx_arr[i - w : i].sum()
            post_c = ctx_arr[i : i + w].sum()
            pre_f = fear_arr[i - w : i].sum()
            post_f = fear_arr[i : i + w].sum()
            if pre_c < 20 or post_c < 20:
                return np.nan, np.nan, np.nan, np.nan
            r_pre = pre_f / pre_c * 100.0
            r_post = post_f / post_c * 100.0
            ratio = (r_post / r_pre) if r_pre > 0 else np.nan
            return r_pre, r_post, r_post - r_pre, ratio

        # Precompute 1,000 random placebo dates
        placebo_draws = rng.choice(valid_idx, size=1000, replace=True)
        pl_diffs = np.array([window_diff(int(i))[2] for i in placebo_draws], dtype=float)
        pl_ratios = np.array([window_diff(int(i))[3] for i in placebo_draws], dtype=float)
        pl_diffs = pl_diffs[~np.isnan(pl_diffs)]
        pl_ratios = pl_ratios[~np.isnan(pl_ratios)]

        rows = []
        for _, r in ev.iterrows():
            edt = pd.Timestamp(r["date"])
            pos = int((edt - pd.Timestamp("2022-01-01")).days)
            if pos < 14 or pos >= n_days - 14:
                continue
            r_pre, r_post, diff_pp, ratio = window_diff(pos)
            # Two-sided empirical placebo p-value + one-sided positive shock p-value
            p_emp_pos = float((np.sum(pl_diffs >= diff_pp) + 1) / (len(pl_diffs) + 1))
            p_emp_two = float((np.sum(np.abs(pl_diffs) >= abs(diff_pp)) + 1) / (len(pl_diffs) + 1))
            rows.append({
                "event_id": r["event_id"], "date": r["date"], "short_label": r["short_label"],
                "category": r["category"],
                "pre_14d_pct": round(r_pre, 2), "post_14d_pct": round(r_post, 2),
                "diff_pp": round(diff_pp, 2), "ratio": round(ratio, 3),
                "p_placebo_pos": round(p_emp_pos, 4),
                "p_placebo_two": round(p_emp_two, 4),
                "placebo_p05_pp": round(float(np.percentile(pl_diffs, 5)), 2),
                "placebo_p95_pp": round(float(np.percentile(pl_diffs, 95)), 2),
            })
        ev_df = pd.DataFrame(rows)
        _, ev_df["p_holm_two"], _, _ = multipletests(ev_df["p_placebo_two"], method="holm")
        ev_df.to_parquet(HW4_DIR / f"llm_event_study_{series_name}.parquet", index=False)
        np.save(HW4_DIR / f"llm_placebo_diffs_{series_name}.npy", pl_diffs)
        out_all[series_name] = {
            "n_events": len(ev_df),
            "n_sig_two_unadj": int((ev_df["p_placebo_two"] < 0.05).sum()),
            "n_sig_holm": int((ev_df["p_holm_two"] < 0.05).sum()),
            "placebo_median_pp": round(float(np.median(pl_diffs)), 3),
            "placebo_iqr_pp": [round(float(np.percentile(pl_diffs, 25)), 2), round(float(np.percentile(pl_diffs, 75)), 2)],
            "placebo_95_pp": [round(float(np.percentile(pl_diffs, 2.5)), 2), round(float(np.percentile(pl_diffs, 97.5)), 2)],
            "events": ev_df.to_dict(orient="records"),
        }
    return out_all


def run_macro_econometrics(df: pd.DataFrame) -> dict[str, Any]:
    """Correlate monthly LLM fear with real FRED Indeed Software Job Postings, BLS Tech Unemployment, and Google Trends."""
    mac = pd.read_csv(ROOT_DIR / "data" / "external" / "macro_labor_tech_2022_2024.csv")
    # Monthly LLM non-AI-core fear, economic fear, personal fear, and all_ctx fear
    m_non = df[~df["is_ai_core"]].groupby("month", as_index=False).agg(
        ctx_non=("id", "count"),
        fear_non=("fear", "sum"),
        econ_non=("economic", "sum"),
        personal_non=("llm_personal", "sum"),
    )
    m_non["fear_non_pct"] = m_non["fear_non"] / m_non["ctx_non"] * 100.0
    m_non["econ_non_pct"] = m_non["econ_non"] / m_non["ctx_non"] * 100.0

    m_work = df[df["community"].isin(["Work & labor", "Tech careers"])].groupby("month", as_index=False).agg(
        ctx_work=("id", "count"),
        econ_work=("economic", "sum"),
        fear_work=("fear", "sum"),
    )
    m_work["econ_work_pct"] = m_work["econ_work"] / m_work["ctx_work"] * 100.0
    m_work["fear_work_pct"] = m_work["fear_work"] / m_work["ctx_work"] * 100.0

    m_all = df.groupby("month", as_index=False).agg(
        ctx_all=("id", "count"),
        fear_all=("fear", "sum"),
        econ_all=("economic", "sum"),
    )
    m_all["fear_all_pct"] = m_all["fear_all"] / m_all["ctx_all"] * 100.0

    merged = mac.merge(m_non, on="month").merge(m_work, on="month").merge(m_all, on="month").sort_values("month").reset_index(drop=True)
    merged.to_parquet(HW4_DIR / "llm_macro_monthly.parquet", index=False)

    pairs = [
        ("econ_work_pct", "fred_software_job_index", "Career Econ Fear % vs Indeed Software Job Postings (FRED)"),
        ("fear_non_pct", "fred_software_job_index", "Non-AI-Core Fear % vs Indeed Software Job Postings (FRED)"),
        ("econ_work_pct", "us_info_unemployment_rate", "Career Econ Fear % vs US Info Sector Unemployment (FRED)"),
        ("econ_work_pct", "gtrends_ai_jobs", "Career Econ Fear % vs Google Trends 'AI replace jobs'"),
        ("fear_non_pct", "gtrends_ai_jobs", "Non-AI-Core Fear % vs Google Trends 'AI replace jobs'"),
    ]
    results = []
    for ycol, xcol, label in pairs:
        y = merged[ycol].to_numpy(dtype=float)
        x = merged[xcol].to_numpy(dtype=float)
        r_lvl, p_lvl = stats.spearmanr(x, y)
        # First-differenced standardized OLS with Newey-West HAC (maxlags=3)
        dy = np.diff(y)
        dx = np.diff(x)
        dy_z = (dy - dy.mean()) / dy.std(ddof=1)
        dx_z = (dx - dx.mean()) / dx.std(ddof=1)
        ols_fd = sm.OLS(dy_z, sm.add_constant(dx_z)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        beta_fd = float(ols_fd.params[1])
        se_fd = float(ols_fd.bse[1])
        p_fd = float(ols_fd.pvalues[1])
        r_fd, p_r_fd = stats.pearsonr(dx, dy)
        results.append({
            "label": label, "y": ycol, "x": xcol,
            "level_spearman_rho": round(float(r_lvl), 4),
            "level_spearman_p": round(float(p_lvl), 5),
            "fd_beta_std": round(beta_fd, 4),
            "fd_se_hac": round(se_fd, 4),
            "fd_ci_95": [round(beta_fd - 1.96 * se_fd, 4), round(beta_fd + 1.96 * se_fd, 4)],
            "fd_p_hac": round(p_fd, 5),
            "fd_pearson_r": round(float(r_fd), 4),
        })
    res_df = pd.DataFrame(results)
    _, res_df["fd_p_holm"], _, _ = multipletests(res_df["fd_p_hac"], method="holm")
    res_df.to_parquet(HW4_DIR / "llm_macro_tests.parquet", index=False)
    return {"tests": res_df.to_dict(orient="records")}


def run_taxonomy_and_locus(df: pd.DataFrame) -> dict[str, Any]:
    """Community specialization across 4 LLM fear domains + Personal vs Abstract locus evolution."""
    fear_df = df[df["fear"] == 1].copy()
    domains = ["economic", "social", "everyday", "existential"]

    # Community × domain counts & lift
    comm_dom = fear_df.groupby("community")[domains].sum()
    comm_tot = fear_df.groupby("community").size()
    # Cramér's V on dominant/multi-label counts table
    chi2, p_chi, dof, _ = stats.chi2_contingency(comm_dom.to_numpy(dtype=float))
    n_sum = comm_dom.to_numpy().sum()
    k_min = min(comm_dom.shape) - 1
    cramers_v = math.sqrt(chi2 / (n_sum * k_min))

    # Specialization lift matrix (share of domain within community / corpus share of domain)
    shares = comm_dom.div(comm_tot, axis=0)
    corpus_shares = comm_dom.sum(axis=0) / len(fear_df)
    lift = shares.div(corpus_shares, axis=1)
    lift_df = lift.reset_index()
    lift_df.to_parquet(HW4_DIR / "llm_domain_lift.parquet", index=False)
    shares.reset_index().to_parquet(HW4_DIR / "llm_domain_shares.parquet", index=False)

    # Personal vs Abstract locus among fear posts (and as % of all ctx) across 2022-2024
    # Subreddit-clustered Binomial GLM on P(personal | fear=1) with Subreddit FE!
    loc_sub = fear_df.groupby(["month", "year", "community", "subreddit", "is_ai_core"], as_index=False).agg(
        n_fear=("id", "count"),
        n_personal=("llm_personal", "sum"),
        n_abstract=("llm_abstract", "sum"),
    )
    loc_sub["t_yr"] = (pd.Categorical(loc_sub["month"], categories=sorted(df["month"].unique()), ordered=True).codes) / 12.0
    loc_glm = {}
    for sname, sdf in [("all_fear", loc_sub), ("non_ai_core_fear", loc_sub[~loc_sub["is_ai_core"]]), ("ai_core_fear", loc_sub[loc_sub["is_ai_core"]])]:
        endog = np.column_stack([sdf["n_personal"].to_numpy(), (sdf["n_fear"] - sdf["n_personal"]).to_numpy()])
        X = sm.add_constant(pd.get_dummies(sdf[["t_yr", "subreddit"]], columns=["subreddit"], drop_first=True, dtype=float))
        res = sm.GLM(endog, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": sdf["subreddit"]})
        b, se, pv = float(res.params["t_yr"]), float(res.bse["t_yr"]), float(res.pvalues["t_yr"])
        loc_glm[sname] = {
            "n_fear_posts": int(sdf["n_fear"].sum()),
            "n_personal": int(sdf["n_personal"].sum()),
            "personal_share_pct": round(float(sdf["n_personal"].sum() / sdf["n_fear"].sum() * 100), 2),
            "or_per_year": round(math.exp(b), 4),
            "or_ci": [round(math.exp(b - 1.96 * se), 4), round(math.exp(b + 1.96 * se), 4)],
            "p_value": pv,
        }

    # Community locus summary
    comm_loc = fear_df.groupby("community", as_index=False).agg(
        n_fear=("id", "count"),
        n_personal=("llm_personal", "sum"),
        n_abstract=("llm_abstract", "sum"),
    )
    comm_loc["personal_pct_of_fear"] = (comm_loc["n_personal"] / comm_loc["n_fear"] * 100).round(2)
    comm_loc = comm_loc.merge(df.groupby("community", as_index=False).agg(ctx=("id", "count")), on="community")
    comm_loc["personal_pct_of_ctx"] = (comm_loc["n_personal"] / comm_loc["ctx"] * 100).round(2)
    comm_loc.to_parquet(HW4_DIR / "llm_community_locus.parquet", index=False)

    # Yearly domain mix among fear posts
    yr_dom = fear_df.groupby("year")[domains].mean() * 100.0
    yr_dom_counts = fear_df.groupby("year")[domains].sum()

    return {
        "n_fear_total": int(len(fear_df)),
        "cramers_v_domain_x_community": round(cramers_v, 4),
        "chi2": round(float(chi2), 2),
        "chi2_p": float(p_chi),
        "domain_lift": lift.round(3).to_dict(),
        "domain_shares_pct": (shares * 100).round(2).to_dict(),
        "yearly_domain_pct_of_fear": yr_dom.round(2).to_dict(),
        "yearly_domain_counts": yr_dom_counts.to_dict(),
        "locus_glm_fe": loc_glm,
        "community_locus": comm_loc.to_dict(orient="records"),
    }


def _run_non_ai_core_author_block(non_df: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Core non-AI-core author analysis (all 7 checks) on a given non-AI-core slice."""
    excluded_authors = {"[deleted]", "AutoModerator", "None", "", "nan"}
    is_known = non_df["author"].notna() & (~non_df["author"].isin(excluded_authors))
    ka = non_df[is_known].copy()

    n_valid_all = int(len(non_df))
    n_known = int(len(ka))
    n_deleted = int((non_df["author"] == "[deleted]").sum())
    n_automod = int((non_df["author"] == "AutoModerator").sum())
    n_unique_authors = int(ka["author"].nunique())

    # 2. Author entry cohort: first non-AI-core AI-context post date (< 2022-11-30 vs >= 2022-11-30)
    first_dt = ka.groupby("author")["date"].min()
    ka["first_date"] = ka["author"].map(first_dt)
    ka["cohort"] = np.where(ka["first_date"] < "2022-11-30", "pre_chatgpt", "newcomer")

    # 3. Yearly cohort breakdown (2022, 2023, 2024)
    cohort_rows: list[dict[str, Any]] = []
    cohorts_by_year: dict[str, Any] = {}
    for yr in [2022, 2023, 2024]:
        dy = ka[ka["year"] == yr]
        n_yr = int(len(dy))
        k_yr = int(dy["fear"].sum())
        p_yr, lo_yr, hi_yr = wilson_ci(k_yr, n_yr)
        yr_entry: dict[str, Any] = {
            "total_posts": n_yr,
            "total_fear_posts": k_yr,
            "overall_fear_pct": round(p_yr * 100, 2),
            "overall_fear_ci": [round(lo_yr * 100, 2), round(hi_yr * 100, 2)],
        }
        for cname in ["pre_chatgpt", "newcomer"]:
            dc = dy[dy["cohort"] == cname]
            nc = int(len(dc))
            kc = int(dc["fear"].sum())
            pc, loc, hic = wilson_ci(kc, nc)
            share_pct = nc / max(n_yr, 1) * 100.0
            na_c = int(dc["author"].nunique())
            yr_entry[cname] = {
                "n_posts": nc,
                "post_share_pct": round(share_pct, 2),
                "n_authors": na_c,
                "n_fear": kc,
                "fear_pct": round(pc * 100, 2),
                "fear_ci": [round(loc * 100, 2), round(hic * 100, 2)],
            }
            cohort_rows.append({
                "year": yr,
                "cohort": cname,
                "n_posts": nc,
                "post_share_pct": round(share_pct, 2),
                "n_authors": na_c,
                "n_fear": kc,
                "fear_pct": round(pc * 100, 2),
                "fear_ci_lo": round(loc * 100, 2),
                "fear_ci_hi": round(hic * 100, 2),
            })
        cohorts_by_year[str(yr)] = yr_entry

    # 2024 chi-square test: pre-ChatGPT vs newcomer fear rate
    d24 = ka[ka["year"] == 2024]
    ct24 = pd.crosstab(d24["cohort"], d24["fear"])
    chi2_24, p_chi2_24, _, _ = stats.chi2_contingency(ct24)

    # 4. Author-weighted fear share by year (mean of each author's within-year fear share)
    author_weighted: dict[str, Any] = {}
    for yr in [2022, 2023, 2024]:
        per_a = ka[ka["year"] == yr].groupby("author")["fear"].mean()
        m = float(per_a.mean())
        se = float(per_a.std(ddof=1) / math.sqrt(len(per_a)))
        author_weighted[str(yr)] = {
            "n_authors": int(len(per_a)),
            "fear_pct": round(m * 100, 2),
            "ci_95": [round((m - 1.96 * se) * 100, 2), round((m + 1.96 * se) * 100, 2)],
        }

    # 5. Robustness to prolific posters: top 10 authors with most fearful posts in 2024
    d24_fear = ka[(ka["year"] == 2024) & (ka["fear"] == 1)]
    total_fear_2024 = int(len(d24_fear))
    top10_series = d24_fear.groupby("author").size().sort_values(ascending=False).head(10)
    top10_authors = list(top10_series.index)
    top10_fear_sum = int(top10_series.sum())
    top10_fear_share_pct = round(top10_fear_sum / max(total_fear_2024, 1) * 100.0, 2)

    top10_rows: list[dict[str, Any]] = []
    for rank, (auth, fcnt) in enumerate(top10_series.items(), 1):
        a24 = ka[(ka["year"] == 2024) & (ka["author"] == auth)]
        tot24 = int(len(a24))
        top_sub = str(a24["subreddit"].value_counts().index[0])
        top10_rows.append({
            "rank": rank,
            "author": auth,
            "first_date": str(first_dt[auth]),
            "cohort": "pre_chatgpt" if str(first_dt[auth]) < "2022-11-30" else "newcomer",
            "fear_posts_2024": int(fcnt),
            "total_posts_2024": tot24,
            "fear_rate_2024_pct": round(int(fcnt) / max(tot24, 1) * 100.0, 2),
            "share_of_all_2024_fear_pct": round(int(fcnt) / max(total_fear_2024, 1) * 100.0, 2),
            "top_subreddit_2024": top_sub,
        })

    ka_no_top10 = ka[~ka["author"].isin(top10_authors)]
    all_no_top10 = non_df[~non_df["author"].isin(top10_authors)]
    yearly_without_top10: dict[str, Any] = {}
    yearly_without_top10_all: dict[str, Any] = {}
    for yr in [2022, 2023, 2024]:
        sy = ka_no_top10[ka_no_top10["year"] == yr]
        p, lo, hi = wilson_ci(int(sy["fear"].sum()), int(len(sy)))
        yearly_without_top10[str(yr)] = {
            "n_posts": int(len(sy)),
            "n_fear": int(sy["fear"].sum()),
            "fear_pct": round(p * 100, 2),
            "fear_ci": [round(lo * 100, 2), round(hi * 100, 2)],
        }
        sya = all_no_top10[all_no_top10["year"] == yr]
        pa, loa, hia = wilson_ci(int(sya["fear"].sum()), int(len(sya)))
        yearly_without_top10_all[str(yr)] = {
            "n_posts": int(len(sya)),
            "n_fear": int(sya["fear"].sum()),
            "fear_pct": round(pa * 100, 2),
            "fear_ci": [round(loa * 100, 2), round(hia * 100, 2)],
        }

    # 6. Same people: authors with posts in BOTH 2022 and 2024
    ya = ka.groupby(["year", "author"])["fear"].mean().unstack(0)
    both_22_24 = ya[[2022, 2024]].dropna()
    f22 = both_22_24[2022].to_numpy(dtype=float)
    f24 = both_22_24[2024].to_numpy(dtype=float)
    diff = f24 - f22
    se_diff = float(diff.std(ddof=1) / math.sqrt(len(diff)))
    w_stat, w_p = stats.wilcoxon(f24, f22) if np.any(diff != 0) else (0.0, 1.0)
    t_stat, t_p = stats.ttest_rel(f24, f22)
    same_authors_22_24 = {
        "n_authors": int(len(both_22_24)),
        "mean_fear_2022_pct": round(float(f22.mean() * 100), 2),
        "mean_fear_2024_pct": round(float(f24.mean() * 100), 2),
        "delta_pp": round(float(diff.mean() * 100), 2),
        "delta_ci_pp": [
            round(float((diff.mean() - 1.96 * se_diff) * 100), 2),
            round(float((diff.mean() + 1.96 * se_diff) * 100), 2),
        ],
        "wilcoxon_stat": round(float(w_stat), 1),
        "wilcoxon_p": round(float(w_p), 4),
        "paired_t": round(float(t_stat), 3),
        "paired_t_p": round(float(t_p), 4),
        "n_increased": int((diff > 0).sum()),
        "n_decreased": int((diff < 0).sum()),
        "n_unchanged": int((diff == 0).sum()),
    }

    # 7. Same-month seasonality check (calendar months 1..12 across 2022, 2023, 2024)
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ka["cal_month"] = ka["month"].str.slice(5, 7).astype(int)
    non_tmp = non_df.copy()
    non_tmp["cal_month"] = non_tmp["month"].str.slice(5, 7).astype(int)

    piv_ka_rate = ka.groupby(["cal_month", "year"])["fear"].mean().unstack("year") * 100.0
    piv_ka_n = ka.groupby(["cal_month", "year"])["fear"].count().unstack("year")
    piv_all_rate = non_tmp.groupby(["cal_month", "year"])["fear"].mean().unstack("year") * 100.0

    season_rows: list[dict[str, Any]] = []
    d24_22_ka, d24_23_ka = [], []
    d24_22_all, d24_23_all = [], []
    for cm in range(1, 13):
        if cm not in piv_ka_rate.index or pd.isna(piv_ka_rate.loc[cm, 2024]):
            continue
        r22 = float(piv_ka_rate.loc[cm, 2022])
        r23 = float(piv_ka_rate.loc[cm, 2023])
        r24 = float(piv_ka_rate.loc[cm, 2024])
        a22 = float(piv_all_rate.loc[cm, 2022])
        a23 = float(piv_all_rate.loc[cm, 2023])
        a24 = float(piv_all_rate.loc[cm, 2024])
        d24_22_ka.append(r24 - r22)
        d24_23_ka.append(r24 - r23)
        d24_22_all.append(a24 - a22)
        d24_23_all.append(a24 - a23)
        season_rows.append({
            "calendar_month": cm,
            "month_name": month_names[cm - 1],
            "n_2022": int(piv_ka_n.loc[cm, 2022]),
            "fear_pct_2022": round(r22, 2),
            "n_2023": int(piv_ka_n.loc[cm, 2023]),
            "fear_pct_2023": round(r23, 2),
            "n_2024": int(piv_ka_n.loc[cm, 2024]),
            "fear_pct_2024": round(r24, 2),
            "diff_2024_vs_2022_pp": round(r24 - r22, 2),
            "diff_2024_vs_2023_pp": round(r24 - r23, 2),
            "all_non_core_fear_pct_2022": round(a22, 2),
            "all_non_core_fear_pct_2023": round(a23, 2),
            "all_non_core_fear_pct_2024": round(a24, 2),
            "all_non_core_diff_2024_vs_2022_pp": round(a24 - a22, 2),
            "all_non_core_diff_2024_vs_2023_pp": round(a24 - a23, 2),
        })

    seasonality = {
        "n_months_compared": len(season_rows),
        "known_author": {
            "months_2024_gt_2022": int(sum(x > 0 for x in d24_22_ka)),
            "months_2024_gt_2023": int(sum(x > 0 for x in d24_23_ka)),
            "mean_diff_2024_vs_2022_pp": round(float(np.mean(d24_22_ka)), 2),
            "mean_diff_2024_vs_2023_pp": round(float(np.mean(d24_23_ka)), 2),
            "min_diff_2024_vs_2022_pp": round(float(np.min(d24_22_ka)), 2),
            "max_diff_2024_vs_2022_pp": round(float(np.max(d24_22_ka)), 2),
        },
        "all_non_core": {
            "months_2024_gt_2022": int(sum(x > 0 for x in d24_22_all)),
            "months_2024_gt_2023": int(sum(x > 0 for x in d24_23_all)),
            "mean_diff_2024_vs_2022_pp": round(float(np.mean(d24_22_all)), 2),
            "mean_diff_2024_vs_2023_pp": round(float(np.mean(d24_23_all)), 2),
        },
        "by_month": season_rows,
    }

    summary = {
        "scope": "21 non-AI-core subreddits, valid LLM labels, known authors (excluding [deleted] and AutoModerator)",
        "n_subreddits": int(non_df["subreddit"].nunique()),
        "n_months": int(non_df["month"].nunique()),
        "n_valid_posts_all": n_valid_all,
        "n_known_author_posts": n_known,
        "n_excluded_deleted": n_deleted,
        "n_excluded_automoderator": n_automod,
        "n_unique_authors": n_unique_authors,
        "cohort_cutoff_date": "2022-11-30",
        "cohorts_by_year": cohorts_by_year,
        "cohort_2024_chi2": round(float(chi2_24), 2),
        "cohort_2024_chi2_p": float(p_chi2_24),
        "author_weighted_by_year": author_weighted,
        "prolific_top10_2024": {
            "top10_fear_posts_2024": top10_fear_sum,
            "total_fear_posts_2024": total_fear_2024,
            "share_of_2024_fear_pct": top10_fear_share_pct,
            "yearly_fear_without_top10": yearly_without_top10,
            "yearly_fear_without_top10_all_non_core": yearly_without_top10_all,
            "authors": top10_rows,
        },
        "same_authors_2022_2024": same_authors_22_24,
        "seasonality": seasonality,
    }
    return summary, pd.DataFrame(cohort_rows), pd.DataFrame(top10_rows), pd.DataFrame(season_rows)


def compute_non_ai_core_author_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """
    Reproducible author-level analysis strictly on the 21 non-AI-core subreddits.
    Saves dedicated JSON + CSV files into data/hw4/ so every number in Section 6 can be audited.
    """
    non_all = df[~df["is_ai_core"]].copy()
    primary, df_cohorts, df_top10, df_season = _run_non_ai_core_author_block(non_all)

    # Also compute sensitivity excluding February 2024 for cross-checking against 35-month snapshots
    non_no_feb24 = non_all[non_all["month"] != "2024-02"].copy()
    sens_no_feb24, _, _, _ = _run_non_ai_core_author_block(non_no_feb24)
    primary["sensitivity_excl_feb2024"] = {
        "n_known_author_posts": sens_no_feb24["n_known_author_posts"],
        "cohorts_2024_newcomer_share_pct": sens_no_feb24["cohorts_by_year"]["2024"]["newcomer"]["post_share_pct"],
        "cohorts_2024_newcomer_fear_pct": sens_no_feb24["cohorts_by_year"]["2024"]["newcomer"]["fear_pct"],
        "cohorts_2024_pre_chatgpt_fear_pct": sens_no_feb24["cohorts_by_year"]["2024"]["pre_chatgpt"]["fear_pct"],
        "cohorts_2024_pre_chatgpt_n": sens_no_feb24["cohorts_by_year"]["2024"]["pre_chatgpt"]["n_posts"],
        "author_weighted_by_year": sens_no_feb24["author_weighted_by_year"],
        "top10_share_of_2024_fear_pct": sens_no_feb24["prolific_top10_2024"]["share_of_2024_fear_pct"],
        "yearly_without_top10": sens_no_feb24["prolific_top10_2024"]["yearly_fear_without_top10"],
        "same_authors_2022_2024": sens_no_feb24["same_authors_2022_2024"],
        "seasonality_known_author": sens_no_feb24["seasonality"]["known_author"],
    }

    df_cohorts.to_csv(HW4_DIR / "non_ai_core_author_cohorts.csv", index=False)
    df_top10.to_csv(HW4_DIR / "non_ai_core_top10_prolific_2024.csv", index=False)
    df_season.to_csv(HW4_DIR / "non_ai_core_seasonality_monthly.csv", index=False)
    (HW4_DIR / "non_ai_core_author_analysis.json").write_text(
        json.dumps(primary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return primary


def run_engagement_and_longitudinal(df: pd.DataFrame) -> dict[str, Any]:
    """
    1. Engagement (num_comments & score) of LLM fear vs non-fear posts (OLS log1p with Subreddit + Month FE).
    2. Non-AI-core author analysis (21 subreddits, known authors): entry cohorts (pre-ChatGPT vs newcomers),
       author-weighted yearly fear, top-10 prolific poster robustness, same-author 2022->2024 paired Wilcoxon,
       and same-month calendar seasonality check.
    3. Comments corpus summary (55.2M comments) & Thread Echo summary from cache/v2.
    """
    # 1. Engagement (Subreddit + Month FE on log1p(num_comments) and log1p(score.clip(0)) + median/IQR)
    eng = df[["subreddit", "community", "month", "is_ai_core", "fear", "llm_personal", "economic", "num_comments", "score", "title_len", "body_len"]].copy()
    eng["log_com"] = np.log1p(eng["num_comments"].clip(lower=0))
    eng["log_score"] = np.log1p(eng["score"].clip(lower=0))
    eng["log_len"] = np.log1p((eng["title_len"] + eng["body_len"]).clip(lower=0))

    # Demean within (subreddit, month) cell for exact high-dimensional FE without huge dummy matrix
    eng["cell"] = eng["subreddit"] + "|" + eng["month"]
    cell_means = eng.groupby("cell")[["log_com", "log_score", "fear", "log_len"]].transform("mean")
    d_com = (eng["log_com"] - cell_means["log_com"]).to_numpy()
    d_scr = (eng["log_score"] - cell_means["log_score"]).to_numpy()
    d_fear = (eng["fear"] - cell_means["fear"]).to_numpy()
    d_len = (eng["log_len"] - cell_means["log_len"]).to_numpy()

    X_eng = np.column_stack([d_fear, d_len])
    res_com = sm.OLS(d_com, X_eng).fit(cov_type="cluster", cov_kwds={"groups": eng["subreddit"]})
    res_scr = sm.OLS(d_scr, X_eng).fit(cov_type="cluster", cov_kwds={"groups": eng["subreddit"]})

    # Raw medians by fear status & locus
    med_fear0_com = float(eng.loc[eng["fear"] == 0, "num_comments"].median())
    med_fear1_com = float(eng.loc[eng["fear"] == 1, "num_comments"].median())
    mean_fear0_com = float(eng.loc[eng["fear"] == 0, "num_comments"].mean())
    mean_fear1_com = float(eng.loc[eng["fear"] == 1, "num_comments"].mean())
    med_fear0_scr = float(eng.loc[eng["fear"] == 0, "score"].median())
    med_fear1_scr = float(eng.loc[eng["fear"] == 1, "score"].median())

    # By community engagement ratio
    eng_comm = eng.groupby(["community", "fear"], as_index=False).agg(
        n=("num_comments", "count"),
        med_comments=("num_comments", "median"),
        mean_comments=("num_comments", "mean"),
        med_score=("score", "median"),
        mean_score=("score", "mean"),
    )
    eng_comm.to_parquet(HW4_DIR / "llm_engagement_community.parquet", index=False)

    # 2. Reproducible author-level analysis strictly on the 21 non-AI-core subreddits
    non_ai_core_authors = compute_non_ai_core_author_analysis(df)

    # 3. Comments corpus summary + thread echo on LLM-labelled threads!
    com_m = pd.read_parquet(ROOT_DIR / "cache" / "v2" / "com_monthly.parquet")
    com_summary = {
        "total_comments": int(com_m["total_comments"].sum()),
        "bot_comments": int(com_m["bot_comments"].sum()),
        "deleted_comments": int(com_m["deleted_comments"].sum()),
        "clean_comments": int(com_m["clean_comments"].sum()),
        "bot_pct": round(float(com_m["bot_comments"].sum() / com_m["total_comments"].sum() * 100), 2),
        "deleted_pct": round(float(com_m["deleted_comments"].sum() / com_m["total_comments"].sum() * 100), 2),
    }

    # Join LLM labels onto thread_echo.parquet (59,040 threads with real human comment fear ratios!)
    te = pd.read_parquet(ROOT_DIR / "cache" / "v2" / "thread_echo.parquet")
    te_llm = te.merge(df[["id", "fear", "economic", "social", "everyday", "existential", "llm_personal"]], on="id", how="inner")
    if "n_com_clean" in te_llm.columns and "com_anyfear" in te_llm.columns:
        te_v = te_llm[te_llm["n_com_clean"] >= 5].copy()
        te_v["com_fear_rate"] = te_v["com_anyfear"] / te_v["n_com_clean"] * 100.0
        c0 = te_v.loc[te_v["fear"] == 0, "com_fear_rate"]
        c1 = te_v.loc[te_v["fear"] == 1, "com_fear_rate"]
        mw_u, mw_p = stats.mannwhitneyu(c1, c0)
        thread_echo_llm = {
            "n_threads_ge5_comments": int(len(te_v)),
            "n_llm_fear_threads": int((te_v["fear"] == 1).sum()),
            "com_fear_pct_when_post_nonfear": round(float(c0.mean()), 2),
            "com_fear_pct_when_post_fear": round(float(c1.mean()), 2),
            "lift_ratio": round(float(c1.mean() / max(c0.mean(), 1e-9)), 2),
            "mannwhitney_p": float(mw_p),
        }
    else:
        thread_echo_llm = {"cols": list(te.columns)}

    # Also copy H8 KM migration summary from cache/v2
    km_df = pd.read_parquet(ROOT_DIR / "cache" / "v2" / "h8_migration_km.parquet")

    return {
        "engagement": {
            "med_comments_nonfear": med_fear0_com,
            "med_comments_fear": med_fear1_com,
            "mean_comments_nonfear": round(mean_fear0_com, 2),
            "mean_comments_fear": round(mean_fear1_com, 2),
            "med_score_nonfear": med_fear0_scr,
            "med_score_fear": med_fear1_scr,
            "fe_log_comments_beta": round(float(res_com.params[0]), 4),
            "fe_log_comments_se": round(float(res_com.bse[0]), 4),
            "fe_log_comments_mult": round(math.exp(float(res_com.params[0])), 3),
            "fe_log_comments_ci": [
                round(math.exp(float(res_com.params[0] - 1.96 * res_com.bse[0])), 3),
                round(math.exp(float(res_com.params[0] + 1.96 * res_com.bse[0])), 3),
            ],
            "fe_log_comments_p": float(res_com.pvalues[0]),
            "fe_log_score_beta": round(float(res_scr.params[0]), 4),
            "fe_log_score_se": round(float(res_scr.bse[0]), 4),
            "fe_log_score_mult": round(math.exp(float(res_scr.params[0])), 3),
            "fe_log_score_p": float(res_scr.pvalues[0]),
            "by_community": eng_comm.to_dict(orient="records"),
        },
        "non_ai_core_authors": non_ai_core_authors,
        "comments_corpus": com_summary,
        "thread_echo_llm": thread_echo_llm,
        "migration_km_180d": km_df[km_df["day"] == 180].to_dict(orient="records") if "day" in km_df.columns else [],
    }


def main() -> None:
    t0 = time.time()
    df_all = build_enriched_corpus()
    df = df_all[df_all["llm_valid"] == 1].copy()
    for col in ["ai_related", "fear", "economic", "social", "everyday", "existential", "llm_personal", "llm_abstract"]:
        df[col] = df[col].astype("int64")
    print(f"Valid LLM rows: {len(df):,} / {len(df_all):,} ({len(df_all)-len(df)} NA errors)", flush=True)

    print("1. Computing Human Validation (LLM FP8 vs Keywords)...", flush=True)
    val_res = run_human_validation(df_all)

    print("2. Computing Monthly Trends, Kitagawa Shift-Share & Subreddit-Clustered GLMs...", flush=True)
    _, trend_res = compute_monthly_and_trends(df)

    print("3. Computing 1,000-Random-Placebo-Date Event Study on Daily LLM Fear...", flush=True)
    ev_res = run_event_study_placebo(df)

    print("4. Computing Real-World Labor Market & Search Econometrics (FRED + Google Trends)...", flush=True)
    mac_res = run_macro_econometrics(df)

    print("5. Computing 4-Domain Taxonomy & Personal vs Abstract Locus Evolution...", flush=True)
    tax_res = run_taxonomy_and_locus(df)

    print("6. Computing Engagement, Thread Echo & Within-Author Longitudinal Trajectories...", flush=True)
    eng_res = run_engagement_and_longitudinal(df)

    corpus_stats = json.loads((ROOT_DIR / "cache" / "v2" / "corpus_stats.json").read_text(encoding="utf-8"))

    summary = {
        "corpus": {
            "submissions_total": corpus_stats["submissions_total"],
            "comments_total": corpus_stats["comments_total"],
            "comments_clean": corpus_stats["comments_clean"],
            "comments_bot": corpus_stats["comments_bot"],
            "comments_deleted": corpus_stats["comments_deleted"],
            "homonym_filtered": corpus_stats["submissions_homonym_filtered"],
            "ctx_total": int(len(df_all)),
            "llm_valid": int(len(df)),
            "llm_errors_na": int(len(df_all) - len(df)),
            "llm_ai_related": int((df["ai_related"] == 1).sum()),
            "llm_fear": int((df["fear"] == 1).sum()),
            "llm_fear_pct_ctx": round(float(df["fear"].mean() * 100), 2),
            "llm_fear_pct_ai": round(float(df["fear"].sum() / (df["ai_related"] == 1).sum() * 100), 2),
            "kw_fear_s1": int(df["kw_anyfear"].sum()),
            "kw_fear_pct_ctx": round(float(df["kw_anyfear"].mean() * 100), 2),
            "llm_economic": int((df["economic"] == 1).sum()),
            "llm_social": int((df["social"] == 1).sum()),
            "llm_everyday": int((df["everyday"] == 1).sum()),
            "llm_existential": int((df["existential"] == 1).sum()),
            "llm_personal": int((df["llm_personal"] == 1).sum()),
            "llm_abstract": int((df["llm_abstract"] == 1).sum()),
        },
        "validation": val_res,
        "trends": trend_res,
        "event_study": ev_res,
        "macro": mac_res,
        "taxonomy_locus": tax_res,
        "engagement_longitudinal": eng_res,
    }

    out_json = HW4_DIR / "hw4_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL HW4 ANALYTICS COMPLETE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
