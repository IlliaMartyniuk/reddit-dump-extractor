"""Evaluate our Reddit AI-fear classifier on validation_final_200.csv (200 human-validated posts).

Column mapping:
  ai_related        -> ai_exp (explicit AI keyword filter) and ctx (full AI-context filter)
  fear              -> anyfear
  economic          -> econ
  social            -> social
  everyday          -> home
  existential       -> exist
  locus=="personal" -> locus_personal

Reports Precision, Recall, F1 (with 95% bootstrap CIs, B=2,000 resamples) and Confusion Matrix
(TP, FP, FN, TN) per dimension separately for:
  1. label_mode == "human_independent" (V001-V030, n = 30)
  2. All 200 posts (V001-V200, n = 200)
  3. label_mode == "llm_draft_human_reviewed" (V031-V200, n = 170)
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_V2_DIR = ROOT_DIR / "cache" / "v2"
VAL_CSV = ROOT_DIR / "validation_final_200.csv"

sys.path.insert(0, str(ROOT_DIR / "scripts"))
from corpus_processor import (
    FIRST_PERSON_RE,
    PERSONAL_EVENT_RE,
    compute_ai_disambiguation,
    compute_fears_and_frames,
)
from fix_data_and_calibration import clause_verify_row


def bootstrap_prf_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n = len(yt)
    rng = np.random.default_rng(seed)

    p0 = float(precision_score(yt, yp, zero_division=0))
    r0 = float(recall_score(yt, yp, zero_division=0))
    f0 = float(f1_score(yt, yp, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    acc0 = float((tp + tn) / max(n, 1))
    kap0 = float(cohen_kappa_score(yt, yp)) if (len(np.unique(yt)) > 1 and len(np.unique(yp)) > 1) else 0.0

    p_b = np.empty(n_boot, dtype=np.float64)
    r_b = np.empty(n_boot, dtype=np.float64)
    f_b = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        tp_b = int(np.sum((yt_b == 1) & (yp_b == 1)))
        fp_b = int(np.sum((yt_b == 0) & (yp_b == 1)))
        fn_b = int(np.sum((yt_b == 1) & (yp_b == 0)))
        p_val = tp_b / (tp_b + fp_b) if (tp_b + fp_b) > 0 else 0.0
        r_val = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0.0
        f_val = (2.0 * p_val * r_val / (p_val + r_val)) if (p_val + r_val) > 0 else 0.0
        p_b[b] = p_val
        r_b[b] = r_val
        f_b[b] = f_val

    return {
        "n": int(n),
        "support_pos": int(tp + fn),
        "pred_pos": int(tp + fp),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": p0,
        "precision_ci_low": float(np.percentile(p_b, 2.5)),
        "precision_ci_high": float(np.percentile(p_b, 97.5)),
        "recall": r0,
        "recall_ci_low": float(np.percentile(r_b, 2.5)),
        "recall_ci_high": float(np.percentile(r_b, 97.5)),
        "f1": f0,
        "f1_ci_low": float(np.percentile(f_b, 2.5)),
        "f1_ci_high": float(np.percentile(f_b, 97.5)),
        "accuracy": acc0,
        "cohen_kappa": kap0,
    }


def run_human_validation() -> pd.DataFrame:
    v200 = pd.read_csv(VAL_CSV)
    v200["sub_low"] = v200["subreddit"].astype(str).str.lower().str.strip()

    # Load full selftext from output/RS_<month>.csv by exact matched Reddit id
    full_texts = {}
    for month, grp in v200.groupby("month"):
        rs_files = glob.glob(str(ROOT_DIR / "output" / "*" / f"RS_{month}.csv")) + glob.glob(
            str(ROOT_DIR / "output" / f"RS_{month}.csv")
        )
        rs = pd.read_csv(rs_files[0], usecols=["id", "title", "selftext"], dtype=str, low_memory=False)
        rs_sub = rs[rs["id"].isin(set(grp["id"].astype(str)))]
        for _, r in rs_sub.iterrows():
            full_texts[str(r["id"])] = str(r["selftext"]) if pd.notna(r["selftext"]) else ""

    v200["selftext_full"] = [
        full_texts.get(str(i), str(t) if pd.notna(t) else "")
        for i, t in zip(v200["id"], v200["text (first 1500 chars)"])
    ]
    texts_s = (v200["title"].fillna("") + " " + v200["selftext_full"].fillna("")).str.strip()

    ai_exp_arr = np.zeros(len(v200), dtype=bool)
    ctx_arr = np.zeros(len(v200), dtype=bool)
    raw_ai_arr = np.zeros(len(v200), dtype=bool)
    is_core_arr = np.zeros(len(v200), dtype=bool)

    for month, grp in v200.groupby("month"):
        idxs = grp.index.to_numpy()
        d = compute_ai_disambiguation(texts_s.iloc[idxs], v200["sub_low"].iloc[idxs], str(month))
        ai_exp_arr[idxs] = d["ai_exp"]
        ctx_arr[idxs] = d["ctx"]
        raw_ai_arr[idxs] = d["raw_ai"]
        is_core_arr[idxs] = d["is_ai_core"]

    # Stage-1 Two-Tier Classifier (pipeline ctx-gated and ungated)
    ff_ctx = compute_fears_and_frames(texts_s, ctx_arr)
    fp = texts_s.str.contains(FIRST_PERSON_RE, regex=True).to_numpy(dtype=bool)
    pe = texts_s.str.contains(PERSONAL_EVENT_RE, regex=True).to_numpy(dtype=bool)
    locus_personal_s1 = ff_ctx["anyfear"] & fp & pe

    # Stage-2 Clause-Verified Classifier
    cv_rows = [
        clause_verify_row(str(t or ""), str(b or ""), bool(ic))
        for t, b, ic in zip(v200["title"], v200["selftext_full"], is_core_arr)
    ]
    cv_df = pd.DataFrame(cv_rows)
    s2_econ = ff_ctx["econ"] & cv_df["econ"].to_numpy(dtype=bool)
    s2_social = ff_ctx["social"] & cv_df["social"].to_numpy(dtype=bool)
    s2_home = ff_ctx["home"] & cv_df["home"].to_numpy(dtype=bool)
    s2_exist = ff_ctx["exist"] & cv_df["exist"].to_numpy(dtype=bool)
    s2_anyfear = s2_econ | s2_social | s2_home | s2_exist
    s2_locus_personal = s2_anyfear & fp & pe

    v200["human_locus_personal"] = (v200["locus"].astype(str).str.lower().str.strip() == "personal").astype(int)
    v200["pred_ai_exp"] = ai_exp_arr.astype(int)
    v200["pred_ctx"] = ctx_arr.astype(int)
    v200["pred_anyfear"] = ff_ctx["anyfear"].astype(int)
    v200["pred_econ"] = ff_ctx["econ"].astype(int)
    v200["pred_social"] = ff_ctx["social"].astype(int)
    v200["pred_home"] = ff_ctx["home"].astype(int)
    v200["pred_exist"] = ff_ctx["exist"].astype(int)
    v200["pred_locus_personal"] = locus_personal_s1.astype(int)

    v200["pred_s2_anyfear"] = s2_anyfear.astype(int)
    v200["pred_s2_econ"] = s2_econ.astype(int)
    v200["pred_s2_social"] = s2_social.astype(int)
    v200["pred_s2_home"] = s2_home.astype(int)
    v200["pred_s2_exist"] = s2_exist.astype(int)
    v200["pred_s2_locus_personal"] = s2_locus_personal.astype(int)

    v200.to_parquet(CACHE_V2_DIR / "human_validation_200_posts.parquet", index=False)

    subsets = [
        ("human_independent (V001-V030, n=30)", (v200["label_mode"] == "human_independent").to_numpy()),
        ("all_200 (V001-V200, n=200)", np.ones(len(v200), dtype=bool)),
        ("llm_draft_human_reviewed (V031-V200, n=170)", (v200["label_mode"] == "llm_draft_human_reviewed").to_numpy()),
    ]

    dim_specs = [
        ("ai_related", "ai_exp (AI keyword filter)", "ai_related", "pred_ai_exp", "Stage-1 Keyword Filter"),
        ("ai_related_ctx", "ctx (AI keyword or AI-core sub)", "ai_related", "pred_ctx", "Stage-1 Context Filter"),
        ("fear -> anyfear", "anyfear", "fear", "pred_anyfear", "Stage-1 Two-Tier"),
        ("economic -> econ", "econ", "economic", "pred_econ", "Stage-1 Two-Tier"),
        ("social -> social", "social", "social", "pred_social", "Stage-1 Two-Tier"),
        ("everyday -> home", "home", "everyday", "pred_home", "Stage-1 Two-Tier"),
        ("existential -> exist", "exist", "existential", "pred_exist", "Stage-1 Two-Tier"),
        ("locus=='personal' -> locus_personal", "locus_personal", "human_locus_personal", "pred_locus_personal", "Stage-1 Two-Tier"),
        ("fear -> anyfear (Stage-2)", "anyfear_s2", "fear", "pred_s2_anyfear", "Stage-2 Clause-Verified"),
        ("economic -> econ (Stage-2)", "econ_s2", "economic", "pred_s2_econ", "Stage-2 Clause-Verified"),
        ("social -> social (Stage-2)", "social_s2", "social", "pred_s2_social", "Stage-2 Clause-Verified"),
        ("everyday -> home (Stage-2)", "home_s2", "everyday", "pred_s2_home", "Stage-2 Clause-Verified"),
        ("existential -> exist (Stage-2)", "exist_s2", "existential", "pred_s2_exist", "Stage-2 Clause-Verified"),
        ("locus=='personal' -> locus_personal (Stage-2)", "locus_personal_s2", "human_locus_personal", "pred_s2_locus_personal", "Stage-2 Clause-Verified"),
    ]

    rows = []
    for subset_label, mask in subsets:
        sub_df = v200[mask]
        for mapping_label, dim_code, human_col, pred_col, clf_stage in dim_specs:
            yt = sub_df[human_col].to_numpy(dtype=int)
            yp = sub_df[pred_col].to_numpy(dtype=int)
            res = bootstrap_prf_ci(yt, yp, n_boot=2000, seed=42)
            rows.append({
                "subset": subset_label,
                "classifier": clf_stage,
                "dimension": mapping_label,
                "dim_code": dim_code,
                **res,
            })

    df_metrics = pd.DataFrame(rows)
    df_metrics.to_parquet(CACHE_V2_DIR / "human_validation_200_metrics.parquet", index=False)

    # Also update validation_summary.json with honest human_validation_200 summary
    vs_path = CACHE_V2_DIR / "validation_summary.json"
    vs = json.loads(vs_path.read_text(encoding="utf-8")) if vs_path.exists() else {}
    vs["human_validation_method"] = (
        "V001–V030 labelled independently by a human annotator; V031–V200 pre-labelled by an LLM (Claude) and reviewed/corrected by the same human."
    )
    vs["rule_based_protocol_note"] = (
        "a1 and a2 in annotated_submissions_900.csv and annotated_comments_300.csv are two automated rule-based annotators (never human annotators)."
    )
    vs["human_validation_200"] = df_metrics.to_dict(orient="records")
    vs_path.write_text(json.dumps(vs, indent=2), encoding="utf-8")

    for sub_lbl in ["human_independent (V001-V030, n=30)", "all_200 (V001-V200, n=200)"]:
        print(f"\n=== {sub_lbl} ===")
        dsub = df_metrics[(df_metrics["subset"] == sub_lbl) & (df_metrics["classifier"].str.startswith("Stage-1"))]
        for _, r in dsub.iterrows():
            print(
                f"  {r['dimension']:36s} | TP={r['tp']:3d} FP={r['fp']:2d} FN={r['fn']:2d} TN={r['tn']:3d} | "
                f"P={r['precision']:.3f} [{r['precision_ci_low']:.3f},{r['precision_ci_high']:.3f}] | "
                f"R={r['recall']:.3f} [{r['recall_ci_low']:.3f},{r['recall_ci_high']:.3f}] | "
                f"F1={r['f1']:.3f} [{r['f1_ci_low']:.3f},{r['f1_ci_high']:.3f}]"
            )
    return df_metrics


if __name__ == "__main__":
    run_human_validation()
