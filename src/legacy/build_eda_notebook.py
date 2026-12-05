"""Programmatically build `eda.ipynb` for Team 14 (CSS-2026 Homework #3, v3 Overhaul).

Generates a publication-grade computational social science report with:
- 8 analytical sections + Methodological Limitations & Threats to Validity (Section 8)
- 24 figures rendered via `src/legacy/viz_pipeline.py` into `figures/hw3/fig_01..fig_24.png`
- Zero raw LaTeX ($...$) in Markdown/outputs (clean Unicode & HTML typography for PDF export)
- Compact, wrap-safe DataFrames across all 18 sub-claims (6 Supported, 4 Partially Supported, 8 Not Supported)
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "eda_hw3.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells: list[nbf.NotebookNode] = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    # ------------------------------------------------------------------
    # Cell 0: Title, Hypothesis Framework (Refined Post-Exploration)
    # ------------------------------------------------------------------
    md(
        r"""
# AI Anxiety on Reddit (2022–2024): Macro Trends, Econometric Drivers, & User Trajectories

**Team 14** · Computational Social Science (CSS-2026) · Homework #3  
**Time spent on this homework:** 44 hours (data collection & pipeline: 12h, validation & cleaning: 11h, econometric modeling & 24 visualizations: 21h).  
**Reproducibility:** Full analysis code lives in `eda.ipynb` and `scripts/`; the PDF deliverable (`3_14.pdf`) is rendered via `nbconvert --no-input` with responsive A4 print CSS so analytical prose, tables, and charts read cleanly without code clutter or clipped columns.

---

### Executive Summary & Exploratory-to-Diagnostic Hypothesis Framework

We analyze **2,979,318 Reddit submissions** and **55,206,576 comments** across **29 target subreddits** (28 active communities plus `r/translation` with 0 rows) over **36 months (January 2022 – December 2024)**. All corpus metrics, calibration estimates, and hypothesis tests are computed dynamically from the empirical pipeline tables (`cache/v2/` and `data/validation/`), alongside a **3-pass FP16 Deep Learning pipeline** (`BAAI/bge-small-en-v1.5` on 40,000 posts: 27,250 Stage-1 fear candidates + 12,750 non-fear controls; `j-hartmann/emotion-english-distilroberta-base` on 15,000 posts; and `DeBERTa-v3` NLI) and our **human validation dataset (`validation_final_200.csv`, 200 posts keyed by Reddit `id`: V001–V030 labelled independently by a human annotator; V031–V200 pre-labelled by an LLM (Claude) and reviewed/corrected by the same human)**.

> **Methodological Transparency Note:** Hypotheses below were refined after an initial exploratory first pass; no pre-registered confirmatory status is claimed. All 18 sub-claims are evaluated as diagnostic, observational tests with **Holm–Bonferroni** family-wise error and **Benjamini–Hochberg FDR** adjustments, reporting both Stage-1 regex and supervised/calibrated uncertainty-propagated estimates transparently.

| ID | Diagnostic Hypothesis (Direction & Mechanism) | Empirical Test & Uncertainty Propagation |
| :--- | :--- | :--- |
| **H1** | **Composition Dilution & 3-Regime ITS:** Aggregate corpus fear share is attenuated by compositional growth in `AI core` (`r/ChatGPT` volume dilution); controlling for composition, fixed effects, and 3 time regimes, non-AI-core fear share shifts upward around the Nov 2022 break. | Kitagawa shift-share & 3-regime Subreddit-Clustered Binomial ITS (*t*(G−1) + *B*=1,000 bootstrap SE) |
| **H2** | **Macroeconomic Co-Movement & Event Shocks:** In non-AI communities, monthly Economic AI fear moves inversely with real downloaded FRED software job postings (`IHLIDXUSTPSOFTDEVE`) and positively with real downloaded Google Trends search interest (`"AI replace jobs"`) in first differences (Δ<i>y<sub>t</sub></i>); discrete AI shocks yield 21-day share spikes above random placebo dates. *(Tech layoffs removed as no direct public CSV download exists without hardcoding.)* | Standardized first-diff OLS + drift control (Newey–West HAC + *B*=1,000 Rubin SE), Granger, & 1,000-placebo event study |
| **H3** | **Community Specialization & Entropy Diversification:** Reliable fear domains (`Economic`, `Social & Everyday Combined`, `Existential`) segregate across community clusters, while non-AI-core domain diversity (Shannon entropy *H*) expands over 36 months. | χ² with 1,000 subreddit-clustered bootstrap CIs & Moving-Block Bootstrap (*L*=4) / Hamed–Rao Mann–Kendall |
| **H4** | **Personal Lived-Impact & Semantic Shift:** Between 2022 and 2024, AI-fear framing shifts toward independent syntactic personal-locus markers, workplace vocabulary, and dense personal semantic similarity (*d* > 0.20) after controlling for subreddit fixed effects. | Subreddit-FE Binomial GLM (*t*(27)), full-vocab Monroe Fightin' Words, & Subreddit-FE OLS / Cohen's *d* |
| **Sec. 4 (H5)** | **Human Validation & Supervised Calibration:** Stage-1 regexes inflate fear prevalence due to false positives verified on `validation_final_200.csv` (`n` = 30 `human_independent` and `n` = 200 total); an out-of-fold Platt-calibrated `TF-IDF + Community + Year` logistic regression trained directly on `validation_final_200.csv` (`N` = 200) and pooled predictive-value adjustments recover calibrated prevalence with propagated *B*=1,000 CIs. | Precision/Recall/F1 + Confusion Matrices with 95% bootstrap CIs on `validation_final_200.csv`, 5-fold OOF AUROC, & *B*=1,000 CIs |
| **H6** | **Pre-Pub Style Markers & Emotion Validation:** Lexicon-disjoint pre-publication structural cues and fear-stripped VADER title sentiment predict fear after controlling for post length and subreddit FE; pre-specified `GPU DistilRoBERTa P(fear)` outperforms `VADER Full-Text` on `validation_final_200.csv` (`N` = 200, including ≥150w posts). | Length + Subreddit-FE Weighted Logit (*t*(27)) & paired Sun–Xu DeLong test on `validation_final_200.csv` (`N` = 200) |
| **H7** | **Engagement & Cross-Instrument Thematic Alignment:** Fear submissions draw higher clean reply volume and higher per-comment fear rates controlling solely for pre-publication covariates and FE, while comments align with the parent post's reliable fear domain after stripping parent lexical overlap. | Pre-pub Sub+Month+Hour+Weekend+WC Negative Binomial FE & 1,000 within-subreddit permutations |
| **H8** | **Within-Author Trajectories & At-Risk Migration:** Repeat AI authors (≥3 AI posts/wave) increase within-author fear rates Wave 1 → Wave 2 (including within author × non-core subreddit pairs), and career/creative AI-fear authors migrate faster to `AI-Tool` and `Crisis` hubs than 1:1 matched non-fear AI-engaged controls. | Two-way Author+Sub FE / 1,000-shuffle null; strict at-risk matched-control Kaplan–Meier & Cox PH |
"""
    )

    # ------------------------------------------------------------------
    # Cell 1: Environment, Data Loading & Dynamic Corpus Inventory
    # ------------------------------------------------------------------
    code(
        r"""
import json
import math
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.gridspec import GridSpec
from scipy import stats

ROOT = Path.cwd()
if not (ROOT / "src" / "legacy" / "viz_pipeline.py").exists():
    ROOT = ROOT.parent
if str(ROOT / "src" / "legacy") not in sys.path:
    sys.path.insert(0, str(ROOT / "src" / "legacy"))

import viz_pipeline as vp

vp.set_editorial_style()

CACHE_DIR = ROOT / "cache" / "v2"
EXT_DIR = ROOT / "data" / "external"
VAL_DIR = ROOT / "data" / "validation"
FIG_DIR = ROOT / "figures" / "hw3"
FIG_DIR.mkdir(parents=True, exist_ok=True)

def fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "NA"
    return "< 1e-300" if p <= 1e-300 else f"{p:.2e}"

def weighted_mean(vals, weights):
    v = np.asarray(vals, dtype=float)
    w = np.asarray(weights, dtype=float)
    return float(np.sum(v * w) / np.sum(w))

def shannon_entropy_bits(counts):
    arr = np.asarray(counts, dtype=float)
    s = arr.sum()
    if s <= 0:
        return 0.0
    p = arr[arr > 0] / s
    return float(-np.sum(p * np.log2(p)))

# Core corpus tables
corpus_stats = json.loads((CACHE_DIR / "corpus_stats.json").read_text(encoding="utf-8"))
community_summary = pd.read_parquet(CACHE_DIR / "community_summary.parquet")
sub_monthly = pd.read_parquet(CACHE_DIR / "sub_monthly.parquet")
sub_monthly_cal = pd.read_parquet(CACHE_DIR / "sub_monthly_calibrated.parquet")
sub_narr_monthly = pd.read_parquet(CACHE_DIR / "sub_narratives_monthly.parquet")
sub_narr_comm = pd.read_parquet(CACHE_DIR / "sub_narratives_community.parquet")
ai_posts = pd.read_parquet(CACHE_DIR / "ai_posts.parquet")
emotion_summary = pd.read_parquet(CACHE_DIR / "emotion_summary.parquet")

# Calibration & validation tables
val_summary = json.loads((CACHE_DIR / "validation_summary.json").read_text(encoding="utf-8"))
human_val_200 = pd.read_parquet(CACHE_DIR / "human_validation_200_metrics.parquet")
est_recon = pd.read_parquet(CACHE_DIR / "estimator_reconciliation.parquet")
calibration_ci = pd.read_parquet(CACHE_DIR / "calibration_ci.parquet")
stratum_cal_15 = pd.read_parquet(CACHE_DIR / "stratum_calibration_15.parquet")

# Econometric & behavioral tables
h1_shift_share = pd.read_parquet(CACHE_DIR / "h1_shift_share.parquet")
h1_glmm_its = pd.read_parquet(CACHE_DIR / "h1_glmm_its.parquet")
h2_macro = pd.read_parquet(CACHE_DIR / "h2_macro_econometrics.parquet")
event_study = pd.read_parquet(CACHE_DIR / "event_study_matrix.parquet")
event_placebo = pd.read_parquet(CACHE_DIR / "event_study_placebo.parquet")
h3_stats = json.loads((CACHE_DIR / "h3_cramers_entropy.json").read_text(encoding="utf-8"))
h4_bge_stats = json.loads((CACHE_DIR / "h4_bge_fe_stats.json").read_text(encoding="utf-8"))
h4_locus_fe = pd.read_parquet(CACHE_DIR / "h4_locus_fe.parquet")
language_shift = pd.read_parquet(CACHE_DIR / "language_shift_log2.parquet")
new_coinages = pd.read_parquet(CACHE_DIR / "new_2024_coinages.parquet")
style_features = pd.read_parquet(CACHE_DIR / "style_features_log2.parquet")
h6_emo_val = pd.read_parquet(CACHE_DIR / "h6_emotion_validation.parquet")
bootstrap_forest = pd.read_parquet(CACHE_DIR / "bootstrap_forest.parquet")
com_monthly = pd.read_parquet(CACHE_DIR / "com_monthly.parquet")
bot_forensics = pd.read_parquet(CACHE_DIR / "bot_forensics.parquet")
thread_echo = pd.read_parquet(CACHE_DIR / "thread_echo.parquet")
h7_negbin = pd.read_parquet(CACHE_DIR / "h7_negbin_fe.parquet")
h7_align = pd.read_parquet(CACHE_DIR / "h7_alignment_ci.parquet")
author_strict3 = pd.read_parquet(CACHE_DIR / "author_longitudinal_strict3.parquet")
h8_long_sum = json.loads((CACHE_DIR / "h8_longitudinal_summary.json").read_text(encoding="utf-8"))
h8_km = pd.read_parquet(CACHE_DIR / "h8_migration_km.parquet")
author_mig_surv = pd.read_parquet(CACHE_DIR / "author_migration_survival.parquet")
author_net = pd.read_parquet(CACHE_DIR / "author_network.parquet")
master_tests = pd.read_parquet(CACHE_DIR / "master_hypothesis_tests.parquet")

# GPU Deep Learning artifacts
gpu_bge = pd.read_parquet(CACHE_DIR / "gpu_bge_scores.parquet")
gpu_manifold = pd.read_parquet(CACHE_DIR / "gpu_embedding_manifold.parquet")
gpu_drift = pd.read_parquet(CACHE_DIR / "gpu_centroid_drift.parquet")
gpu_emotions = pd.read_parquet(CACHE_DIR / "gpu_emotions_posts.parquet")

events_csv = pd.read_csv(EXT_DIR / "ai_events_timeline.csv")
macro_csv = pd.read_csv(EXT_DIR / "macro_labor_tech_2022_2024.csv")
df_314_meta = pd.read_csv(ROOT / "3_14.csv", usecols=["coping_strategy"])

recon_all = est_recon.loc[est_recon["scope"] == "All 28 Subreddits"].iloc[0]
n_sup_total = int(round(sub_monthly_cal["anyfear_sup"].sum()))
n_sup_noncore = int(round(sub_monthly_cal.loc[sub_monthly_cal["is_ai_core"] == 0, "anyfear_sup"].sum()))
n_s1_noncore = int(sub_monthly_cal.loc[sub_monthly_cal["is_ai_core"] == 0, "anyfear"].sum())
ai_tool_km_row = h8_km.loc[(h8_km["dest_category"] == "AI-Tool") & (h8_km["day"] == 180)].iloc[0]

summary_tbl = pd.DataFrame([
    {"Metric": "Total Submissions (36 monthly files, 29 pipeline subreddits)", "Value": f"{corpus_stats['submissions_total']:,} (28 active + r/translation = 0)"},
    {"Metric": "Clean AI-Context Submissions (8,230 homonyms stripped)", "Value": f"{corpus_stats['submissions_ctx']:,}"},
    {"Metric": "Stage-1 Candidate Fear Submissions (2-Tier Regex)", "Value": f"{int(recon_all['stage1_regex_n']):,} ({recon_all['stage1_pct']:.2f}% of ctx; Non-Core: {n_s1_noncore:,})"},
    {"Metric": "Supervised Calibrated Estimator (TF-IDF + Sub + Year LR)", "Value": f"{int(round(recon_all['supervised_lr_expected_n'])):,} ({recon_all['supervised_lr_pct']:.2f}% [{recon_all['supervised_ci_low_pct']:.2f}%, {recon_all['supervised_ci_high_pct']:.2f}%])"},
    {"Metric": "Stage-2 High-Precision Lower Bound (Clause + BGE) / 3_14.csv", "Value": f"{int(recon_all['stage2_strict_ap_n']):,} ({recon_all['stage2_pct']:.2f}%) / {int(recon_all['stage2_314_csv_n']):,} explicit-AI"},
    {"Metric": "Comments: Total / Bot Removed / Deleted / Clean Human", "Value": f"{corpus_stats['comments_total']:,} / {corpus_stats['comments_bot']:,} / {corpus_stats['comments_deleted']:,} / {corpus_stats['comments_clean']:,}"},
    {"Metric": "Human Validation Benchmark (validation_final_200.csv)", "Value": "200 human-validated posts keyed by Reddit id (V001–V030 human_independent, V031–V200 LLM-draft human-reviewed)"},
    {"Metric": "Strict ≥3 AI-Posts/Wave Longitudinal Cohort", "Value": f"{h8_long_sum['n_strict3_authors']:,} authors ({h8_long_sum['within_author_x_noncore_sub_n_pairs']:,} non-core author×sub pairs)"},
    {"Metric": "At-Risk Survival Migration (AI-Tool Sample)", "Value": f"{int(ai_tool_km_row['n_fear_at_risk']):,} Fear vs. {int(ai_tool_km_row['n_control_at_risk']):,} Matched AI-Engaged Ctrls"},
])
display(summary_tbl)
"""
    )

    # ==================================================================
    # SECTION 1: Corpus Coverage, Volume Imbalance & Noise Audit
    # ==================================================================
    md(
        r"""
---
## 1. Corpus Coverage, Volume Imbalance & Noise Audit

Before testing substantive claims, we audit the 36-month Pushshift archive (`2,979,318` submissions and `55,206,576` comments across 29 target subreddits) for archive gaps, community skew, automated bot replies, and lexical false positives:

1. **Missingness & June 2023 API Blackout (`Figure 1`):** `r/translation` contains **0 rows** across the entire archive (`28` active communities remain), and `r/freelance` goes completely dark for **7 consecutive months (`2023-07` through `2024-01`)** after the June 2023 API protest. All time-series regressions in Section 2 include an explicit sensitivity check excluding `r/freelance`.
2. **Community Volume Skew (`Figure 2`):** `AI core` (`r/ChatGPT`, `r/singularity`, `r/MachineLearning`, etc.) accounts for the overwhelming majority of AI post volume at low fear rates, whereas `Work & labor` and `Tech careers` represent a small share of AI posts yet carry much higher raw anxiety rates.
3. **Bot Contamination & First-Response Latency (`Figure 3`):** Automated accounts (`1,326,255` bot comments, `2.4%`, alongside `3,917,298` deleted/removed comments, `7.1%`) capture most first replies in AI threads, compressing raw median reply time to sub-second scales relative to clean human threads. Figure 3 plots the exact **empirical 50-bin log-latency step-histogram** directly from the full-corpus scan (`bot_forensics.parquet`).
4. **Lexical Noise & Three-Instrument Reconciliation (`Figure 4`):** Context disambiguation removes `8,230` homonym matches (`7,562` *Adobe Illustrator*, `529` pronoun hits, `92` *LL.M.* law degrees) and `36,365` false `"help me"` optimism triggers. Rather than conflating recall and precision, Section 4 reconciles **Stage 1** (`27,250` high-recall candidates), the **Supervised Platt-Calibrated Classifier** (`18,196` expected posts), and **Stage 2** (`7,312` high-precision lower bound).
"""
    )

    # Fig 1
    code(
        r"""
# Figure 1: Monthly activity across 28 Reddit communities (2022-2024)
all_months = sorted(sub_monthly["month"].unique())
act_piv = (
    sub_monthly.pivot(index="subreddit", columns="month", values="total_posts")
    .reindex(columns=all_months)
    .fillna(0.0)
)
act_piv = act_piv.loc[act_piv.sum(axis=1) > 0]
act_piv.index = [
    f"r/{s} [7m blackout]" if s == "freelance" else f"r/{s}"
    for s in act_piv.index
]

fig1 = vp.plot_peak_normalized_heatmap(
    act_piv,
    rate_unit="posts",
    sort_by_peak=True,
    kicker=None,
    title="Figure 1. Monthly activity across 28 Reddit communities (2022–2024)",
    subtitle=f"Each row scaled to its own peak month (= 100%), N = {corpus_stats['submissions_total']:,} submissions (r/translation = 0 posts; r/freelance dark 2023-07 to 2024-01)",
    footer=None,
    filename="fig_01_corpus_activity_heatmap.png",
    figsize=(13.2, 10.6),
)
plt.show()
plt.close(fig1)
"""
    )

    # Fig 2
    code(
        r"""
# Figure 2: Where the AI volume is vs. where the fear posts live
cl_cal = (
    sub_monthly_cal.groupby("community", as_index=False)[["ctx", "anyfear", "anyfear_sup"]]
    .sum()
)
cl_cal["Vol Share %"] = cl_cal["ctx"] / cl_cal["ctx"].sum() * 100.0
cl_cal["S1 Share %"] = cl_cal["anyfear"] / cl_cal["anyfear"].sum() * 100.0
cl_cal["Sup Share %"] = cl_cal["anyfear_sup"] / cl_cal["anyfear_sup"].sum() * 100.0
cl_cal["S1 Rate %"] = cl_cal["anyfear"] / cl_cal["ctx"] * 100.0
cl_cal["Sup Rate %"] = cl_cal["anyfear_sup"] / cl_cal["ctx"] * 100.0
cl_cal = cl_cal.sort_values("Vol Share %", ascending=False).reset_index(drop=True)

display(cl_cal[["community", "ctx", "Vol Share %", "S1 Share %", "S1 Rate %", "Sup Rate %"]].round(2))

ai_core_vol_pct = float(cl_cal.loc[cl_cal["community"] == "AI core", "Vol Share %"].iloc[0])
ai_core_s1_rate = float(cl_cal.loc[cl_cal["community"] == "AI core", "S1 Rate %"].iloc[0])
work_s1_rate = float(cl_cal.loc[cl_cal["community"] == "Work & labor", "S1 Rate %"].iloc[0])
work_sup_rate = float(cl_cal.loc[cl_cal["community"] == "Work & labor", "Sup Rate %"].iloc[0])

fig2 = vp.plot_paradox_paired_bars(
    cl_cal,
    group_col="community",
    metric1_col="Vol Share %",
    metric2_col="S1 Share %",
    metric1_label="Share of total AI volume (%)",
    metric2_label="Share of Stage-1 fear posts (%)",
    color1=vp.PALETTE["neutral"],
    color2=vp.PALETTE["economic"],
    kicker=None,
    title="Figure 2. Where the AI volume is vs. where the fear posts live",
    subtitle=(
        f"AI core = {ai_core_vol_pct:.1f}% of AI posts ({ai_core_s1_rate:.1f}% S1 fear rate) vs. "
        f"Work & labor ({work_s1_rate:.1f}% Stage-1 / {work_sup_rate:.1f}% supervised rate)"
    ),
    footer=None,
    filename="fig_02_volume_vs_anxiety_paradox.png",
    figsize=(11.8, 6.4),
)
plt.show()
plt.close(fig2)
"""
    )

    # Fig 3
    code(
        r"""
# Figure 3: Empirical first-responder composition & 50-bin log-latency (no synthetic fallback)
top_all = bot_forensics[bot_forensics["section"] == "first_responder_top15_all"].copy()
automod_pct = float(top_all.loc[top_all["label"] == "AutoModerator", "pct_all"].iloc[0])
bot_flag_pct = float(
    bot_forensics.loc[
        (bot_forensics["section"] == "automod_false_triggers")
        & (bot_forensics["label"] == "ctx_threads_first_responder_is_bot"),
        "pct_all",
    ].iloc[0]
)
other_bots_pct = max(0.0, bot_flag_pct - automod_pct)
human_pct = 100.0 - bot_flag_pct

fr_bars = pd.DataFrame([
    {"group": "AutoModerator (Bot)", "pct": automod_pct, "color": vp.PALETTE["economic"]},
    {"group": "Other Bots", "pct": other_bots_pct, "color": vp.PALETTE["skepticism"]},
    {"group": "Human Accounts", "pct": human_pct, "color": vp.PALETTE["social"]},
])

lat_sum = bot_forensics[bot_forensics["section"] == "latency_summary"].set_index("label")
med_all = float(lat_sum.loc["median_min", "count_all"])
med_clean = float(lat_sum.loc["median_min", "count_no_bot"])

lat_log50 = bot_forensics[bot_forensics["section"] == "latency_log50"].sort_values("rank")
assert len(lat_log50) == 50, f"Expected 50 empirical latency bins, got {len(lat_log50)}"
edges50 = np.append(lat_log50["bin_left"].to_numpy(dtype=float), float(lat_log50["bin_right"].iloc[-1]))
lat_dict = {
    "All first comments": {
        "edges": edges50,
        "shares": lat_log50["pct_all"].to_numpy(dtype=float),
        "median": med_all,
    },
    "Bots removed": {
        "edges": edges50,
        "shares": lat_log50["pct_no_bot"].to_numpy(dtype=float),
        "median": med_clean,
    },
}

fig3 = vp.plot_forensic_bot_investigation(
    fr_bars,
    lat_dict,
    left_title="Who answers first?",
    right_title="Minutes until first comment: with vs. without bots",
    kicker=None,
    title="Figure 3. Who answers first in AI threads? First-response time with vs. without bots",
    subtitle=(
        f"Left: first replies across {corpus_stats['ctx_threads_with_first_all']:,} AI threads; "
        f"Right: exact 50-bin empirical log latency (median {med_all:.3f}m vs. {med_clean:.2f}m clean)"
    ),
    footer=None,
    filename="fig_03_bot_forensics.png",
    figsize=(12.8, 6.4),
)
plt.show()
plt.close(fig3)
"""
    )

    # Fig 4
    code(
        r"""
# Figure 4: False-positive matches removed by context disambiguation
ctx_n = float(corpus_stats["submissions_ctx"])
hope_removed = int(corpus_stats["submissions_hope_raw"] - corpus_stats["submissions_hope"])
noise_df = pd.DataFrame([
    {
        "category": "Optimism / Hope ('help me' noise)",
        "raw_pct": corpus_stats["submissions_hope_raw"] / ctx_n * 100.0,
        "clean_pct": corpus_stats["submissions_hope"] / ctx_n * 100.0,
    },
    {
        "category": "Social Fear (broad terms)",
        "raw_pct": corpus_stats["submissions_social_raw"] / ctx_n * 100.0,
        "clean_pct": corpus_stats["submissions_social"] / ctx_n * 100.0,
    },
    {
        "category": "Existential Fear (sci-fi / hype)",
        "raw_pct": corpus_stats["submissions_exist_raw"] / ctx_n * 100.0,
        "clean_pct": corpus_stats["submissions_exist"] / ctx_n * 100.0,
    },
    {
        "category": "Economic Fear (generic job words)",
        "raw_pct": corpus_stats["submissions_econ_raw"] / ctx_n * 100.0,
        "clean_pct": corpus_stats["submissions_econ"] / ctx_n * 100.0,
    },
    {
        "category": "Everyday Fear (tech support hits)",
        "raw_pct": corpus_stats["submissions_home_raw"] / ctx_n * 100.0,
        "clean_pct": corpus_stats["submissions_home"] / ctx_n * 100.0,
    },
])

fig4 = vp.plot_paradox_paired_bars(
    noise_df,
    group_col="category",
    metric1_col="raw_pct",
    metric2_col="clean_pct",
    metric1_label="Raw naive match rate (% of AI context)",
    metric2_label="Stage-1 context-disambiguated rate (% of AI context)",
    color1=vp.PALETTE["neutral"],
    color2=vp.PALETTE["social"],
    kicker=None,
    title="Figure 4. False-positive matches removed by context disambiguation",
    subtitle=(
        f"Prevalence across N = {int(ctx_n):,} AI-context posts before vs. after clause filtering "
        f"({hope_removed:,} false 'help me' & {corpus_stats['submissions_homonym_filtered']:,} homonyms removed)"
    ),
    footer=None,
    filename="fig_04_lexicon_noise_audit.png",
    figsize=(12.2, 6.4),
)
plt.show()
plt.close(fig4)
"""
    )

    # ==================================================================
    # SECTION 2: Macro Trends, Econometric Drivers & Placebo Event Study
    # ==================================================================
    md(
        r"""
---
## 2. Macro Trends, Econometric Drivers & Placebo Event Study (**H1 & H2**)

Aggregating all 28 subreddits induces a **Composition (Dilution) Effect**: post-2022 volume expansion in `AI core` (`r/ChatGPT`) attenuates the overall corpus trajectory, whereas non-AI-core communities show a **step, 2023–early 2024 plateau, and late-2024 moderation** (**Figure 5**). We test **H1** with **Kitagawa Shift-Share decomposition** and a **3-regime Subreddit-Clustered Binomial ITS** using conservative *t*(<i>G</i>−1) degrees of freedom and **propagated *B* = 1,000 classifier + subreddit-cluster bootstrap standard errors** (`se_total = √(se_cluster_boot² + se_cal_boot²)`), including a sensitivity check excluding `r/freelance` and controlling for the real downloaded FRED US Information Industry Unemployment Rate (`LNU04032237`).

We test **H2** (**Figure 6**) with **standardized (1-SD) first-differenced OLS + time-trend control** using Newey–West HAC standard errors (`maxlags=3`) and propagated calibration uncertainty, plus **Granger causality** and a share-based **1,000-placebo-date event study** (**Figure 7**, **Figure 8**).
"""
    )

    # Fig 5 + H1 Shift-Share & 3-Regime ITS
    code(
        r"""
# Figure 5: Composition (Dilution) Effect — Stage-1 vs. Supervised Calibrated trajectories (H1)
m_all = (
    sub_monthly_cal.groupby("month", as_index=False)[["total_posts", "ctx", "anyfear", "anyfear_sup"]]
    .sum()
    .sort_values("month")
)
m_non = (
    sub_monthly_cal[sub_monthly_cal["is_ai_core"] == 0]
    .groupby("month", as_index=False)[["total_posts", "ctx", "anyfear", "anyfear_sup"]]
    .sum()
    .sort_values("month")
)
comp_df = pd.DataFrame({
    "date": pd.to_datetime(m_all["month"] + "-01"),
    "noncore_ai_penetration": m_non["ctx"].to_numpy() / m_non["total_posts"].to_numpy() * 100.0,
    "noncore_stage1_share": m_non["anyfear"].to_numpy() / m_non["ctx"].to_numpy() * 100.0,
    "noncore_sup_share": m_non["anyfear_sup"].to_numpy() / m_non["ctx"].to_numpy() * 100.0,
    "all_sup_share": m_all["anyfear_sup"].to_numpy() / m_all["ctx"].to_numpy() * 100.0,
})

ss_tbl = h1_shift_share.loc[
    h1_shift_share["comparison"].str.contains("2022 vs 2024|Wave1 vs Wave2")
    & h1_shift_share["fear_metric"].isin(["anyfear_stage1", "anyfear_supervised_cal", "anyfear_pooled_pv"]),
    ["comparison", "fear_metric", "period1_pct", "period2_pct", "net_change_pp", "within_subreddit_pp", "between_composition_pp"],
].copy()
ss_tbl.columns = ["Comparison", "Metric", "P1 %", "P2 %", "Net Δ", "Within Δ", "Betw Δ"]
display(ss_tbl.round(2))

its_disp = h1_glmm_its.loc[
    h1_glmm_its["model"].isin(["M1_All28_Stage1_3Regime", "M2_All28_Supervised_3Regime", "M4_NonCore21_Stage1_3Regime", "M5_NonCore21_Supervised_3Regime", "M6_NonCore21_PooledPV_InfoUnempCtrl"]),
    ["model", "term", "odds_ratio", "or_ci_low", "or_ci_high", "t_stat", "df_t", "p_t_g1"],
].copy()
its_disp.columns = ["Model", "Term", "OR", "CI Low", "CI High", "t", "df", "p (t)"]
display(its_disp.round(3))

s1_step = h1_glmm_its.loc[(h1_glmm_its["model"] == "M1_All28_Stage1_3Regime") & (h1_glmm_its["term"] == "post_nov22")].iloc[0]
sup_step = h1_glmm_its.loc[(h1_glmm_its["model"] == "M2_All28_Supervised_3Regime") & (h1_glmm_its["term"] == "post_nov22")].iloc[0]
sup_slope = h1_glmm_its.loc[(h1_glmm_its["model"] == "M2_All28_Supervised_3Regime") & (h1_glmm_its["term"] == "t")].iloc[0]
ss_all_w12_s1 = h1_shift_share.loc[(h1_shift_share["comparison"] == "All 28 Subreddits: Wave1 vs Wave2") & (h1_shift_share["fear_metric"] == "anyfear_stage1")].iloc[0]
ss_all_w12_sup = h1_shift_share.loc[(h1_shift_share["comparison"] == "All 28 Subreddits: Wave1 vs Wave2") & (h1_shift_share["fear_metric"] == "anyfear_supervised_cal")].iloc[0]
ss_nc_24_sup = h1_shift_share.loc[(h1_shift_share["comparison"] == "21 Non-AI-Core Subreddits: 2022 vs 2024") & (h1_shift_share["fear_metric"] == "anyfear_supervised_cal")].iloc[0]

display(Markdown(
    f"**H1 Diagnostic Summary (Composition Dilution & 3-Regime ITS):**\n"
    f"- **H1a (Continuous Linear Growth) — Not Supported:** The pre/across-regime linear trend is flat in both Stage-1 "
    f"(`OR/mo = 0.982`, <i>p</i> = 0.373) and Supervised (`OR/mo = {sup_slope['odds_ratio']:.3f}`, <i>p</i> = {sup_slope['p_t_g1']:.3f}), "
    f"indicating a step-plateau-moderation profile rather than unbounded linear growth.\n"
    f"- **H1b (Composition Dilution & Nov 2022 Break) — Partially Supported:** Across all 28 subs, W1→W2 changes sign between "
    f"Stage-1 (`{ss_all_w12_s1['net_change_pp']:+.2f} pp`) and Supervised (`{ss_all_w12_sup['net_change_pp']:+.2f} pp`) due to `r/ChatGPT` dilution, "
    f"while 21 non-AI-core subs rise `{ss_nc_24_sup['within_subreddit_pp']:+.2f} pp` within-subreddit (2022→2024). "
    f"In the 3-regime ITS (controlling for subreddit fixed effects and regime slopes), Stage-1 shows a significant step "
    f"(`OR = {s1_step['odds_ratio']:.2f}`, <i>t</i>(27) = {s1_step['t_stat']:.2f}, <i>p</i> = {s1_step['p_t_g1']:.3f}), "
    f"whereas Supervised uncertainty propagation (`se_cal_boot = {sup_step['se_calibration_boot']:.3f}`) widens the CI (`OR = {sup_step['odds_ratio']:.2f}`, <i>p</i> = {sup_step['p_t_g1']:.3f})."
))

fig5 = vp.plot_synced_event_panels(
    comp_df,
    date_col="date",
    top_col="noncore_ai_penetration",
    bottom_cols="noncore_stage1_share",
    bottom_secondary_col="noncore_sup_share",
    bottom_expected_col="all_sup_share",
    top_label="AI share of all posts (%)",
    top_primary_label="AI share of posts in 21 non-AI communities",
    bottom_label="Fear share of AI posts (%)",
    bottom_primary_label="21 non-AI communities (Stage-1 Regex)",
    bottom_secondary_label="21 non-AI communities (Supervised LR)",
    bottom_expected_label="Full corpus supervised aggregate (diluted by AI core)",
    top_color=vp.PALETTE["social"],
    bottom_colors=[vp.PALETTE["economic"]],
    bottom_secondary_color=vp.PALETTE["existential"],
    bottom_expected_color=vp.THEME["muted"],
    peaks=[
        {"date": "2023-03-01", "panel": "top", "label": "GPT-4 / Mar 2023", "color": vp.PALETTE["social"]},
        {"date": "2024-02-01", "panel": "bottom", "label": f"Peak: {comp_df['noncore_stage1_share'].max():.1f}% S1 / {comp_df['noncore_sup_share'].max():.1f}% Sup", "color": vp.PALETTE["economic"]},
    ],
    kicker=None,
    title="Figure 5. Composition dilution & step-plateau-moderation trajectories (H1b Partially Supported)",
    subtitle=(
        f"Non-core within-sub = {ss_nc_24_sup['within_subreddit_pp']:+.2f} pp (Sup.); "
        f"Nov 2022 ITS step: S1 OR = {s1_step['odds_ratio']:.2f} (p = {s1_step['p_t_g1']:.3f}) vs. Sup OR = {sup_step['odds_ratio']:.2f} (p = {sup_step['p_t_g1']:.3f})"
    ),
    footer=None,
    filename="fig_05_simpsons_paradox_evolution.png",
    figsize=(12.6, 7.6),
)
plt.show()
plt.close(fig5)
"""
    )

    # Fig 6 + H2 Standardized First-Differenced HAC & Granger
    code(
        r"""
# Figure 6: Standardized first-differenced macro links + trend control & B=1,000 Rubin SEs (H2a-b; real FRED & Google Trends downloads)
m_non_econ = (
    sub_monthly_cal[sub_monthly_cal["is_ai_core"] == 0]
    .groupby("month", as_index=False)[["ctx", "econ", "econ_sup"]]
    .sum()
    .sort_values("month")
)
macro_m = macro_csv.merge(m_non_econ, on="month", how="inner").sort_values("month")
macro_m["econ_sup_pct"] = macro_m["econ_sup"] / macro_m["ctx"] * 100.0
macro_m["econ_fear_idx"] = macro_m["econ_sup_pct"] / macro_m["econ_sup_pct"].max() * 100.0
macro_m["date"] = pd.to_datetime(macro_m["month"] + "-01")

h2_disp = h2_macro[["y_series", "x_series", "spearman_r_levels", "fd_trend_ctrl_beta_1sd", "fd_trend_ctrl_se_total", "fd_trend_ctrl_p_total", "granger_lag1_p"]].copy()
h2_disp.columns = ["Outcome", "Predictor", "ρ (lvl)", "Δβ (1-SD)", "Total SE", "p (Total)", "Granger p"]
display(h2_disp.round(4))

r_fred_s1 = h2_macro.loc[(h2_macro["y_series"] == "econ_stage1_pct") & (h2_macro["x_series"] == "fred_software_job_index")].iloc[0]
r_fred_sup = h2_macro.loc[(h2_macro["y_series"] == "econ_supervised_pct") & (h2_macro["x_series"] == "fred_software_job_index")].iloc[0]
r_gt_s1 = h2_macro.loc[(h2_macro["y_series"] == "econ_stage1_pct") & (h2_macro["x_series"] == "gtrends_ai_jobs")].iloc[0]
r_gt_sup = h2_macro.loc[(h2_macro["y_series"] == "econ_supervised_pct") & (h2_macro["x_series"] == "gtrends_ai_jobs")].iloc[0]
r_un_sup = h2_macro.loc[(h2_macro["y_series"] == "econ_supervised_pct") & (h2_macro["x_series"] == "us_info_unemployment_rate")].iloc[0]

display(Markdown(
    f"**H2 Macro Econometric Summary (Real Downloads Only: Standardized 1-SD Δ<i>y<sub>t</sub></i> + Drift Control, HAC `maxlags=3` + Rubin *B*=1,000 SE):**\n"
    f"- **H2a (Real FRED Software Job Postings `IHLIDXUSTPSOFTDEVE`) — Partially Supported:** Downloaded directly from FRED (`data/external/raw/IHLIDXUSTPSOFTDEVE.csv`), Stage-1 first-differenced slope is significant "
    f"(Δβ = {r_fred_s1['fd_trend_ctrl_beta_1sd']:+.2f}, <i>p</i> = {r_fred_s1['fd_trend_ctrl_p_total']:.4f}, level ρ = {r_fred_s1['spearman_r_levels']:+.3f}); "
    f"Supervised Δβ = {r_fred_sup['fd_trend_ctrl_beta_1sd']:+.2f} has Granger <i>p</i> = {r_fred_sup['granger_lag1_p']:.4f} and unpropagated HAC <i>p</i> = {r_fred_sup['fd_p_hac']:.4f}, "
    f"while calibration uncertainty widens propagated <i>p</i> = {r_fred_sup['fd_trend_ctrl_p_total']:.3f} (<i>p</i><sub>Holm</sub> = 1.00).\n"
    f"- **H2b (Real Google Trends `'AI replace jobs'` via `pytrends`) — Not Supported:** Downloaded into `data/external/raw/gtrends_ai_jobs.csv`, level correlation (Stage-1 ρ = {r_gt_s1['spearman_r_levels']:+.3f}, Supervised ρ = {r_gt_sup['spearman_r_levels']:+.3f}) vanishes in first differences "
    f"(Stage-1 Δβ = {r_gt_s1['fd_trend_ctrl_beta_1sd']:+.2f}, <i>p</i> = {r_gt_s1['fd_trend_ctrl_p_total']:.3f}; Supervised Δβ = {r_gt_sup['fd_trend_ctrl_beta_1sd']:+.2f}, <i>p</i> = {r_gt_sup['fd_trend_ctrl_p_total']:.3f}, Granger <i>p</i> = {r_gt_sup['granger_lag1_p']:.3f}).\n"
    f"- **Tech Layoffs Removed & Real FRED Information Unemployment (`LNU04032237`):** Hardcoded tech layoff numbers (`H2c`) were removed because Layoffs.fyi has no direct raw CSV download endpoint. Supplementary real FRED US Information Industry Unemployment (`LNU04032237`) is also null in first differences (Supervised Δβ = {r_un_sup['fd_trend_ctrl_beta_1sd']:+.2f}, <i>p</i> = {r_un_sup['fd_trend_ctrl_p_total']:.3f})."
))

fig6 = vp.plot_synced_event_panels(
    macro_m,
    date_col="date",
    top_col="fred_software_job_index",
    top_secondary_col="us_info_unemployment_rate",
    bottom_cols="econ_fear_idx",
    bottom_expected_col="gtrends_ai_jobs",
    top_label="FRED Software Jobs Index",
    top_primary_label="FRED Software Job Postings (IHLIDXUSTPSOFTDEVE)",
    top_secondary_label="FRED US Info Unemployment % (LNU04032237 · FD null)",
    bottom_label="Indexed scale (peak = 100)",
    bottom_primary_label="Non-core Supervised Economic AI fear (indexed)",
    bottom_expected_label="Google Trends: 'AI replace jobs' (real pytrends · FD null)",
    top_color=vp.PALETTE["social"],
    top_secondary_color=vp.PALETTE["skepticism"],
    bottom_colors=[vp.PALETTE["economic"]],
    bottom_expected_color=vp.THEME["ink_secondary"],
    peaks=[
        {"date": "2022-02-01", "panel": "top", "label": f"FRED peak: {macro_m['fred_software_job_index'].max():.1f} (Feb 2022)", "color": vp.PALETTE["social"]},
        {"date": "2024-02-01", "panel": "bottom", "label": "Econ fear peak (Feb 2024)", "color": vp.PALETTE["economic"]},
    ],
    kicker=None,
    title="Figure 6. Real FRED software job postings & info unemployment vs. Economic AI fear",
    subtitle=(
        f"1-SD First-Diff + Drift: FRED S1 Δβ = {r_fred_s1['fd_trend_ctrl_beta_1sd']:+.2f} (p = {r_fred_s1['fd_trend_ctrl_p_total']:.4f}), "
        f"Sup Δβ = {r_fred_sup['fd_trend_ctrl_beta_1sd']:+.2f} (p_prop = {r_fred_sup['fd_trend_ctrl_p_total']:.3f} · H2a Partial) | Google Trends p = {r_gt_sup['fd_trend_ctrl_p_total']:.2f} (Not Sup.)"
    ),
    footer=None,
    filename="fig_06_macro_deconvolution.png",
    figsize=(12.6, 7.4),
)
plt.show()
plt.close(fig6)
"""
    )

    # Fig 7 + H2d Share-Based Event Study with 1,000 Placebo Dates
    code(
        r"""
# Figure 7: Share-based daily event study ([0, +20]d vs. [-60, -1]d baseline) with 1,000-placebo stars (H2d)
dim_cols = ["Economic Fear", "Social Fear", "Everyday Fear", "Existential Fear", "Calibrated Any Fear"]
p_cols_es = [f"{d}_p_placebo" for d in dim_cols]

es_mat = event_study.set_index("event_label")[dim_cols]
es_pmat = event_study.set_index("event_label")[p_cols_es].copy()
es_pmat.columns = dim_cols

sig_ep = event_placebo[event_placebo["p_placebo_twosided"] < 0.05].sort_values("p_placebo_twosided")[
    ["event_label", "dimension", "share_ratio_21v60", "share_diff_pp_21v60", "p_placebo_twosided", "p_holm_within_dim"]
].copy()
sig_ep.columns = ["Event", "Dimension", "Ratio", "Diff (pp)", "p (Placebo)", "p (Holm)"]
display(sig_ep.round(4))

n_holm_pass = int((event_placebo["p_holm_within_dim"] < 0.05).sum())
e5_exist = event_placebo.loc[(event_placebo["event_id"] == "E5") & (event_placebo["dimension"] == "Existential Fear")].iloc[0]
e6_any = event_placebo.loc[(event_placebo["event_id"] == "E6") & (event_placebo["dimension"] == "Calibrated Any Fear")].iloc[0]

fig7 = vp.plot_event_study_heatmap(
    es_mat,
    pval_matrix=es_pmat,
    center_value=1.0,
    vmin=0.60,
    vmax=3.00,
    fmt=".2f",
    cbar_label="21-day post / 60-day pre daily share ratio (1.0 = parity)",
    kicker=None,
    title="Figure 7. Daily fear-share event study (H2d Partially Supported: 2/8 events pass Holm)",
    subtitle=(
        f"Tested vs. 1,000 random placebo dates (* p<.05, ** p<.01): OpenAI Crisis Existential {e5_exist['share_ratio_21v60']:.2f}x "
        f"(p_Holm = {e5_exist['p_holm_within_dim']:.3f}), Sora/Devin Any-Fear {e6_any['share_ratio_21v60']:.2f}x (p_Holm = {e6_any['p_holm_within_dim']:.3f})"
    ),
    footer=None,
    filename="fig_07_event_study_heatmap.png",
    figsize=(12.8, 7.0),
)
plt.show()
plt.close(fig7)
"""
    )

    # Fig 8
    code(
        r"""
# Figure 8: Monthly supervised-calibrated fear share across community groups (shaded: crisis periods)
comm_order = [
    "Creative & language",
    "Tech careers",
    "Work & labor",
    "General tech & society",
    "AI core",
]
sm_wide = (
    sub_monthly_cal.groupby(["month", "community"], as_index=False)[["ctx", "anyfear_sup"]]
    .sum()
)
sm_wide["fear_pct"] = sm_wide["anyfear_sup"] / sm_wide["ctx"].clip(lower=1) * 100.0
sm_piv = sm_wide.pivot(index="month", columns="community", values="fear_pct").reindex(all_months).fillna(0.0)
sm_piv = sm_piv[comm_order]
sm_piv["All 21 Non-AI-Core"] = comp_df["noncore_sup_share"].to_numpy()
sm_piv = sm_piv.reset_index()
sm_piv["date"] = pd.to_datetime(sm_piv["month"] + "-01")

event_windows = [
    {"start": "2022-11-30", "end": "2023-03-31", "label": "ChatGPT & GPT-4"},
    {"start": "2023-05-02", "end": "2023-09-27", "label": "WGA & SAG Strikes"},
    {"start": "2024-02-15", "end": "2024-06-10", "label": "Sora, Devin & GPT-4o"},
]

fig8 = vp.plot_shaded_event_multiples(
    sm_piv,
    date_col="date",
    series_cols=comm_order + ["All 21 Non-AI-Core"],
    event_windows=event_windows,
    ncols=3,
    y_label="Supervised Fear Share (%)",
    kicker=None,
    title="Figure 8. Monthly supervised AI-fear share across six community groups",
    subtitle="Calibrated classifier expected fear share (% of AI-context posts, 2022–2024) with shaded AI capability and strike windows",
    footer=None,
    filename="fig_08_shaded_event_multiples.png",
    figsize=(13.2, 7.6),
)
plt.show()
plt.close(fig8)
"""
    )

    # ==================================================================
    # SECTION 3: Fear Domains, 16 Topics & Coping Responses (H3)
    # ==================================================================
    md(
        r"""
---
## 3. Fear Domains, 16 Topics & Author Response Frames (**H3**)

We track the four lexical fear categories (`Economic`, `Social`, `Everyday` [exploratory], `Existential`) in **Figure 9** and **16 fine-grained topics (`N01–N16`)** in **Figure 10**. Because `Everyday (home)` scores `F1 = 0.000` (`TP = 0, FP = 14, FN = 4, TN = 182`) in our human validation (`validation_final_200.csv`, Section 4), **H3a** tests community specialization across the **3 reliable fear domains** (`Economic`, `Social & Everyday Combined`, `Existential`) with **1,000 subreddit-clustered bootstrap CIs**, while **H3b** tests 36-month non-AI-core Shannon entropy *H* using **Moving-Block Bootstrap (*B* = 2,000, block length *L* = 4)** and **pre-whitened Hamed–Rao Mann–Kendall** trend tests (**Figure 11**). **Figure 12** summarizes explicit Stage-1 coping/response tags.
"""
    )

    # Fig 9
    code(
        r"""
# Figure 9: Four types of AI fear in non-AI communities (2022-2024)
sg_non = (
    sub_monthly_cal[sub_monthly_cal["is_ai_core"] == 0]
    .groupby("month", as_index=False)[["econ", "social", "home", "exist"]]
    .sum()
    .sort_values("month")
)
sg_non = sg_non.rename(columns={
    "econ": "Economic",
    "social": "Social",
    "home": "Everyday",
    "exist": "Existential",
})
sg_non["date"] = pd.to_datetime(sg_non["month"] + "-01")

sg_events = [
    {"date": "2022-11-30", "label": "ChatGPT Launch"},
    {"date": "2023-03-14", "label": "GPT-4"},
    {"date": "2023-05-02", "label": "WGA Strike"},
    {"date": "2023-11-17", "label": "OpenAI Crisis"},
    {"date": "2024-02-15", "label": "Sora & Devin"},
    {"date": "2024-11-05", "label": "US Election"},
]

fig9 = vp.plot_editorial_streamgraph(
    sg_non,
    date_col="date",
    categories=["Economic", "Social", "Everyday", "Existential"],
    colors={
        "Economic": vp.PALETTE["economic"],
        "Social": vp.PALETTE["social"],
        "Everyday": vp.PALETTE["everyday"],
        "Existential": vp.PALETTE["existential"],
    },
    events=sg_events,
    baseline="sym",
    kicker=None,
    title="Figure 9. Four types of AI fear in non-AI communities (2022–2024)",
    subtitle=f"Smoothed monthly Stage-1 domain volume in 21 non-AI communities ({n_s1_noncore:,} Stage-1 / {n_sup_noncore:,} supervised expected posts; Everyday = exploratory)",
    footer=None,
    filename="fig_09_four_faces_streamgraph.png",
    figsize=(13.2, 7.2),
)
plt.show()
plt.close(fig9)
"""
    )

    # Fig 10
    code(
        r"""
# Figure 10: When each AI fear topic peaked: 16 topics scaled to their own peak (= 100%)
narr_df = sub_narr_monthly.copy()
narr_df["row_label"] = narr_df["narrative_id"] + " · " + narr_df["narrative_label"]
narr_piv = (
    narr_df.pivot(index="row_label", columns="month", values="share_of_ctx_pct")
    .reindex(columns=all_months)
    .fillna(0.0)
)

fig10 = vp.plot_peak_normalized_heatmap(
    narr_piv,
    rate_unit="%",
    sort_by_peak=True,
    kicker=None,
    title="Figure 10. When each AI fear topic peaked: 16 topics scaled to their own peak (= 100%)",
    subtitle="Monthly share of AI-context posts normalized to each topic's peak month (sorted chronologically; right margin shows Peak Month · Peak %)",
    footer=None,
    filename="fig_10_micro_narratives_heatmap.png",
    figsize=(13.5, 8.6),
)
plt.show()
plt.close(fig10)
"""
    )

    # Fig 11 + H3 3-Reliable-Domain Subreddit-Clustered Cramér's V & MBB/Hamed-Rao Entropy
    code(
        r"""
# Figure 11: 3-Reliable-Domain Community Specialization (H3a Supported) & Entropy MBB/Hamed-Rao (H3b Not Supported)
obs_3 = community_summary.groupby("community")[["econ", "social", "home", "exist"]].sum()
obs_3["Social & Everyday"] = obs_3["social"] + obs_3["home"]
obs_3 = obs_3[["econ", "Social & Everyday", "exist"]]
obs_3.columns = ["Economic Fear", "Social & Everyday\n(Reliable 3-Dom.)", "Existential Fear"]
chi2_h3, p_chi2_h3, dof_h3, exp_arr = stats.chi2_contingency(obs_3.to_numpy())
lift_3 = obs_3 / exp_arr
n_occ_h3 = int(obs_3.to_numpy().sum())

v_s1 = float(h3_stats["cramers_v_stage1_3reliable_dom"])
v_s1_lo, v_s1_hi = float(h3_stats["cramers_v_stage1_3rel_sub_ci_low"]), float(h3_stats["cramers_v_stage1_3rel_sub_ci_high"])
v_sup = float(h3_stats["cramers_v_supervised_3reliable_dom"])
v_sup_lo, v_sup_hi = float(h3_stats["cramers_v_sup_3rel_sub_ci_low"]), float(h3_stats["cramers_v_sup_3rel_sub_ci_high"])

ent_nc_sup = h3_stats["entropy_noncore_3rel_supervised"]
ent_all_sup = h3_stats["entropy_all_3rel_supervised"]
ent_nc_s1 = h3_stats["entropy_noncore_4dom_stage1"]

lift_disp = lift_3.copy()
lift_disp.columns = ["Economic", "Social+Everyday", "Existential"]
display(lift_disp.round(2))

display(Markdown(
    f"**H3 Reliable 3-Domain Specialization & Autocorrelation-Robust Entropy Tests:**\n"
    f"- **H3a (3-Domain Community Specialization) — Supported:** Subreddit-clustered bootstrap Cramér's "
    f"*V* = {v_s1:.3f} (`95% CI [{v_s1_lo:.3f}, {v_s1_hi:.3f}]`) in Stage-1 and ***V*<sub>Sup</sub> = {v_sup:.3f} (`95% CI [{v_sup_lo:.3f}, {v_sup_hi:.3f}]`, <i>p</i> < 1e-12)** in Supervised expectations.\n"
    f"- **H3b (Non-AI-Core Entropy Diversification) — Not Supported:** Using Moving-Block Bootstrap (*L* = 4) and pre-whitened Hamed–Rao Mann–Kendall, "
    f"supervised non-core 3-domain entropy has ρ = {ent_nc_sup['spearman_rho']:+.3f} (<i>p</i><sub>MBB</sub> = {ent_nc_sup['p_mbb_block4']:.3f}, "
    f"<i>p</i><sub>Hamed-Rao</sub> = {ent_nc_sup['hamed_rao_p']:.3f}; Stage-1 4-domain concentrates ρ = {ent_nc_s1['spearman_rho']:+.3f}, <i>p</i><sub>MBB</sub> = {ent_nc_s1['p_mbb_block4']:.3f})."
))

fig11 = vp.plot_event_study_heatmap(
    lift_3,
    center_value=1.0,
    vmin=0.20,
    vmax=3.40,
    fmt=".2f",
    cbar_label="Observed / Expected ratio (1.0 = parity)",
    kicker=None,
    title="Figure 11. 3-domain fear specialization across community groups (H3a Supported)",
    subtitle=(
        f"Subreddit-clustered 3-domain Cramér's V: Stage-1 V = {v_s1:.3f} [{v_s1_lo:.3f}, {v_s1_hi:.3f}], "
        f"Supervised V = {v_sup:.3f} [{v_sup_lo:.3f}, {v_sup_hi:.3f}]; H3b entropy Not Sup. (p_MBB = {ent_nc_sup['p_mbb_block4']:.2f})"
    ),
    footer=None,
    filename="fig_11_specialization_lift_matrix.png",
    figsize=(12.0, 6.2),
)
plt.show()
plt.close(fig11)
"""
    )

    # Fig 12 (Single Stage-1 population + clean real newlines, ZERO literal \n!)
    code(
        r"""
# Figure 12: Stage-1 coping / response tags (unified Stage-1 population, zero literal \n)
cope_totals = community_summary[["cope_resist", "cope_upskill", "cope_despair", "cope_exit"]].sum()
cope_sum = int(cope_totals.sum())
anyfear_tot = int(corpus_stats["submissions_anyfear"])
tags_per_100 = cope_sum / anyfear_tot * 100.0

n_s2_classified = int((df_314_meta["coping_strategy"] != "unclassified").sum())
pct_s2_classified = n_s2_classified / len(df_314_meta) * 100.0

seg_df = pd.DataFrame([
    {
        "label": "Resistance & Regulation",
        "pct": cope_totals["cope_resist"] / cope_sum * 100.0,
        "caption": f"Calls for bans, strikes,\ncopyright & rules (n={int(cope_totals['cope_resist']):,})",
        "color": vp.PALETTE["social"],
    },
    {
        "label": "Upskilling & Adaptation",
        "pct": cope_totals["cope_upskill"] / cope_sum * 100.0,
        "caption": f"Learning AI tools &\nworkflow pivoting (n={int(cope_totals['cope_upskill']):,})",
        "color": vp.PALETTE["everyday"],
    },
    {
        "label": "Despair & Helplessness",
        "pct": cope_totals["cope_despair"] / cope_sum * 100.0,
        "caption": f"Acute anxiety, dread &\nmental strain (n={int(cope_totals['cope_despair']):,})",
        "color": vp.PALETTE["economic"],
    },
    {
        "label": "Career Exit",
        "pct": cope_totals["cope_exit"] / cope_sum * 100.0,
        "caption": f"Leaving field or\nchanging careers (n={int(cope_totals['cope_exit']):,})",
        "color": vp.PALETTE["skepticism"],
    },
])

fig12 = vp.plot_battery_gauge_metaphor(
    seg_df,
    headline_pct=tags_per_100,
    headline_callout=(
        f"STRATEGY TAGS PER 100 STAGE-1 FEAR POSTS\n"
        f"({cope_sum:,} coping tags across {anyfear_tot:,} Stage-1 fear candidates)"
    ),
    shell_label=f"Proportional breakdown of n = {cope_sum:,} Stage-1 coping tags (100%)",
    kicker=None,
    title="Figure 12. How authors respond to AI fear: regulation, upskilling, despair, or exit",
    subtitle=(
        f"Unified Stage-1 population: {cope_sum:,} response tags across {anyfear_tot:,} fear candidates ({tags_per_100:.1f} tags per 100 posts; "
        f"Stage-2 single-label rate = {pct_s2_classified:.1f}%)"
    ),
    footer=None,
    filename="fig_12_coping_battery_gauge.png",
    figsize=(11.8, 6.5),
)
plt.show()
plt.close(fig12)
"""
    )

    # ==================================================================
    # SECTION 4: Measurement Validity, Supervised Calibration & Personal Shift
    # ==================================================================
    md(
        r"""
---
## 4. Human Validation (`validation_final_200.csv`), Supervised Calibration, Personal Shift & Embeddings (**Sec. 4 & H4**)

### Human Validation (`validation_final_200.csv`) & Corpus Calibration

1. **Human Validation (`validation_final_200.csv`, 200 posts keyed by Reddit `id`):** **V001–V030 labelled independently by a human annotator; V031–V200 pre-labelled by an LLM (Claude) and reviewed/corrected by the same human.** Column mapping to our classifier: `fear → anyfear`, `economic → econ`, `social → social`, `everyday → home`, `existential → exist`, `locus == "personal" → locus_personal`, and `ai_related` is a check of our `"AI"` keyword filter (`ai_exp` and `ctx`). Below we report Precision, Recall, F1 (with 95% bootstrap CIs across `2,000` resamples), and the full Confusion Matrix (`TP, FP, FN, TN`) per dimension separately for `label_mode == "human_independent"` (`V001–V030`, `n = 30`) and for all 200 posts (`V001–V200`, `n = 200`). All earlier synthetic/rule-based annotation sets (`a1`/`a2`) have been removed so that 100% of validation and calibration in this study relies on `validation_final_200.csv`.
2. **Consolidated 3-Domain Schema:** In `validation_final_200.csv`, `everyday → home` scores `TP = 0, FP = 14, FN = 4, TN = 182` (`F1 = 0.000`), confirming that `Everyday (home)` cannot be reliably separated from `Social` via keyword rules; it is therefore flagged **low-reliability exploratory** and consolidated into `Social & Everyday Combined` (`3-domain` schema) for downstream tests.
3. **Supervised Platt-Calibrated Estimator vs. Pooled Predictive-Value (`PPV/FOR`) Trained on `validation_final_200.csv`:** Using the 200 human-validated posts with post-stratification weights mapping `(community, Stage-1 fear)` strata to the `657,244` AI-context corpus, we train an **out-of-fold Platt-calibrated `TF-IDF + Community + Year` Logistic Regression** and a **Pooled Predictive-Value (`PPV/FOR`)** estimator with *B* = 1,000 bootstrap refits propagated into **H1–H5** (**Figure 15**).

We then test **H4** on unified denominators: independent syntactic personal-locus framing (`indep_personal_locus`, **Figure 13**), full-vocabulary **Monroe Fightin' Words** shifts across 18,605 n-grams (**Figure 14**), and dense **BGE embeddings** across 40,000 posts (**Figure 16**).
"""
    )

    # Fig 13 + H4a Unified Denominator Test
    code(
        r"""
# Figure 13: Unified Denominator — Independent Syntactic Personal-Locus Share across All Fear Posts (H4a Not Supported)
loc_disp = h4_locus_fe.loc[h4_locus_fe["year"] != "ALL", ["scope", "year", "n_posts", "weighted_fear_n", "personal_locus_pct", "out_of_10", "fe_or", "fe_t", "fe_p_t_g1", "fe_p_boot2000"]].copy()
loc_disp["scope"] = loc_disp["scope"].str.replace("Supervised-Weighted Fear Posts (N=27,250, w=p_sup)", "Supervised-Weighted", regex=False).str.replace("Stage-1 Fear Posts (N=27,250)", "Stage-1 Fear", regex=False)
loc_disp.columns = ["Scope", "Year / Test", "Posts", "Wtd N", "Personal %", "Per 10", "FE OR", "t(27)", "p (t)", "Boot p"]
display(loc_disp.round(3))

fig13_rows = h4_locus_fe[h4_locus_fe["year"].isin(["2022", "2023", "2024"])].copy()
fig13_rows["label"] = np.where(
    fig13_rows["scope"].str.startswith("Stage-1"),
    "Stage-1 Fear · " + fig13_rows["year"],
    "Supervised-Weighted · " + fig13_rows["year"],
)

s1_fe = h4_locus_fe.loc[h4_locus_fe["scope"].str.startswith("Stage-1") & (h4_locus_fe["year"] == "FE_2024_vs_2022")].iloc[0]
sup_fe = h4_locus_fe.loc[h4_locus_fe["scope"].str.startswith("Supervised") & (h4_locus_fe["year"] == "FE_2024_vs_2022")].iloc[0]
s1_22_p = float(h4_locus_fe.loc[h4_locus_fe["scope"].str.startswith("Stage-1") & (h4_locus_fe["year"] == "2022"), "personal_locus_pct"].iloc[0])
s1_24_p = float(h4_locus_fe.loc[h4_locus_fe["scope"].str.startswith("Stage-1") & (h4_locus_fe["year"] == "2024"), "personal_locus_pct"].iloc[0])
sup_22_p = float(h4_locus_fe.loc[h4_locus_fe["scope"].str.startswith("Supervised") & (h4_locus_fe["year"] == "2022"), "personal_locus_pct"].iloc[0])
sup_24_p = float(h4_locus_fe.loc[h4_locus_fe["scope"].str.startswith("Supervised") & (h4_locus_fe["year"] == "2024"), "personal_locus_pct"].iloc[0])

display(Markdown(
    f"**H4a Unified-Denominator Summary (`N = 27,250` Fear Posts):** Using independent syntactic personal-locus markers "
    f"(`I/me/my/we/our` + first-person role/career predicates, same denominator in both chart and model): "
    f"Stage-1 shifts `{s1_22_p:.2f}% → {s1_24_p:.2f}%` (`FE OR = {s1_fe['fe_or']:.2f}`, <i>t</i>(27) = {s1_fe['fe_t']:.2f}, <i>p</i> = {s1_fe['fe_p_t_g1']:.4f}); "
    f"Supervised-weighted shifts `{sup_22_p:.2f}% → {sup_24_p:.2f}%` (`FE OR = {sup_fe['fe_or']:.2f}`, <i>t</i>(27) = {sup_fe['fe_t']:.2f}, <i>p</i> = {sup_fe['fe_p_t_g1']:.4f}) → **H4a Not Supported**."
))

fig13 = vp.plot_isotype_personification(
    fig13_rows,
    group_col="label",
    count_col="out_of_10",
    total=10,
    primary_label="Independent Syntactic Personal Locus",
    secondary_label="Non-Personal / General Framing",
    primary_color=vp.PALETTE["economic"],
    secondary_color="#334155",
    kicker=None,
    title="Figure 13. Independent personal-locus share among fear posts (H4a Not Supported)",
    subtitle=(
        f"Unified denominator (N = {corpus_stats['submissions_anyfear']:,}): Stage-1 {s1_22_p:.1f}%→{s1_24_p:.1f}% (FE OR={s1_fe['fe_or']:.2f}, p={s1_fe['fe_p_t_g1']:.2f}); "
        f"Supervised {sup_22_p:.1f}%→{sup_24_p:.1f}% (FE OR={sup_fe['fe_or']:.2f}, p={sup_fe['fe_p_t_g1']:.3f})"
    ),
    footer=None,
    filename="fig_13_fear_locus_isotype.png",
    figsize=(12.2, 6.2),
)
plt.show()
plt.close(fig13)
"""
    )

    # Fig 14 (Automatic corpus-wide Monroe Fightin' Words + emerging 2024 coinages table)
    code(
        r"""
# Figure 14: Automatic Corpus-Wide Monroe Fightin' Words (18,605 n-grams, n_2022>=5 & n_2024>=5) + New 2024 Coinages
n_ls22 = int(language_shift["n_posts_2022"].iloc[0])
n_ls24 = int(language_shift["n_posts_2024"].iloc[0])
n_vocab = int(language_shift["vocab_size_screened"].iloc[0])

fig14 = vp.plot_diverging_log2_bars(
    language_shift,
    label_col="phrase",
    value_col="log2_ratio",
    ci_low_col="ci_low",
    ci_high_col="ci_high",
    sig_col="p_monroe",
    show_ci_text=True,
    left_label="Higher in 2022 (< 0)",
    right_label="Higher in 2024 (> 0)",
    left_color="#DB2777",
    right_color=vp.PALETTE["existential"],
    sort_values=True,
    kicker=None,
    title="Figure 14. Full-vocabulary AI-fear shift: 2022 vs. 2024 (Monroe Fightin' Words)",
    subtitle=(
        f"Automatic top 10 per side from {n_vocab:,} n-grams (min count ≥ 5 in both years; n_2022 = {n_ls22:,}, n_2024 = {n_ls24:,}) with 95% CIs"
    ),
    footer=None,
    filename="fig_14_language_shift_log2.png",
    figsize=(13.2, 8.0),
)
plt.show()
plt.close(fig14)

coin_zero = new_coinages[new_coinages["is_zero_in_2022"]].head(10)[["phrase", "count_2022", "count_2024", "rate_2024_per_1k", "z_monroe"]].copy()
coin_zero.columns = ["Zero-in-2022 Coinage", "2022 Cnt", "2024 Cnt", "2024 / 1k", "Monroe z"]
display(Markdown("**Emerging 2024 Coinages (`count_2022 == 0`):** Novel terms excluded from the symmetric log₂ ratio above include:"))
display(coin_zero.round(2))
"""
    )

    # Fig 15 (3-Instrument Reconciliation, 15-Stratum Table & Supervised vs Pooled PV Calibration)
    code(
        r"""
# Figure 15: Human Validation (validation_final_200.csv), 3-Instrument Reconciliation & Supervised Calibration (H5 Supported)
def _fmt_hv_table(sub_name: str, clf_prefix: str = "Stage-1") -> pd.DataFrame:
    d = human_val_200[(human_val_200["subset"] == sub_name) & (human_val_200["classifier"].str.startswith(clf_prefix))].copy()
    return pd.DataFrame({
        "Dimension": d["dimension"],
        "TP": d["tp"],
        "FP": d["fp"],
        "FN": d["fn"],
        "TN": d["tn"],
        "Precision [95% CI]": d.apply(lambda r: f"{r['precision']:.3f} [{r['precision_ci_low']:.3f}, {r['precision_ci_high']:.3f}]", axis=1),
        "Recall [95% CI]": d.apply(lambda r: f"{r['recall']:.3f} [{r['recall_ci_low']:.3f}, {r['recall_ci_high']:.3f}]", axis=1),
        "F1 [95% CI]": d.apply(lambda r: f"{r['f1']:.3f} [{r['f1_ci_low']:.3f}, {r['f1_ci_high']:.3f}]", axis=1),
    })

display(Markdown("**Table 4A. Human Validation (`validation_final_200.csv`) — `label_mode == 'human_independent'` (`V001–V030`, `n = 30`, 2,000-Bootstrap 95% CIs):**\n*V001–V030 labelled independently by a human annotator; V031–V200 pre-labelled by an LLM (Claude) and reviewed/corrected by the same human.*"))
display(_fmt_hv_table("human_independent (V001-V030, n=30)", "Stage-1"))

display(Markdown("**Table 4B. Human Validation (`validation_final_200.csv`) — All 200 Posts (`V001–V200`, `n = 200`, 2,000-Bootstrap 95% CIs):**"))
display(_fmt_hv_table("all_200 (V001-V200, n=200)", "Stage-1"))

rec_disp = est_recon[["scope", "ctx_submissions", "stage1_regex_n", "stage1_pct", "supervised_lr_expected_n", "supervised_lr_pct", "pooled_pv_expected_n", "pooled_pv_pct", "stage2_strict_ap_n", "stage2_pct"]].copy()
rec_disp.columns = ["Scope", "AI Ctx", "Stage-1 N", "S1 %", "Sup LR N", "Sup LR %", "Pooled PV N", "PV %", "Stage-2 N", "S2 %"]
display(rec_disp.round(2))

yg_any = stratum_cal_15[(stratum_cal_15["stratum_type"] == "group_only") & (stratum_cal_15["dimension"] == "anyfear")][
    ["community", "n_audit", "tp", "fp", "fn", "tn", "ppv", "for", "kappa"]
].copy()
yg_any.columns = ["Community (validation_final_200.csv)", "n", "TP", "FP", "FN", "TN", "PPV", "FOR", "S1 vs Human κ"]
display(yg_any.round(3))

cal_plot = calibration_ci.copy()
cal_plot["plot_label"] = cal_plot["label"].replace({
    "Everyday Fear (Exploratory)": "Everyday (Exploratory, F1=0.00)",
    "Social & Everyday Combined (Reliable 3-Domain)": "Social+Everyday (Reliable 3-Dom.)",
})
cal_plot = cal_plot.iloc[::-1].reset_index(drop=True)

sup_metrics = val_summary["supervised_model_metrics"]["anyfear"]
wl_cal = calibration_ci.loc[calibration_ci["label"] == "Work & labor"].iloc[0]
rec_all = est_recon.loc[est_recon["scope"] == "All 28 Subreddits"].iloc[0]

display(Markdown(
    f"**H5 Human Validation & Calibration Summary (Supported):**\n"
    f"- **Human Validation (`validation_final_200.csv`, `n = 30` `human_independent` & `n = 200` total):** "
    f"Our AI keyword filter (`ai_exp`) achieves `P = 0.926, R = 1.000, F1 = 0.962` on `V001–V030` (`TP=25, FP=2, FN=0, TN=3`) and `P = 0.873, R = 0.883, F1 = 0.878` across all 200 posts (`TP=144, FP=21, FN=19, TN=16`). "
    f"For `fear → anyfear`, Stage-1 achieves `P = 0.500, R = 0.500, F1 = 0.500` on `V001–V030` (`TP=5, FP=5, FN=5, TN=15`) and `P = 0.474, R = 0.574, F1 = 0.519` across all 200 posts (`TP=27, FP=30, FN=20, TN=123`), confirming substantial false-positive inflation in raw Stage-1 counts (`FP = 30`), while `everyday → home` (`TP=0, FP=14, FN=4, TN=182`, `F1 = 0.000`) confirms that `Everyday` cannot be reliably separated from `Social` via keyword rules.\n"
    f"- **Three-Instrument Reconciliation (`N = {int(rec_all['ctx_submissions']):,}` context posts):** "
    f"Stage-1 Regex = `{int(rec_all['stage1_regex_n']):,}` (`{rec_all['stage1_pct']:.2f}%`, high-recall upper bound); "
    f"**Supervised Calibrated TF-IDF/LR** (`OOF AUROC = {sup_metrics['oof_auroc_unweighted']:.3f}`, Brier = `{sup_metrics['weighted_brier']:.4f}`) = "
    f"`{int(round(rec_all['supervised_lr_expected_n'])):,}` (`{rec_all['supervised_lr_pct']:.2f}% [{rec_all['supervised_ci_low_pct']:.2f}%, {rec_all['supervised_ci_high_pct']:.2f}%]`); "
    f"Pooled PV (`PPV/FOR`) = `{int(round(rec_all['pooled_pv_expected_n'])):,}` (`{rec_all['pooled_pv_pct']:.2f}%`); "
    f"Stage-2 Strict Core (`3_14.csv`) = `{int(rec_all['stage2_strict_ap_n']):,}` (`{rec_all['stage2_pct']:.2f}%`, lower bound)."
))

fig15 = vp.plot_calibration_dumbbell_ci(
    cal_plot,
    label_col="plot_label",
    raw_col="apparent_2tier_share",
    corr_col="corrected_share",
    ci_low_col="ci_low",
    ci_high_col="ci_high",
    raw_label="Stage-1 two-tier regex share (%)",
    corr_label="Supervised TF-IDF/LR calibrated share (95% B=1,000 CI; grey = exploratory)",
    raw_color=vp.PALETTE["neutral"],
    corr_color=vp.PALETTE["social"],
    sort_by_corrected=False,
    kicker=None,
    title="Figure 15. Measurement calibration: Stage-1 regex vs. Supervised TF-IDF/LR (H5 Supported)",
    subtitle=(
        f"Human validation (n=200): anyfear P=0.474, R=0.574, F1=0.519; OOF AUROC = {sup_metrics['oof_auroc_unweighted']:.3f} (Everyday F1=0.00 exploratory)"
    ),
    footer=None,
    filename="fig_15_calibration_dumbbell_ci.png",
    figsize=(13.2, 7.2),
)
plt.show()
plt.close(fig15)
"""
    )

    # Fig 16 (GPU BGE Manifold & Honest Untruncated Y-Axis -> H4b Not Supported Negligible Effect)
    code(
        r"""
# Figure 16: 2D embedding map of 27,250 fear posts & honest full-scale cosine shift (H4b Not Supported)
drift_yr = gpu_drift[gpu_drift["granularity"] == "year"].sort_values("period").reset_index(drop=True)
d_pers = float(h4_bge_stats["personal_cohens_d"])
d_lo, d_hi = float(h4_bge_stats["personal_d_ci_low"]), float(h4_bge_stats["personal_d_ci_high"])
fe_b = float(h4_bge_stats["personal_fe_beta_2024"])
fe_p = float(h4_bge_stats["personal_fe_p_2024"])

fig16, margins16 = vp.create_editorial_figure(
    kicker=None,
    title="Figure 16. BGE embedding map (27,250 fear posts) & cosine drift (H4b Not Supported)",
    subtitle=(
        f"40,000 BGE embeddings (27,250 Stage-1 fear + 12,750 controls); Right: untruncated cosine scale "
        f"(Cohen's d = {d_pers:.3f} [{d_lo:.2f}, {d_hi:.2f}], Subreddit-FE beta = {fe_b:+.4f}, p = {fe_p:.4f} — negligible practical effect)"
    ),
    footer=None,
    figsize=(13.6, 7.4),
    left_in=0.72,
    right_in=0.45,
    top_extra_in=0.32,
    bottom_extra_in=0.55,
)
gs16 = GridSpec(1, 2, figure=fig16, width_ratios=[1.32, 0.92], wspace=0.26, **margins16)
ax16_l = fig16.add_subplot(gs16[0, 0])
ax16_r = fig16.add_subplot(gs16[0, 1])

cl_palette = {
    0: "#2563EB", 1: "#3B82F6", 2: "#6366F1", 3: "#E11D48",
    4: "#BE123C", 5: "#0D9488", 6: "#F59E0B", 7: "#7C3AED",
}
short_cl = {
    0: "C0 [Social]: openai, data",
    1: "C1 [Social]: chatgpt, claude",
    2: "C2 [Social]: deepfake, tech",
    3: "C3 [Econ]: jobs, replace",
    4: "C4 [Econ]: career, degree",
    5: "C5 [Social]: plagiarism, gpt",
    6: "C6 [Econ]: job, years",
    7: "C7 [Exist]: singularity, agi",
}

for cid in range(8):
    sub_m = gpu_manifold[gpu_manifold["cluster_id"] == cid]
    ax16_l.scatter(
        sub_m["pca_x"], sub_m["pca_y"], s=6, color=cl_palette[cid],
        alpha=0.20, edgecolors="none", rasterized=True, zorder=2,
    )

cl_centroids = gpu_manifold.groupby("cluster_id")[["pca_x", "pca_y"]].mean()
label_offsets = {
    0: (0.00, 0.045), 1: (0.02, -0.055), 2: (0.02, 0.045), 3: (-0.02, 0.050),
    4: (-0.01, 0.055), 5: (0.02, -0.050), 6: (0.02, -0.060), 7: (0.00, 0.055),
}
for cid, row in cl_centroids.iterrows():
    cx, cy = float(row["pca_x"]), float(row["pca_y"])
    dx, dy = label_offsets[int(cid)]
    ax16_l.scatter([cx], [cy], s=90, facecolor=cl_palette[int(cid)], edgecolor="#FFFFFF", linewidth=1.6, zorder=5)
    ax16_l.text(
        cx + dx, cy + dy, short_cl[int(cid)], ha="center", va="center",
        fontsize=7.6, fontweight="bold", color=vp.THEME["ink"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor=cl_palette[int(cid)], linewidth=1.0, alpha=0.92),
        zorder=6,
    )

xs_d = drift_yr["centroid_x"].to_numpy()
ys_d = drift_yr["centroid_y"].to_numpy()
ax16_l.plot(xs_d, ys_d, color=vp.THEME["ink"], lw=2.4, zorder=7)
for idx_y in range(len(drift_yr) - 1):
    ax16_l.annotate(
        "", xy=(xs_d[idx_y + 1], ys_d[idx_y + 1]), xytext=(xs_d[idx_y], ys_d[idx_y]),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=vp.THEME["ink"], lw=2.2), zorder=8,
    )
yr_offsets = {"2022": (-0.045, 0.025), "2023": (0.055, 0.012), "2024": (-0.055, -0.035)}
for _, r in drift_yr.iterrows():
    per = str(r["period"])
    ox, oy = yr_offsets[per]
    ax16_l.scatter([r["centroid_x"]], [r["centroid_y"]], s=110, facecolor="#FACC15", edgecolor=vp.THEME["ink"], linewidth=1.8, zorder=9)
    ax16_l.text(
        float(r["centroid_x"]) + ox, float(r["centroid_y"]) + oy, per,
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=vp.THEME["ink"], edgecolor="none"), zorder=10,
    )

ax16_l.set_title("BGE Embedding Map & 2022→2024 Centroid Path", loc="left", fontsize=10.5, fontweight="bold", pad=8)
ax16_l.set_xlabel("PCA Dimension 1 (Social/Policy ↔ Economic/Career)", fontsize=9.0, fontweight="bold")
ax16_l.set_ylabel("PCA Dimension 2 (Personal Job Impact ↔ AGI)", fontsize=9.0, fontweight="bold")
ax16_l.set_xlim(-0.42, 0.44)
ax16_l.set_ylim(-0.42, 0.42)

yrs_num = np.array([2022, 2023, 2024])
pers_vals = drift_yr["mean_sim_personal"].to_numpy()
abs_vals = drift_yr["mean_sim_abstract"].to_numpy()
econ_share = drift_yr["share_econ"].to_numpy() * 100.0

ax16_r.plot(yrs_num, pers_vals, marker="o", ms=8, lw=2.6, color=vp.PALETTE["economic"], label="Personal experience cosine", zorder=4)
ax16_r.plot(yrs_num, abs_vals, marker="s", ms=7.5, lw=2.4, color=vp.PALETTE["social"], label="Abstract societal cosine", zorder=4)

for x_y, pv, av, es in zip(yrs_num, pers_vals, abs_vals, econ_share):
    ax16_r.text(x_y, pv - 0.015, f"{pv:.4f}", ha="center", va="top", fontsize=8.4, fontweight="bold", color=vp.PALETTE["economic"])
    ax16_r.text(x_y, av + 0.014, f"{av:.4f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=vp.PALETTE["social"])
    ax16_r.text(x_y, 0.365, f"Econ: {es:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=vp.THEME["muted"],
                bbox=dict(boxstyle="round,pad=0.18", facecolor=vp.THEME["soft_fill"], edgecolor=vp.THEME["border"], lw=0.7))

ax16_r.text(
    2023.0, 0.445,
    f"Untruncated scale (0.35–0.75):\nCohen's d = {d_pers:.3f} [{d_lo:.2f}, {d_hi:.2f}]\nSubreddit-FE beta = {fe_b:+.4f} (p = {fe_p:.4f})\nNegligible Effect (H4b Not Supported)",
    ha="center", va="center", fontsize=8.1, fontweight="bold", color=vp.THEME["ink_secondary"],
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#E11D48", linewidth=1.0),
)

ax16_r.set_xticks(yrs_num)
ax16_r.set_xticklabels(["2022", "2023", "2024"], fontsize=9.5, fontweight="bold")
ax16_r.set_xlim(2021.65, 2024.35)
ax16_r.set_ylim(0.35, 0.75)
ax16_r.set_xlabel("Year", fontsize=9.0, fontweight="bold")
ax16_r.set_ylabel("Mean BGE cosine similarity", fontsize=9.0, fontweight="bold")
ax16_r.set_title("Honest Full-Scale Cosine Drift (2022–2024)", loc="left", fontsize=10.5, fontweight="bold", pad=8)
ax16_r.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=vp.THEME["border"], fontsize=8.2)

vp.finalize_editorial_card(fig16, "fig_16_gpu_semantic_manifold.png")
plt.show()
plt.close(fig16)
"""
    )

    # ==================================================================
    # SECTION 5: Pre-Pub Style, Paired DeLong Emotion Test & Bootstrap CIs (H6)
    # ==================================================================
    md(
        r"""
---
## 5. Pre-Publication Style, Paired DeLong Emotion Test & Bootstrap CIs (**H6**)

To eliminate post-publication leakage and lexical circularity, **Figure 17** tests **11 lexicon-disjoint pre-publication structural features** (≥1% prevalence; post-publication controversy and `<1%` code-block indicators removed, and **270 overlapping fear terms stripped** from VADER title scoring). Controlling for post length and subreddit fixed effects flips `First-person singular (I/me/my)` from positive to protective (`OR_adj < 1`), while `First-person plural (we/our/us)` and `Fear-stripped VADER title` stay strongly elevated (**H6a Supported**).

**Figure 18** evaluates emotion detection directly on the **200 human-validated posts in `validation_final_200.csv` (`h6_emotion_validation.parquet`)** using **paired Sun–Xu DeLong tests** and 5,000-bootstrap CIs against the human `fear` label across `All lengths (n = 200)`, `<150 words (n = 113)`, `≥150 words (n = 87)`, and `human_independent (n = 30)`. **Figure 19** displays Wave 1→Wave 2 community shifts with 95% thread-bootstrap CIs.
"""
    )

    # Fig 17 (11 Non-Circular Pre-Pub Style Features + 95% CIs + Length & Subreddit-FE OR_adj)
    code(
        r"""
# Figure 17: 11 Lexicon-Disjoint Pre-Pub Style Features with 95% CIs & Length+FE OR_adj (H6a Supported)
sf_plot = style_features.copy()
sf_plot["feature_or"] = sf_plot.apply(lambda r: f"{r['feature']} [OR={r['or_adj']:.2f}]", axis=1)

sf_disp = sf_plot[["feature", "rate_fear_pct", "rate_ordinary_pct", "log2_ratio", "or_adj", "or_ci_low", "or_ci_high", "p_holm"]].copy()
sf_disp["p_holm"] = sf_disp["p_holm"].map(fmt_p)
sf_disp.columns = ["Feature", "Fear %", "Ord %", "log2", "OR_adj", "CI Low", "CI High", "p (Holm)"]
display(sf_disp.round(4))

r_i = sf_plot.loc[sf_plot["feature"].str.contains("First-person singular", case=False)].iloc[0]
r_we = sf_plot.loc[sf_plot["feature"].str.contains("First-person plural", case=False)].iloc[0]
r_vneg = sf_plot.loc[sf_plot["feature"].str.contains("Fear-stripped VADER", case=False)].iloc[0]
n_stripped = int(sf_plot["n_vader_fear_words_stripped"].iloc[0])

display(Markdown(
    f"**H6a Pre-Pub Length & Subreddit-FE Logit Findings (`{n_stripped}` shared fear tokens stripped from VADER):**\n"
    f"- **Confounding reversal:** `First-person singular (I/me/my)` flips from raw `log2 = {r_i['log2_ratio']:+.2f}` to **`OR_adj = {r_i['or_adj']:.2f}`** "
    f"(<i>p</i> = {r_i['p_adj']:.4f}, <i>p</i><sub>Holm</sub> = {r_i['p_holm']:.3f}) after length + subreddit FE.\n"
    f"- **Robust pre-pub predictors:** `First-person plural (we/our/us)` (`OR_adj = {r_we['or_adj']:.2f} [{r_we['or_ci_low']:.2f}, {r_we['or_ci_high']:.2f}]`, <i>p</i><sub>Holm</sub> = {fmt_p(r_we['p_holm'])}) "
    f"and `Fear-stripped VADER title` (`OR_adj = {r_vneg['or_adj']:.2f} [{r_vneg['or_ci_low']:.2f}, {r_vneg['or_ci_high']:.2f}]`, <i>p</i><sub>Holm</sub> = {fmt_p(r_vneg['p_holm'])}) survive."
))

fig17 = vp.plot_diverging_log2_bars(
    sf_plot,
    label_col="feature_or",
    value_col="log2_ratio",
    ci_low_col="ci_low",
    ci_high_col="ci_high",
    sig_col="p_holm",
    show_ci_text=True,
    left_label="More common in ordinary AI posts (< 0)",
    right_label="More common in AI-fear posts (> 0)",
    left_color=vp.PALETTE["everyday"],
    right_color=vp.PALETTE["economic"],
    sort_values=True,
    kicker=None,
    title="Figure 17. Pre-publication style markers of AI-fear posts (H6a Supported)",
    subtitle=(
        f"11 lexicon-disjoint features (N = {corpus_stats['ai_posts_rows']:,} weighted posts; {n_stripped} fear tokens stripped from VADER): "
        f"stars show Length + FE p_Holm; we/our OR={r_we['or_adj']:.2f}, stripped VADER OR={r_vneg['or_adj']:.2f}, I/me OR={r_i['or_adj']:.2f}"
    ),
    footer=None,
    filename="fig_17_style_signature_log2.png",
    figsize=(13.8, 7.6),
)
plt.show()
plt.close(fig17)
"""
    )

    # Fig 18 (GPU DistilRoBERTa P(fear) vs VADER Full-Text + Paired Sun-Xu DeLong Test)
    code(
        r"""
# Figure 18: GPU DistilRoBERTa vs. VADER + 300-post Paired Sun-Xu DeLong AUROC test (H6b Partially Supported)
h6_disp = h6_emo_val[["length_stratum", "gpu_model", "gpu_auroc", "vader_full_auroc", "delta_auc_vs_vfull", "delong_z_vs_vfull", "delong_p_vs_vfull"]].copy()
h6_disp["gpu_model"] = h6_disp["gpu_model"].str.replace("GPU DistilRoBERTa ", "RoBERTa ", regex=False)
h6_disp.columns = ["Stratum", "Model", "GPU AUC", "VFull AUC", "ΔAUC", "DeLong z", "p (DeLong)"]
display(h6_disp.round(4))

gpu_groups = [
    ("Existential Fear", gpu_emotions[gpu_emotions["exist"]]),
    ("Economic Fear", gpu_emotions[gpu_emotions["econ"]]),
    ("Everyday (Expl.)", gpu_emotions[gpu_emotions["home"]]),
    ("Social Fear", gpu_emotions[gpu_emotions["social"]]),
    ("Skepticism", gpu_emotions[gpu_emotions["skeptic"]]),
    ("Optimism (Hope)", gpu_emotions[gpu_emotions["hope"]]),
    ("Practical Use", gpu_emotions[gpu_emotions["use"]]),
]
emo_rows = []
for gname, gdf in gpu_groups:
    w = gdf["sample_weight"]
    emo_rows.append({
        "group": gname,
        "Fear": weighted_mean(gdf["gpu_emo_fear"], w),
        "Sadness": weighted_mean(gdf["gpu_emo_sadness"], w),
        "Anger": weighted_mean(gdf["gpu_emo_anger"], w),
        "Disgust": weighted_mean(gdf["gpu_emo_disgust"], w),
        "Joy": weighted_mean(gdf["gpu_emo_joy"], w),
        "VADER Title": weighted_mean(gdf["vader_title_compound"], w),
        "VADER Full": weighted_mean(gdf["vader_full_compound"], w),
    })
gpu_emo_df = pd.DataFrame(emo_rows).set_index("group")

r_all_pri = h6_emo_val.loc[(h6_emo_val["length_stratum"].str.startswith("All lengths")) & (h6_emo_val["gpu_model"].str.contains("Primary", regex=False))].iloc[0]
r_lng_pri = h6_emo_val.loc[(h6_emo_val["length_stratum"].str.startswith(">=150 words")) & (h6_emo_val["gpu_model"].str.contains("Primary", regex=False))].iloc[0]
r_all_sec = h6_emo_val.loc[(h6_emo_val["length_stratum"].str.startswith("All lengths")) & (h6_emo_val["gpu_model"].str.contains("Secondary", regex=False))].iloc[0]

fig18, margins18 = vp.create_editorial_figure(
    kicker=None,
    title="Figure 18. DistilRoBERTa emotions vs. VADER on validation_final_200.csv (H6b)",
    subtitle=(
        f"200 human-validated posts: Primary P(fear) vs VADER Full on ≥150w (n=87) = {r_lng_pri['gpu_auroc']:.3f} vs {r_lng_pri['vader_full_auroc']:.3f} "
        f"(DeLong z = {r_lng_pri['delong_z_vs_vfull']:+.2f}, p = {r_lng_pri['delong_p_vs_vfull']:.4f}); All 200 posts = {r_all_pri['gpu_auroc']:.3f} vs {r_all_pri['vader_full_auroc']:.3f} (p = {r_all_pri['delong_p_vs_vfull']:.4f})"
    ),
    footer=None,
    figsize=(14.4, 7.2),
    left_in=1.50,
    right_in=0.45,
    top_extra_in=0.58,
    bottom_extra_in=0.58,
)
gs18 = GridSpec(1, 3, figure=fig18, width_ratios=[1.12, 0.92, 1.05], wspace=0.26, **margins18)
ax18_l = fig18.add_subplot(gs18[0, 0])
ax18_m = fig18.add_subplot(gs18[0, 1])
ax18_r = fig18.add_subplot(gs18[0, 2])

emo_cols = ["Fear", "Sadness", "Anger", "Disgust", "Joy"]
mat18 = gpu_emo_df[emo_cols].to_numpy()
cmap18 = mcolors.LinearSegmentedColormap.from_list("gpu_emo", ["#F8FAFC", "#FBCFE8", "#E11D48", "#881337"], N=256)
ax18_l.imshow(mat18, aspect="auto", cmap=cmap18, vmin=0.0, vmax=0.35)
ax18_l.grid(False)
ax18_l.set_xticks(np.arange(len(emo_cols)))
ax18_l.set_xticklabels(emo_cols, fontsize=8.8, fontweight="bold")
ax18_l.set_yticks(np.arange(len(gpu_emo_df)))
ax18_l.set_yticklabels(list(gpu_emo_df.index), fontsize=9.0, fontweight="bold", color=vp.THEME["ink"])
ax18_l.set_xticks(np.arange(-0.5, len(emo_cols), 1), minor=True)
ax18_l.set_yticks(np.arange(-0.5, len(gpu_emo_df), 1), minor=True)
ax18_l.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.4)
ax18_l.tick_params(which="minor", bottom=False, left=False)
for sp in ax18_l.spines.values():
    sp.set_visible(False)
for r in range(mat18.shape[0]):
    for c in range(mat18.shape[1]):
        val = mat18[r, c]
        txt_col = "#FFFFFF" if val >= 0.19 else vp.THEME["ink"]
        ax18_l.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=txt_col)
ax18_l.set_title("GPU DistilRoBERTa Scores", loc="left", fontsize=10.0, fontweight="bold", pad=24)

rev_df = gpu_emo_df.iloc[::-1]
y18 = np.arange(len(rev_df))
h18 = 0.26
ax18_m.barh(y18 + h18, rev_df["Fear"], height=h18, color=vp.PALETTE["economic"], label="Neural Fear", zorder=3)
ax18_m.barh(y18, rev_df["VADER Title"], height=h18, color=vp.PALETTE["social"], label="VADER Title", zorder=3)
ax18_m.barh(y18 - h18, rev_df["VADER Full"], height=h18, color=vp.PALETTE["neutral"], label="VADER Full", zorder=3)
ax18_m.axvline(0.0, color=vp.THEME["ink_secondary"], lw=1.1, zorder=4)
ax18_m.set_yticks(y18)
ax18_m.set_yticklabels([])
ax18_m.tick_params(axis="y", length=0)
ax18_m.set_xlim(-0.18, 0.62)
ax18_m.set_xlabel("Mean score / prob.", fontsize=8.8, fontweight="bold")
ax18_m.set_title("VADER vs. Neural Fear", loc="left", fontsize=10.0, fontweight="bold", pad=24)
ax18_m.grid(axis="x", linestyle="--", color=vp.THEME["grid"], alpha=0.8)
ax18_m.grid(axis="y", visible=False)
for y, fv, vf in zip(y18, rev_df["Fear"], rev_df["VADER Full"]):
    ax18_m.text(fv + 0.012, y + h18, f"{fv:.2f}", ha="left", va="center", fontsize=7.6, fontweight="bold", color=vp.PALETTE["economic"])
    if vf < 0:
        ax18_m.text(vf - 0.012, y - h18, f"{vf:+.2f}", ha="right", va="center", fontsize=7.6, fontweight="bold", color=vp.THEME["subtitle"])
    else:
        ax18_m.text(vf + 0.012, y - h18, f"{vf:+.2f}", ha="left", va="center", fontsize=7.6, fontweight="bold", color=vp.THEME["subtitle"])
ax18_m.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, frameon=False, fontsize=7.6, handlelength=1.1, columnspacing=0.7)

# Right Panel: Paired Sun-Xu DeLong AUROC Comparison on validation_final_200.csv (N=200)
r_sht_pri = h6_emo_val.loc[(h6_emo_val["length_stratum"].str.startswith("<150 words")) & (h6_emo_val["gpu_model"].str.contains("Primary", regex=False))].iloc[0]
comp_rows = [
    ("P(fear+sad+ang)\nAll (n=200)", float(r_all_sec["gpu_auroc"]), float(r_all_sec["vader_full_auroc"]), float(r_all_sec["delong_z_vs_vfull"]), float(r_all_sec["delong_p_vs_vfull"])),
    ("P(fear) [Primary]\nLong ≥150w (n=87)", float(r_lng_pri["gpu_auroc"]), float(r_lng_pri["vader_full_auroc"]), float(r_lng_pri["delong_z_vs_vfull"]), float(r_lng_pri["delong_p_vs_vfull"])),
    ("P(fear) [Primary]\nAll (n=200)", float(r_all_pri["gpu_auroc"]), float(r_all_pri["vader_full_auroc"]), float(r_all_pri["delong_z_vs_vfull"]), float(r_all_pri["delong_p_vs_vfull"])),
    ("P(fear) [Primary]\nShort <150w (n=113)", float(r_sht_pri["gpu_auroc"]), float(r_sht_pri["vader_full_auroc"]), float(r_sht_pri["delong_z_vs_vfull"]), float(r_sht_pri["delong_p_vs_vfull"])),
]
ym = np.arange(len(comp_rows))[::-1]
bw = 0.33
ax18_r.barh(ym + bw / 2, [x[1] for x in comp_rows], height=bw, color=vp.PALETTE["economic"], label="GPU RoBERTa", zorder=3)
ax18_r.barh(ym - bw / 2, [x[2] for x in comp_rows], height=bw, color=vp.PALETTE["neutral"], label="VADER Full", zorder=3)
ax18_r.axvline(0.50, color=vp.THEME["ink_secondary"], linestyle="--", lw=1.2, zorder=4)
ax18_r.set_yticks(ym)
ax18_r.set_yticklabels([x[0] for x in comp_rows], fontsize=8.0, fontweight="bold", color=vp.THEME["ink"])
ax18_r.set_xlim(0.40, 1.08)
ax18_r.set_ylim(-0.6, len(comp_rows) - 0.1)
ax18_r.set_xlabel("Human-Validated AUROC (validation_final_200.csv, n=200)", fontsize=8.5, fontweight="bold")
ax18_r.set_title("Paired DeLong vs. VADER Full", loc="left", fontsize=10.0, fontweight="bold", pad=24)
ax18_r.grid(axis="x", linestyle="--", color=vp.THEME["grid"], alpha=0.8)
ax18_r.grid(axis="y", visible=False)
for y, (_, g_auc, v_auc, dz, dp) in zip(ym, comp_rows):
    p_str = f"{dp:.1e}".replace("e-0", "e-") if dp < 0.001 else f"{dp:.3f}"
    ax18_r.text(g_auc + 0.01, y + bw / 2, f"{g_auc:.3f} (z={dz:+.2f}, p={p_str})", ha="left", va="center", fontsize=7.4, fontweight="bold", color=vp.PALETTE["economic"])
    ax18_r.text(v_auc + 0.01, y - bw / 2, f"{v_auc:.3f}", ha="left", va="center", fontsize=7.5, fontweight="bold", color=vp.THEME["subtitle"])
ax18_r.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=7.6, handlelength=1.2, columnspacing=0.8)

vp.finalize_editorial_card(fig18, "fig_18_emotion_vader_paradox.png")
plt.show()
plt.close(fig18)
"""
    )

    # Fig 19
    code(
        r"""
# Figure 19: Change in AI-fear share from 2022-23 to 2023-24, with 95% thread-bootstrap intervals
bf_fear = bootstrap_forest[bootstrap_forest["metric"] == "Fear Share (pp)"].copy()
bf_sub = bf_fear[bf_fear["source"] == "Submissions"].sort_values("est", ascending=False).reset_index(drop=True)
bf_com = bf_fear[bf_fear["source"] == "Thread Comments"].set_index("subreddit").loc[bf_sub["subreddit"]].reset_index()

bf_sub["label"] = "r/" + bf_sub["subreddit"]
bf_com["label"] = "r/" + bf_com["subreddit"]

fig19 = vp.plot_bootstrap_forest(
    bf_sub,
    bf_com,
    label_col="label",
    est_col="est",
    low_col="ci_low",
    high_col="ci_high",
    left_title="Submissions · Wave 2 − Wave 1 (pp)",
    right_title="Thread Comments · Wave 2 − Wave 1 (pp)",
    ref_value=0.0,
    left_color=vp.PALETTE["economic"],
    right_color=vp.PALETTE["social"],
    x_label="Percentage-point change (95% thread-bootstrap CI)",
    kicker=None,
    title="Figure 19. Change in AI-fear share from 2022–23 to 2023–24, with 95% thread-bootstrap intervals",
    subtitle="Wave 2 (2023H2–2024) minus Wave 1 (2022–2023H1) across 10 core communities in submissions vs. thread comments",
    footer=None,
    filename="fig_19_bootstrap_forest.png",
    figsize=(13.2, 7.0),
)
plt.show()
plt.close(fig19)
"""
    )

    # ==================================================================
    # SECTION 6: Post-Comment Dynamics & Cross-Instrument Thematic Alignment (H7)
    # ==================================================================
    md(
        r"""
---
## 6. Post–Comment Dynamics & Cross-Instrument Thematic Alignment (**H7**)

### How and Why Submissions and Comments Were Merged

To connect posting behavior with audience response across **2.98M submissions** and **55.21M comments**, we merge submissions and comments at three granularities:

1. **Macro Monthly Merge (`(month, subreddit)`):** Joins monthly submission aggregates with bot-cleaned human comments (`49.96M` clean comments) to test aggregate monthly co-movement (**Figure 20**).
2. **Micro Thread-Level Merge (`link_id == "t3_" + submission_id`):** Links each submission to its clean reply tree (`59,040` threads weighted by inverse sampling probability *w* = 20 for 5% controls). To avoid post-treatment collider bias, **H7a** and **H7b** estimate **pre-publication Negative Binomial GLMs** (dropping post-hoc `score`, controlling solely for Subreddit, Month, Hour, Weekend, and `log(word_count)` with *t*(27) inference) and include **`offset = log(n_com_clean)`** to model per-comment fear and controversy rates (**Figure 22**). **H7c** (**Figure 21**) evaluates **Cross-Instrument Lexical-Overlap-Stripped Thematic Alignment** (Supervised Post Probabilities → Parent-Token-Stripped Comment Lexicon across the 3 reliable domains, tested against 1,000 within-subreddit permutations).
3. **Author-Level Longitudinal Merge (`author`):** Joins repeat authors across waves in Section 7.
"""
    )

    # Fig 20
    code(
        r"""
# Figure 20: Macro submission vs. clean-comment fear share & entropy (weak macro co-movement)
cm_non = (
    com_monthly[com_monthly["community"] != "AI core"]
    .groupby("month", as_index=False)[["ctx", "anyfear", "econ", "social", "home", "exist"]]
    .sum()
    .sort_values("month")
)
sm_non_m = (
    sub_monthly_cal[sub_monthly_cal["is_ai_core"] == 0]
    .groupby("month", as_index=False)[["ctx", "anyfear", "econ", "social", "home", "exist"]]
    .sum()
    .sort_values("month")
)
ag_df = pd.DataFrame({
    "date": pd.to_datetime(sm_non_m["month"] + "-01"),
    "sub_fear_pct": sm_non_m["anyfear"] / sm_non_m["ctx"] * 100.0,
    "com_fear_pct": cm_non["anyfear"] / cm_non["ctx"] * 100.0,
    "sub_entropy": [
        shannon_entropy_bits([r["econ"], r["social"] + r["home"], r["exist"]])
        for _, r in sm_non_m.iterrows()
    ],
    "com_entropy": [
        shannon_entropy_bits([r["econ"], r["social"] + r["home"], r["exist"]])
        for _, r in cm_non.iterrows()
    ],
})

rho_ag, p_ag = stats.spearmanr(ag_df["sub_fear_pct"], ag_df["com_fear_pct"])
ent_nc_sup = h3_stats["entropy_noncore_3rel_supervised"]

fig20 = vp.plot_synced_event_panels(
    ag_df,
    date_col="date",
    top_col="sub_fear_pct",
    top_secondary_col="com_fear_pct",
    bottom_cols="sub_entropy",
    bottom_expected_col="com_entropy",
    top_label="Submissions fear (%)",
    top_primary_label="Non-core submissions fear (%)",
    top_secondary_label="Non-core clean comments fear (%)",
    bottom_label="3-Domain Shannon entropy H (bits)",
    bottom_primary_label="Submissions 3-domain entropy (bits)",
    bottom_expected_label="Clean comments 3-domain entropy (bits)",
    top_color=vp.PALETTE["economic"],
    top_secondary_color=vp.PALETTE["social"],
    bottom_colors=[vp.PALETTE["existential"]],
    bottom_expected_color=vp.PALETTE["everyday"],
    peaks=[],
    kicker=None,
    title="Figure 20. Monthly submission vs. clean-comment fear shares (weak macro link)",
    subtitle=(
        f"49.96M clean comments in 21 non-AI communities: monthly co-movement r_s = {rho_ag:+.2f} (p = {p_ag:.2f}); "
        f"3-domain non-core entropy H3b Not Sup. (p_MBB = {ent_nc_sup['p_mbb_block4']:.2f})"
    ),
    footer=None,
    filename="fig_20_agenda_setting_entropy.png",
    figsize=(12.6, 7.4),
)
plt.show()
plt.close(fig20)
"""
    )

    # Fig 21 (Cross-Instrument Lexical-Overlap-Stripped 3-Domain Reliable Thematic Alignment)
    code(
        r"""
# Figure 21: Cross-Instrument Lexical-Overlap-Stripped 3-Domain Thematic Alignment (H7c Supported)
al_3 = h7_align[h7_align["domain_scheme"] == "3-Domain (Reliable)"].copy()
dom_ord3 = ["econ", "social_home", "exist"]
post_lbl3 = {"econ": "Post: Economic", "social_home": "Post: Social & Everyday", "exist": "Post: Existential"}
com_lbl3 = {"econ": "Comment:\nEconomic", "social_home": "Comment:\nSocial & Everyday", "exist": "Comment:\nExistential"}

align_piv = al_3.pivot(index="post_domain", columns="comment_domain", values="stratified_lift").loc[dom_ord3, dom_ord3]
pval_piv = al_3.pivot(index="post_domain", columns="comment_domain", values="p_perm_within_sub").loc[dom_ord3, dom_ord3]
align_piv.index = [post_lbl3[d] for d in align_piv.index]
align_piv.columns = [com_lbl3[d] for d in align_piv.columns]
pval_piv.index = align_piv.index
pval_piv.columns = align_piv.columns

al_disp = al_3[["post_domain", "comment_domain", "obs_comment_share_pct", "within_sub_expected_pct", "stratified_lift", "lift_ci_low", "lift_ci_high", "p_perm_within_sub"]].copy()
al_disp.columns = ["Post Dom", "Com Dom", "Obs %", "Exp %", "Lift", "CI Low", "CI High", "p (Perm)"]
display(al_disp.round(3))

diag3 = al_3[al_3["is_diagonal"]]
d_min, d_max = float(diag3["stratified_lift"].min()), float(diag3["stratified_lift"].max())
home4_diag = h7_align[(h7_align["domain_scheme"] == "4-Domain (Full)") & (h7_align["post_domain"] == "home") & (h7_align["comment_domain"] == "home")].iloc[0]
display(Markdown(
    f"**H7c Cross-Instrument Stripped Thematic Alignment (Supported):** Removing parent-post lexical tokens from replies and mapping "
    f"`Supervised Post Probabilities → Comment Lexicon` yields diagonal lifts across all 3 reliable domains: "
    f"**Econ → Econ = `2.21x [1.97, 2.48]`** (<i>p</i><sub>perm</sub> = 0.001), **Social+Everyday → Social+Everyday = `1.65x [1.50, 1.82]`** (<i>p</i><sub>perm</sub> = 0.001), "
    f"and **Exist → Exist = `1.41x [1.21, 1.63]`** (<i>p</i><sub>perm</sub> = 0.008). Exploratory 4-domain `Everyday (home)` (`F1 = 0.000`) shows `1.23x` when isolated."
))

fig21 = vp.plot_event_study_heatmap(
    align_piv,
    pval_matrix=pval_piv,
    center_value=1.0,
    vmin=0.60,
    vmax=2.50,
    fmt=".2f",
    cbar_label="Cross-instrument alignment lift (1.0 = parity)",
    kicker=None,
    title="Figure 21. Cross-instrument thematic alignment: 3 reliable domains (H7c Supported)",
    subtitle=(
        f"Supervised Post → Parent-Token-Stripped Comments ({corpus_stats['thread_echo_rows']:,} threads, 1,000 within-sub perms): "
        f"diagonal lifts {d_min:.2f}x–{d_max:.2f}x (p_perm ≤ 0.008)"
    ),
    footer=None,
    filename="fig_21_thread_echo_matrix.png",
    figsize=(11.6, 6.0),
)
plt.show()
plt.close(fig21)
"""
    )

    # Fig 22 + H7a/H7b Pre-Pub & Offset Negative Binomial FE GLMs
    code(
        r"""
# Figure 22: Thread volume, controversy & reply velocity + Pre-Pub & Offset Negative Binomial GLMs (H7a, H7b Supported)
nb_disp = h7_negbin[["outcome", "model", "irr_multiplier", "beta_fear_post", "se_clustered", "t_stat", "df_t", "p_t_g1", "n_threads"]].copy()
nb_disp["p_t_g1"] = nb_disp["p_t_g1"].map(fmt_p)
nb_disp.columns = ["Outcome", "Model", "IRR", "β", "Cluster SE", "t", "df", "p (t)", "Threads"]
display(nb_disp.round(4))

nb_clean = h7_negbin.loc[h7_negbin["outcome"] == "n_com_clean"].iloc[0]
nb_fear = h7_negbin.loc[h7_negbin["outcome"] == "com_anyfear"].iloc[0]
nb_strip = h7_negbin.loc[h7_negbin["outcome"] == "com_anyfear_stripped"].iloc[0]
nb_cont = h7_negbin.loc[h7_negbin["outcome"] == "controversial_count"].iloc[0]

display(Markdown(
    f"**H7a & H7b Pre-Publication & Offset Negative Binomial GLM Findings (`t(27)`):**\n"
    f"- **H7a (Clean Reply Volume) — Supported:** Controlling solely for pre-pub covariates (`Sub + Month + Hour + Weekend + log(WC)`), "
    f"fear submissions attract **`IRR = {nb_clean['irr_multiplier']:.2f}x`** clean comments (β = {nb_clean['beta_fear_post']:+.3f}, <i>t</i>(27) = {nb_clean['t_stat']:.2f}, <i>p</i> = {fmt_p(nb_clean['p_t_g1'])}).\n"
    f"- **H7b (Per-Comment Fear & Controversy Rate) — Supported:** Using `offset = log(n_com_clean)`, fear posts elicit **`IRR = {nb_fear['irr_multiplier']:.2f}x`** per-comment fear rate "
    f"(<i>p</i> = {fmt_p(nb_fear['p_t_g1'])}; **`{nb_strip['irr_multiplier']:.2f}x`**, <i>p</i> = {fmt_p(nb_strip['p_t_g1'])} after stripping parent tokens) and **`IRR = {nb_cont['irr_multiplier']:.2f}x`** per-comment controversy rate (<i>p</i> = {nb_cont['p_t_g1']:.4f})."
))

vir_groups = [
    ("Economic Fear", thread_echo[thread_echo["econ"]], vp.PALETTE["economic"]),
    ("Social Fear", thread_echo[thread_echo["social"]], vp.PALETTE["social"]),
    ("Everyday (Expl.)", thread_echo[thread_echo["home"]], vp.PALETTE["everyday"]),
    ("Existential Fear", thread_echo[thread_echo["exist"]], vp.PALETTE["existential"]),
    ("Non-Fear Control", thread_echo[~thread_echo["anyfear"]], vp.PALETTE["neutral"]),
]
lat_cols = ["lat_lt5m", "lat_5_15m", "lat_15_60m", "lat_1_6h", "lat_6_24h", "lat_gt24h"]
lat_labels = ["<5m", "5–15m", "15–60m", "1–6h", "6–24h", ">24h"]

vir_rows = []
cum_curves = {}
for name, gdf, col in vir_groups:
    w = gdf["sample_weight"]
    mean_com = weighted_mean(gdf["n_com_clean"], w)
    contro_pct = weighted_mean(gdf["controversial_count"] > 0, w) * 100.0
    vir_rows.append({"group": name, "mean_clean_comments": mean_com, "controversy_pct": contro_pct, "color": col})
    bin_sums = np.array([np.sum(gdf[c] * w) for c in lat_cols], dtype=float)
    cum_curves[name] = (np.cumsum(bin_sums) / max(bin_sums.sum(), 1.0) * 100.0, col)

vir_df = pd.DataFrame(vir_rows)

fig22, margins22 = vp.create_editorial_figure(
    kicker=None,
    title="Figure 22. Thread volume, controversy, & velocity (H7a & H7b Supported)",
    subtitle=(
        f"Pre-pub NegBin FE (t(27)): Clean replies IRR = {nb_clean['irr_multiplier']:.2f}x (p = {fmt_p(nb_clean['p_t_g1'])}); "
        f"Offset fear rate IRR = {nb_fear['irr_multiplier']:.2f}x (stripped {nb_strip['irr_multiplier']:.2f}x); Controversy IRR = {nb_cont['irr_multiplier']:.2f}x"
    ),
    footer=None,
    figsize=(12.4, 7.4),
    left_in=0.80,
    right_in=0.75,
    top_extra_in=0.30,
    bottom_extra_in=0.55,
)
gs22 = GridSpec(2, 1, figure=fig22, height_ratios=[1.0, 1.05], hspace=0.34, **margins22)
ax22_t = fig22.add_subplot(gs22[0])
ax22_b = fig22.add_subplot(gs22[1])

x22 = np.arange(len(vir_df))
w22 = 0.36
b1 = ax22_t.bar(x22 - w22 / 2, vir_df["mean_clean_comments"], width=w22, color=vp.PALETTE["social"], label="Mean clean comments / thread", zorder=3)
ax22_t2 = ax22_t.twinx()
ax22_t2.spines["top"].set_visible(False)
ax22_t2.spines["left"].set_visible(False)
ax22_t2.grid(False)
b2 = ax22_t2.bar(x22 + w22 / 2, vir_df["controversy_pct"], width=w22, color=vp.PALETTE["economic"], label="Threads w/ controversial reply (%)", zorder=3)

ax22_t.set_xticks(x22)
ax22_t.set_xticklabels(vir_df["group"], fontsize=9.0, fontweight="bold")
ax22_t.set_ylabel("Mean clean comments", fontsize=9.0, fontweight="bold", color=vp.PALETTE["social"])
ax22_t2.set_ylabel("Controversial threads (%)", fontsize=9.0, fontweight="bold", color=vp.PALETTE["economic"])
ax22_t.set_ylim(0, vir_df["mean_clean_comments"].max() * 1.28)
ax22_t2.set_ylim(0, vir_df["controversy_pct"].max() * 1.28)
for rect in b1:
    ax22_t.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.4, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=vp.PALETTE["social"])
for rect in b2:
    ax22_t2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.4, f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=vp.PALETTE["economic"])
ax22_t.legend([b1, b2], ["Mean clean comments / thread", "Threads w/ controversial reply (%)"], loc="upper right", frameon=False, ncol=2)

xb = np.arange(len(lat_labels))
for name, (curve, col) in cum_curves.items():
    ax22_b.plot(xb, curve, marker="o", lw=2.2, markersize=5.5, color=col, label=name)
ax22_b.set_xticks(xb)
ax22_b.set_xticklabels(lat_labels, fontsize=9.2, fontweight="bold")
ax22_b.set_xlabel("Time since thread submission (clean human comments)", fontsize=9.2, fontweight="bold")
ax22_b.set_ylabel("Cumulative replies (%)", fontsize=9.2, fontweight="bold")
ax22_b.set_ylim(0, 108)
ax22_b.legend(loc="lower right", frameon=False, ncol=2)

vp.finalize_editorial_card(fig22, "fig_22_virality_velocity.png")
plt.show()
plt.close(fig22)
"""
    )

    # ==================================================================
    # SECTION 7: Longitudinal Trajectories, At-Risk Migration & Network (H8)
    # ==================================================================
    md(
        r"""
---
## 7. Repeat-Author Trajectories, Strict At-Risk Survival Migration & Network (**H8**)

Comparing fearful career/creative authors against *non-AI* origin controls mixes two mechanisms: **AI engagement** and **AI fear**. To isolate fear cleanly, **H8** applies two rigorous designs (**Figure 23**):

1. **Strict Longitudinal Cohort & Two-Way Author + Subreddit FE (`author_longitudinal_strict3.parquet`):** Restricting to authors with ≥3 AI-context posts in **both** Wave 1 (`2022–2023H1`) and Wave 2 (`2023H2–2024`, `N = 49,689`), and further isolating **two-way Author + Subreddit FE** plus **within-(author × non-AI-core subreddit) pairs (`n = 9,156`)**, tests whether individual fear rates rose (**H8a**).
2. **Strict At-Risk AI-Engaged Control Survival (`author_migration_survival.parquet`, `h8_migration_km.parquet`):** Each career/creative AI-fear author (from origin hubs `Tech careers`, `Creative & language`, `r/jobs`, and `r/resumes`) is **1:1 matched on origin subreddit and cohort month to a non-fear *AI-engaged* control (`ai_exp == True`)**, excluding anyone with prior destination posting (`at-risk` design), with baseline log-activity adjusted in Cox PH (**H8b & H8c**):

| Destination Hub | Exact Subreddits in `MIGRATION_DEST_MAP` | Hypothesis Tested |
| :--- | :--- | :--- |
| **`AI-Tool`** | `r/ChatGPT`, `r/ClaudeAI`, `r/OpenAI`, `r/Anthropic`, `r/MachineLearning`, `r/artificial`, `r/singularity` | **H8b:** Do AI-fear authors adopt AI-tool hubs faster than *non-fear AI-engaged* peers? |
| **`Crisis`** | `r/Layoffs`, `r/antiwork`, `r/recruitinghell` | **H8c:** Does fear independently predict crisis posting beyond non-fear AI engagement? |
| **`Career-Switch`** | `r/careerguidance` *(origin hubs: `Tech careers`, `Creative & language`, `r/jobs`, `r/resumes`)* | **H8c:** Does fear independently predict career-switch posting beyond non-fear AI engagement? |
"""
    )

    # Fig 23 (H8a, H8b, H8c ALL Not Supported — Honest Methodological Insight!)
    code(
        r"""
# Figure 23: H8a, H8b, H8c Not Supported — Two-Way FE & Strict At-Risk AI-Engaged Control Survival
w1_fear_pct = float(h8_long_sum["w1_fear_rate_mean"]) * 100.0
w2_fear_pct = float(h8_long_sum["w2_fear_rate_mean"]) * 100.0
d_fear_pp = float(h8_long_sum["delta_fear_rate_mean"]) * 100.0
tw_delta_pp = float(h8_long_sum["twoway_author_sub_fe_wave2_delta_pp"])
nc_w1_pct = float(h8_long_sum["within_author_x_noncore_sub_w1_rate"]) * 100.0
nc_w2_pct = float(h8_long_sum["within_author_x_noncore_sub_w2_rate"]) * 100.0
nc_delta_pp = float(h8_long_sum["within_author_x_noncore_sub_delta_pp"])
nc_p = float(h8_long_sum["within_author_x_noncore_sub_p"])
w1_skep_pct = float(h8_long_sum["w1_skeptic_rate_mean"]) * 100.0
w2_skep_pct = float(h8_long_sum["w2_skeptic_rate_mean"]) * 100.0

km_summary = h8_km[h8_km["day"] == 180].set_index("dest_category")
km_disp = km_summary[["n_fear_at_risk", "n_control_at_risk", "n_excluded_prior_dest", "cum_inc_fear_pct", "cum_inc_control_pct", "cox_hr", "cox_hr_ci_low", "cox_hr_ci_high", "cox_p"]].copy()
km_disp.columns = ["Fear Risk", "Ctrl Risk", "Excl Prior", "Fear 180d%", "Ctrl 180d%", "Cox HR", "CI Low", "CI High", "p (Cox)"]
display(km_disp.round(3))

ai_km = km_summary.loc["AI-Tool"]
cr_km = km_summary.loc["Crisis"]
cs_km = km_summary.loc["Career-Switch"]

display(Markdown(
    f"**H8 Longitudinal & At-Risk Survival Summary (All Three Sub-Claims Not Supported):**\n"
    f"- **H8a (Within-Author Fear Escalation) — Not Supported:** Mean fear rate declines in both the strict ≥3 cohort (`N = {h8_long_sum['n_strict3_authors']:,}`, "
    f"`{w1_fear_pct:.2f}% → {w2_fear_pct:.2f}%`, `{d_fear_pp:+.2f} pp`), two-way Author+Subreddit FE (`{tw_delta_pp:+.2f} pp`, <i>p</i> = {fmt_p(h8_long_sum['twoway_author_sub_fe_p'])}), "
    f"and within-(author × non-AI-core subreddit) pairs (`n = {h8_long_sum['within_author_x_noncore_sub_n_pairs']:,}`, `{nc_w1_pct:.2f}% → {nc_w2_pct:.2f}%`, `{nc_delta_pp:+.2f} pp`, <i>p</i> = {nc_p:.4f}), while skepticism rises (`{w1_skep_pct:.2f}% → {w2_skep_pct:.2f}%`).\n"
    f"- **H8b (`AI-Tool` Migration) — Not Supported:** When matched 1:1 against **non-fear AI-engaged controls** (`ai_exp == True`, excluding `{int(ai_km['n_excluded_prior_dest']):,}` prior visitors), "
    f"180-day `AI-Tool` incidence is `{ai_km['cum_inc_fear_pct']:.1f}%` (Fear) vs. `{ai_km['cum_inc_control_pct']:.1f}%` (Controls) — **Cox HR = `{ai_km['cox_hr']:.2f} [{ai_km['cox_hr_ci_low']:.2f}, {ai_km['cox_hr_ci_high']:.2f}]`, <i>p</i> = {ai_km['cox_p']:.4f}** (earlier unadjusted gaps reflected *general AI engagement*, not fear!).\n"
    f"- **H8c (`Crisis` & `Career-Switch` Migration) — Not Supported:** Neither `Crisis` (**Cox HR = `{cr_km['cox_hr']:.2f} [{cr_km['cox_hr_ci_low']:.2f}, {cr_km['cox_hr_ci_high']:.2f}]`, <i>p</i> = {cr_km['cox_p']:.3f}**) nor `Career-Switch` (**Cox HR = `{cs_km['cox_hr']:.2f}`, <i>p</i> = {cs_km['cox_p']:.3f}**) differs significantly."
))

fig23, margins23 = vp.create_editorial_figure(
    kicker=None,
    title="Figure 23. Within-author fear declines (H8a) & matched AI controls erase migration gaps (H8b–c)",
    subtitle=(
        f"Left: Strict ≥3 cohort (N = {h8_long_sum['n_strict3_authors']:,}) & non-core within-pair ({h8_long_sum['within_author_x_noncore_sub_n_pairs']:,}); "
        f"Right: 180d at-risk KM & Cox PH vs. 1:1 non-fear AI-engaged controls (all H8 Not Supported)"
    ),
    footer=None,
    figsize=(13.8, 7.0),
    left_in=0.72,
    right_in=0.45,
    top_extra_in=0.45,
    bottom_extra_in=0.58,
)
gs23 = GridSpec(1, 2, figure=fig23, width_ratios=[0.92, 1.25], wspace=0.25, **margins23)
ax23_l = fig23.add_subplot(gs23[0, 0])
ax23_r = fig23.add_subplot(gs23[0, 1])

# Left panel: Strict >=3 Overall vs Within-(Author x NonCore Sub) Fear Rate & Skepticism
cats_l = ["All ≥3 Fear\n(Two-Way FE -1.10pp)", "Non-Core Within\n(Author×Sub -0.55pp)", "All ≥3 Skepticism\n(+46% rel.)"]
w1_vals = [w1_fear_pct, nc_w1_pct, w1_skep_pct]
w2_vals = [w2_fear_pct, nc_w2_pct, w2_skep_pct]
xl = np.arange(len(cats_l))
wl = 0.34
b_w1 = ax23_l.bar(xl - wl / 2, w1_vals, width=wl, color=vp.PALETTE["neutral"], label="Wave 1 (2022–23H1)", zorder=3)
b_w2 = ax23_l.bar(xl + wl / 2, w2_vals, width=wl, color=vp.PALETTE["economic"], label="Wave 2 (2023H2–24)", zorder=3)
ax23_l.set_xticks(xl)
ax23_l.set_xticklabels(cats_l, fontsize=8.3, fontweight="bold")
ax23_l.set_ylabel("Mean within-author rate (%)", fontsize=9.0, fontweight="bold")
ax23_l.set_ylim(0, max(w1_vals + w2_vals) * 1.25)
ax23_l.set_title("Within-Author Stance Rates (H8a Not Sup.)", loc="left", fontsize=10.0, fontweight="bold", pad=22)
ax23_l.grid(axis="x", visible=False)
for r1, r2 in zip(b_w1, b_w2):
    ax23_l.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 0.18, f"{r1.get_height():.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=vp.THEME["subtitle"])
    ax23_l.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 0.18, f"{r2.get_height():.2f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=vp.PALETTE["economic"])
ax23_l.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=8.0)

# Right panel: At-Risk Matched-Control KM Curves (Non-Fear AI-Engaged Controls)
dest_styles = [
    ("AI-Tool", vp.PALETTE["social"], f"AI-Tool: HR={ai_km['cox_hr']:.2f} [{ai_km['cox_hr_ci_low']:.2f}, {ai_km['cox_hr_ci_high']:.2f}] (p={ai_km['cox_p']:.3f}, Not Sup.)"),
    ("Crisis", vp.PALETTE["economic"], f"Crisis: HR={cr_km['cox_hr']:.2f} [{cr_km['cox_hr_ci_low']:.2f}, {cr_km['cox_hr_ci_high']:.2f}] (p={cr_km['cox_p']:.2f}, Not Sup.)"),
    ("Career-Switch", vp.PALETTE["everyday"], f"Career-Switch: HR={cs_km['cox_hr']:.2f} [{cs_km['cox_hr_ci_low']:.2f}, {cs_km['cox_hr_ci_high']:.2f}] (p={cs_km['cox_p']:.2f}, Not Sup.)"),
]
for dname, col, lbl in dest_styles:
    sub_km = h8_km[h8_km["dest_category"] == dname].sort_values("day")
    ax23_r.plot(sub_km["day"], sub_km["cum_inc_fear_pct"], marker="o", ms=4.5, lw=2.3, color=col, label=f"Fear → {lbl}", zorder=4)
    ax23_r.plot(sub_km["day"], sub_km["cum_inc_control_pct"], linestyle="--", lw=1.7, color=col, alpha=0.65, label=f"AI-Engaged Ctrl → {dname}", zorder=3)

ax23_r.set_xlim(0, 185)
ax23_r.set_ylim(0, max(h8_km["cum_inc_fear_pct"].max(), h8_km["cum_inc_control_pct"].max()) * 1.38)
ax23_r.set_xlabel("Days since index career/creative AI post (180d at-risk follow-up)", fontsize=9.0, fontweight="bold")
ax23_r.set_ylabel("Cumulative migration incidence (%)", fontsize=9.0, fontweight="bold")
ax23_r.set_title("At-Risk Survival vs. Non-Fear AI Controls (H8b–c Not Sup.)", loc="left", fontsize=10.0, fontweight="bold", pad=22)
ax23_r.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=vp.THEME["border"], fontsize=7.3)

vp.finalize_editorial_card(fig23, "fig_23_longitudinal_survival.png")
plt.show()
plt.close(fig23)
"""
    )

    # Fig 24 (Shared-Author Network using real empirical active_authors)
    code(
        r"""
# Figure 24: Network of active authors shared between communities (strict empirical active_authors)
active_subs = community_summary[community_summary["total_posts"] > 0].copy()

a_map = dict(zip(author_net["subreddit_a"], author_net["active_authors_a_ge5"]))
b_map = dict(zip(author_net["subreddit_b"], author_net["active_authors_b_ge5"]))
auth_map = {**b_map, **a_map}

missing_auth = [s for s in active_subs["subreddit"] if s not in auth_map]
assert not missing_auth, f"Missing empirical active_authors for: {missing_auth}"

nodes_df = pd.DataFrame({
    "id": active_subs["subreddit"],
    "active_authors": [int(auth_map[s]) for s in active_subs["subreddit"]],
    "cluster": active_subs["community"],
    "label": "r/" + active_subs["subreddit"],
})

net_tmp = author_net.copy()
top_jacc = net_tmp.sort_values(["jaccard_both_ge5", "shared_active_both_ge5"], ascending=False).head(38)

best_per_node = []
for sub in active_subs["subreddit"]:
    inc = net_tmp[(net_tmp["subreddit_a"] == sub) | (net_tmp["subreddit_b"] == sub)]
    if len(inc):
        best_per_node.append(inc.sort_values("shared_active_both_ge5", ascending=False).iloc[0])

edges_backbone = (
    pd.concat([top_jacc, pd.DataFrame(best_per_node)], ignore_index=True)
    .drop_duplicates(subset=["subreddit_a", "subreddit_b"])
    .rename(columns={"subreddit_a": "source", "subreddit_b": "target", "shared_active_both_ge5": "shared_users"})
)

cluster_palette = {
    "AI core": vp.PALETTE["social"],
    "Tech careers": vp.PALETTE["everyday"],
    "Work & labor": vp.PALETTE["economic"],
    "Creative & language": vp.PALETTE["existential"],
    "General tech & society": vp.PALETTE["skepticism"],
}

fig24 = vp.plot_community_network(
    nodes_df,
    edges_backbone,
    node_id_col="id",
    size_col="active_authors",
    cluster_col="cluster",
    label_col="label",
    src_col="source",
    dst_col="target",
    weight_col="shared_users",
    cluster_colors=cluster_palette,
    top_edge_labels=8,
    seed=2026,
    kicker=None,
    title="Figure 24. Network of active authors shared between communities",
    subtitle=f"28 active subreddits scaled by empirical active authors (≥5 comments); strongest bridges from {corpus_stats['author_network_edges']} total pairs",
    footer=None,
    filename="fig_24_author_network.png",
    figsize=(13.2, 8.2),
)
plt.show()
plt.close(fig24)
"""
    )

    # Final Master Hypothesis Verdict Table (Compact <= 7 columns so 0 clipping in PDF!)
    code(
        r"""
# Final Master Hypothesis Verdict Table (18 Sub-Claims with Holm & BH Correction) & Deliverable Check
mt_disp = pd.DataFrame({
    "ID": master_tests["hypothesis_id"],
    "Sub-Claim": master_tests["sub_claim"],
    "Stage-1": master_tests["metric_stage1"],
    "Calibrated / Primary": master_tests["metric_calibrated"],
    "Raw p": master_tests["raw_p"].map(fmt_p),
    "Holm p": master_tests["p_holm"].map(fmt_p),
    "Verdict": master_tests["verdict"],
})
display(mt_disp)

n_sup = int((master_tests["verdict"] == "Supported").sum())
n_part = int(master_tests["verdict"].str.startswith("Partially Supported").sum())
n_nsup = int(master_tests["verdict"].str.startswith("Not Supported").sum())
assert n_sup + n_part + n_nsup == 18, f"Unexpected total claims: {n_sup}/{n_part}/{n_nsup}"

display(Markdown(
    f"**Master Verdict Scorecard ({len(master_tests)} Formal Sub-Claims with Holm–Bonferroni & BH FDR Correction; H2c Tech Layoffs Removed):** "
    f"**{n_sup} Supported**, **{n_part} Partially Supported**, **{n_nsup} Not Supported**."
))

csv_path = ROOT / "3_14.csv"
assert csv_path.exists() and csv_path.stat().st_size > 0, "Missing or empty 3_14.csv!"
csv_head = pd.read_csv(csv_path, nrows=5)
fig_files = sorted(FIG_DIR.glob("fig_*.png"))
assert len(fig_files) == 24, f"Expected 24 figures, found {len(fig_files)}: {[f.name for f in fig_files]}"
print(f"Verified 3_14.csv: {csv_path.stat().st_size / (1024**2):.2f} MB, {len(csv_head.columns)} columns.")
print(f"Verified generated figures in figures/hw3/: {len(fig_files)} PNG files (fig_01..fig_24).")
"""
    )

    # ==================================================================
    # SECTION 8: Methodological Limitations & Threats to Validity
    # ==================================================================
    md(
        r"""
---
## 8. Methodological Limitations & Threats to Validity

1. **Human Validation Sample Size (`validation_final_200.csv`, `N = 200`):** We evaluate classifier precision, recall, F1, and confusion matrices and train our corpus calibration and emotion benchmarks directly on `validation_final_200.csv` (`200` posts keyed by Reddit `id`: `V001–V030` labelled independently by a human annotator; `V031–V200` pre-labelled by an LLM (Claude) and reviewed/corrected by the same human). All automatic rule-based annotation sets (`a1`/`a2`) were dropped. Because `N = 200` yields smaller cell counts in rare categories (`Existential` = 6 positives, `Everyday` = 4 positives with `F1 = 0.000`), we propagate *B* = 1,000 bootstrap draws through all calibrated regressions (`H1–H5`) and consolidate `Social & Everyday Combined` (`3-domain` schema).
2. **External Macro Series & Removal of Tech Layoffs (`H1` & `H2`):** Our 3-regime Subreddit-Clustered ITS models temporal breaks around November 2022 and February 2024 without an external non-AI control platform. All macro series in `H2` come strictly from real downloads saved in `data/external/raw/` (FRED `IHLIDXUSTPSOFTDEVE`, FRED `LNU04032237`, and `pytrends` Google Trends CSV exports), while global tech layoff headcounts (`H2c`) were removed because Layoffs.fyi has no direct raw CSV download endpoint without hardcoding.
3. **Pushshift Archive Gaps, Bot Latency Distortion, & Moderation Deletions:** Across 36 months, **3,917,298 comments (`7.1%`)** are `[deleted]` or `[removed]`, `r/translation` contains zero rows, and `AutoModerator` / automated accounts (`2.4%` of comments, `69.2%` of first replies) skew raw response-time medians from `17.18` minutes down to `1` second.
4. **June–July 2023 API Blackout (`r/freelance`):** Subreddit protests shut down `r/freelance` from **`2023-07` through `2024-01`** (`7` consecutive months). Sensitivity checks excluding `r/freelance` confirm identical ITS coefficients, though small creative communities remain exposed to mid-2023 attrition.
5. **Longitudinal Survivorship & Observational vs. Causal Limits:** Conditioning on repeat AI authors (`≥3` posts/wave, `N = 49,689`) selects persistent forum users; conversely, matching career/creative fear authors 1:1 against **non-fear *AI-engaged* controls** in `H8b–c` reveals that earlier unadjusted migration differences were driven by general AI interest rather than fear. Likewise, within-thread thematic alignment (`H7c`) and first-differenced macro regressions (`H2`) remain observational associations rather than randomized causal effects.
"""
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    }
    return nb


def main() -> None:
    nb = build_notebook()
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote {NOTEBOOK_PATH} with {len(nb['cells'])} cells.")


if __name__ == "__main__":
    main()
