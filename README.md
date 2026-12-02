# AI Anxiety on Reddit (2022–2024): Macro Trends, Econometric Drivers, & User Trajectories

Computational Social Science (CSS-2026) — Homework #3 (**Team 14**, National University of Kyiv-Mohyla Academy).

This repository extracts, cleans, calibrates, and models **36 monthly Pushshift Reddit dumps** (`2022-01` through `2024-12`) to study how AI-induced anxiety evolved across **29 pipeline subreddits** (`28` active communities plus `r/translation` with `0` rows).

---

## Corpus & Scope at a Glance

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Submissions Scanned** | **2,979,318** | 36 monthly `.zst` submission files (`RS_2022-01`..`RS_2024-12`) |
| **Clean AI-Context Submissions** | **657,244** | After stripping **8,230** homonym false positives (e.g., *Adobe Illustrator*, *LL.M.*) |
| **Stage-1 Fear Candidates** | **27,250** | Two-tier regex (`4.15%` of context; `8,958` in 21 non-AI-core communities) |
| **Supervised Calibrated Fear** | **18,196** | Out-of-fold Platt-calibrated `TF-IDF + Community + Year` LR (`2.77% [0.82%, 6.95%]`) |
| **Stage-2 Strict Core / `3_14.csv`** | **7,312 / 7,038** | High-precision clause + BGE core (`1.11%` of context; `7,038` explicit-AI export) |
| **Comments Scanned** | **55,206,576** | `49,963,035` clean human comments (`1,326,255` bot & `3,917,298` deleted removed) |
| **Dual-Protocol Audit Benchmark** | **1,500** | `900` submissions + `300` comments (`15 year × group` strata) + `300` emotion posts |
| **Longitudinal & At-Risk Cohorts** | **49,689 / 5,532** | Strict `>=3` AI-post/wave authors; `2,771` fear vs. `2,761` at-risk AI controls (`AI-Tool`) |

### Target Subreddits (29 Pipeline Communities across 5 Clusters)

- **AI Core (7):** `r/Anthropic`, `r/ChatGPT`, `r/ClaudeAI`, `r/MachineLearning`, `r/OpenAI`, `r/artificial`, `r/singularity`
- **Tech Careers (8):** `r/ExperiencedDevs`, `r/ITCareerQuestions`, `r/SoftwareEngineering`, `r/cscareerquestions`, `r/datascience`, `r/learnprogramming`, `r/programming`, `r/webdev`
- **Work & Labor (6):** `r/Layoffs`, `r/antiwork`, `r/careerguidance`, `r/jobs`, `r/recruitinghell`, `r/resumes`
- **Creative & Language (5):** `r/ArtistLounge`, `r/copywriting`, `r/freelance` *(7-month API blackout `2023-07..2024-01`)*, `r/graphic_design`, `r/translation` *(0 rows in archive)*
- **General Tech & Society (3):** `r/Futurology`, `r/Journalism`, `r/technology`

---

## Classification, Validation & Econometric Pipeline

> Hypotheses were refined after an initial exploratory first pass; all tests are diagnostic and observational rather than pre-registered confirmatory claims, with Holm–Bonferroni and Benjamini–Hochberg adjustments applied across all 19 sub-claims.

1. **Three-Instrument Reconciliation & Supervised Calibration (`SEED = 42`):**
   - **Stage 1 (`27,250`, `4.15%`):** High-recall streaming two-tier regex across `657,244` AI-context posts, stripping `8,230` homonyms and `36,365` `"help me"` optimism hits.
   - **Supervised Platt-Calibrated Estimator (`18,196`, `2.77%`):** Out-of-fold `TF-IDF + Community + Year` Logistic Regression (`OOF unweighted AUROC = 0.824`) trained on `900` stratified submissions evaluated under **two deterministic programmatic coding rubrics** (`Syntactic-Clause Rule Protocol` and `Contextual Pragmatic Discourse Protocol`, validated via 200-post manual spot-audits), avoiding small-stratum `FOR` amplification and propagating `B = 1,000` bootstrap refits into downstream standard errors. `Everyday (home)` (`IAA κ = 0.105`) is flagged low-reliability exploratory; consolidating `Social & Everyday Combined` restores `IAA κ = 0.473`.
   - **Stage 2 (`7,312` / `7,038` explicit-AI in `3_14.csv`, `1.11%`):** High-precision clause + BGE core.
2. **GPU Deep Learning Passes (FP16):**
   - `BAAI/bge-small-en-v1.5` embeddings on `40,000` posts (`27,250` Stage-1 fear + `12,750` non-fear controls).
   - `j-hartmann/emotion-english-distilroberta-base` 7-emotion scoring on `15,000` stratified posts, validated via paired Sun–Xu DeLong tests against `300` gold-labeled emotion posts (`data/validation/annotated_emotions_300.csv`).
3. **Econometric & Formal Hypothesis Suite (`19` Sub-Claims with Holm & BH Correction):**
   - **H1 (`H1a Not Supported`, `H1b Partially Supported`):** Kitagawa shift-share & 3-regime Subreddit-Clustered Binomial ITS (`t(G-1)` + `B = 1,000` calibration & cluster bootstrap).
   - **H2 (`H2a, H2d Partially Supported`; `H2b, H2c Not Supported`):** Standardized (1-SD) first-differenced OLS + drift control (Newey–West HAC + Rubin `B = 1,000` SE), Granger causality, & 1,000-placebo-date event study (`2/8` events pass Holm).
   - **H3 (`H3a Supported`, `H3b Not Supported`):** 3-domain subreddit-clustered Cramér's `V` (`V_Sup = 0.191`) & Moving-Block Bootstrap (`L=4`) / Hamed–Rao Mann–Kendall entropy tests.
   - **H4 (`H4a, H4b Not Supported`):** Unified-denominator independent syntactic personal-locus Binomial GLM (`t(27)`), full-vocab Monroe Fightin' Words (`18,605` n-grams + emerging 2024 coinages), & BGE cosine shift (`d = 0.203`, negligible threshold).
   - **H6 (`H6a Supported`, `H6b Partially Supported`):** 11 lexicon-disjoint pre-publication style features (`270` fear words stripped from VADER) + paired Sun–Xu DeLong test on `300` gold emotion posts.
   - **H7 (`H7a, H7b, H7c Supported`):** Pre-pub Negative Binomial FE (`score` dropped; `offset = log(n_com_clean)` included) & lexical-overlap-stripped cross-instrument 3-domain alignment (`1,000` within-sub permutations).
   - **H8 (`H8a, H8b, H8c Not Supported`):** Strict `>=3` cohort + two-way Author+Sub FE (`-1.10 pp`) and 1:1 matched **non-fear AI-engaged** at-risk survival (`AI-Tool HR = 0.84 [0.71, 1.00], p = 0.052`, showing general AI interest rather than fear drives tool adoption).
   - **Master Scorecard (`cache/v2/master_hypothesis_tests.parquet`):** **6 Supported, 4 Partially Supported, 9 Not Supported**.

---

## Reproducing the Full Pipeline

1. **Install dependencies (Python 3.12 recommended):**

```bash
pip install -r requirements.txt
```

2. **Run visualization self-tests (15 constructors at 300 DPI):**

```bash
python scripts/viz_pipeline.py --self-test
```

3. **Run the final v3 econometric & calibration overhaul:**

```bash
python scripts/econometric_v3_final.py
```

4. **Rebuild and execute `eda.ipynb` (regenerates all 24 figures in `figures/`):**

```bash
python scripts/build_eda_notebook.py
jupyter nbconvert --to notebook --execute eda.ipynb --inplace --ExecutePreprocessor.timeout=600
```

5. **Export clean analytical PDF (`3_14.pdf`) without raw code blocks:**

```bash
jupyter nbconvert --to html --no-input eda.ipynb --output eda_export.html
# Inject responsive A4 portrait print CSS and print eda_export.html to 3_14.pdf via Edge --print-to-pdf
```
