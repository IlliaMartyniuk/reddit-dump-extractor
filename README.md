# On Reddit, AI Anxiety Increased in Communities Where People Talk About Work

Computational Social Science (CSS-2026) — **Homework #4** (**Team 14**: Kseniia Hunaza, Illia Martyniuk; National University of Kyiv-Mohyla Academy; Lecturer: Andrew Kurochkin).

Final report: [`4_14.pdf`](4_14.pdf) · Dataset archive (Google Drive): <https://drive.google.com/drive/folders/1mdcNlHASYMlzAEs4ntNBUuhqo7RVEgMy>

---

## Study Overview & Key Findings

We analyze **36 consecutive months of Pushshift Reddit submissions** (`2022-01` through `2024-12`, acquired via Academic Torrents) across **28 active subreddits** grouped into five functional communities (29 in the extraction list; `r/translation` had 0 archived rows). After stripping **8,230** homonym false positives (e.g., Adobe Illustrator `.ai` files, lowercase `"i"`, and `LL.M.` degrees), we classified all **657,216** AI-context submissions (**657,213** valid; 3 token-limit failures preserved as `NA`) with a locally hosted open language model (**Qwen3.5-9B**, `temperature = 0`, JSON-schema constrained).

| Metric | Value | Notes |
| :--- | ---: | :--- |
| **Submissions Scanned** | **2,979,318** | 36 monthly Pushshift `.zst` dumps (`RS_2022-01`–`RS_2024-12`) |
| **LLM-Labelled AI Posts** | **657,213** | 572,969 in 7 AI communities; 84,244 in 21 non-AI communities (`54,738` fearful) |
| **Manual Validation (`n = 99`)** | **F1 = 0.74** | 95% CI `[0.60, 0.85]` (`0.74` on 69 held-out posts); personal fear `0.76`; jobs/income `0.71`; keyword baseline `0.61` |
| **Fear in AI Communities (7 subs)** | **5.1% → 7.1%** | 2022 → 2024; within-subreddit trend not significant (`OR/yr = 0.96`, `p = 0.39`) |
| **Fear Outside AI Communities (21 subs)** | **10.4% → 18.0%** | +7.6 pp (+73%); within-subreddit `OR/yr = 1.16 [1.11, 1.22]`, `p < 0.001`; Work & labor `18.1% → 28.3%` |
| **Personal Locus (Outside AI)** | **42.5% → 55.8%** | Share of fearful posts about the author's own job/situation (`OR/yr = 1.16`, `p = 0.037`) |
| **Placebo Event Study (14 AI Events)** | **0 / 14 Holm** | ±14-day changes benchmarked against 1,000 random non-event dates |
| **Indeed Software Job Postings (FRED)** | **ρ = −0.78** | Strong inverse trend in levels (`p < 0.001`), unrelated in month-to-month changes (`ρ = −0.09`, `p = 0.60`) |
| **Comment Engagement (FE OLS)** | **+47% (+94% non-AI)** | `log(1 + comments)` with subreddit & month FE + log length; clustered by subreddit |
| **Author & Seasonality Robustness** | **Robust** | Pre-ChatGPT authors `9.2% → 21.6%`; author-weighted `10.8% → 18.0%`; excl. top-10 `9.9% → 16.5%`; `12/12` months higher vs. 2022 |

### Communities (28 Active Subreddits)

- **AI communities (7):** `r/ChatGPT`, `r/MachineLearning`, `r/singularity`, `r/OpenAI`, `r/artificial`, `r/ClaudeAI`, `r/Anthropic` (`572,969` posts)
- **Tech careers (8):** `r/cscareerquestions`, `r/learnprogramming`, `r/datascience`, `r/programming`, `r/webdev`, `r/ITCareerQuestions`, `r/SoftwareEngineering`, `r/ExperiencedDevs` (`35,905` posts)
- **General tech & society (3):** `r/technology`, `r/Futurology`, `r/Journalism` (`30,957` posts)
- **Work & labor (6):** `r/careerguidance`, `r/jobs`, `r/resumes`, `r/antiwork`, `r/recruitinghell`, `r/Layoffs` (`15,257` posts)
- **Creative & language (4 active):** `r/copywriting`, `r/graphic_design`, `r/ArtistLounge`, `r/freelance` *(API blackout `2023-07`–`2024-01`)* (`2,125` posts; `r/translation` had 0 archived rows)

---

## Reproducing the Report (Order of Steps)

### Fast Track: Reproduce All Numbers & Figures in `4_14.pdf`

All small validation and external datasets are committed directly in `data/validation/` and `data/external/`. Only the labelled 657,213-post table (`reddit_ai_fear_final_657213.parquet`, ~86 MB) is hosted externally on Google Drive.

1. **Install dependencies (Python 3.12 recommended):**

```bash
pip install -r requirements.txt
pip install pandas numpy scipy statsmodels scikit-learn matplotlib pyarrow
```

2. **Download the final labelled table** from the [Google Drive folder](https://drive.google.com/drive/folders/1mdcNlHASYMlzAEs4ntNBUuhqo7RVEgMy) and place it at:

```text
data/final/reddit_ai_fear_final_657213.parquet
```

3. **Run the report scripts from the repository root** (detailed notes in [`report/README_report.md`](report/README_report.md)):

```bash
python report/analysis.py   # computes all statistics -> stats.json + intermediate pickles
python report/words.py      # computes Monroe et al. (2008) weighted log-odds -> fightin_words.csv
python report/figs.py       # generates SVG figures f01–f11 (except f08)
python report/fig8.py       # generates SVG figure f08 (characteristic words)
```

### Full End-to-End Pipeline (From Raw Pushshift `.zst` Dumps)

1. **Stream & filter monthly Pushshift `.zst` archives** to the 29 target subreddits using `config.json`:
   - `pipeline.py` (orchestrator), `reddit_zst_filter_zstandard.py`, `reddit_zst_filter_zstd_jq.py`, `reddit_filter_utils.py`
2. **Extract AI-context submissions & strip homonym noise:**
   - `scripts/extract_ctx_for_llm.py`
3. **Run full-corpus LLM classification (`Qwen/Qwen3.5-9B`, `temperature = 0`, JSON schema):**
   - `scripts/llm_fear_vllm.py` (vLLM production pass) / `scripts/llm_fear_classify.py` (local validation pass)
4. **Download external labor-market & search benchmarks (already stored in `data/external/`):**
   - `scripts/fetch_external_datasets.py` — retrieves FRED Indeed Software Development Job Postings (`IHLIDXUSTPSOFTDEVE`), BLS Information-Sector Unemployment (`LNU04032237`), and Google Trends.
5. **Run report analytics & figure generation:**
   - `report/analysis.py`, `report/words.py`, `report/figs.py`, `report/fig8.py` (plus supplementary analytics in `scripts/hw4_llm_analytics.py`).

---

## Repository Structure

```text
.
├── 4_14.pdf                     # Final Homework #4 analytical report (Team 14)
├── report/                      # Reproducible HW4 report scripts & README
│   ├── README_report.md
│   ├── analysis.py              # All statistics, regressions, placebo & robustness checks
│   ├── words.py                 # Weighted log-odds (Fightin' Words)
│   ├── figs.py                  # Report figures f01–f11 (except f08)
│   └── fig8.py                  # Characteristic words figure (f08)
├── data/
│   ├── external/                # 14 AI events timeline & FRED/Google Trends CSVs
│   └── validation/              # Manual annotation sets (270 posts) & validation metrics
├── scripts/                     # Extraction, LLM classification, external fetch & HW3 helpers
├── pipeline.py                  # Pushshift archive extraction pipeline
├── reddit_zst_filter_*.py       # Streaming .zst filtering utilities
├── reddit_filter_utils.py
├── config.json
├── requirements.txt
├── eda.ipynb                    # Preserved Homework #3 exploratory notebook
├── figures/                     # Preserved Homework #3 exploratory figures (fig_01–fig_24)
└── media/
```
