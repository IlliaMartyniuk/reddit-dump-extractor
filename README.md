# On Reddit, AI Anxiety Increased in Communities Where People Talk About Work

Computational Social Science (CSS-2026) — **Final project** (**Team 14**: Kseniia Hunaza, Illia Martyniuk; National University of Kyiv-Mohyla Academy; Lecturer: Andrew Kurochkin).

Final report: [`4_14.pdf`](4_14.pdf) · Final analysis notebook: [`notebooks/final_analysis.ipynb`](notebooks/final_analysis.ipynb) · Dataset archive (Google Drive): <https://drive.google.com/drive/folders/1mdcNlHASYMlzAEs4ntNBUuhqo7RVEgMy>

---

## What we did

We asked whether people on Reddit became more afraid of AI between 2022 and 2024, where this fear grew, and whether it followed AI releases or the job market.

- **Data.** Reddit posts from 28 subreddits, January 2022 – December 2024 (Pushshift archives), in two groups:
  - ***AI communities*** — 7 subreddits about AI itself (*r/ChatGPT, r/singularity, r/OpenAI, ...*). We kept every post.
  - ***Other communities*** — 21 subreddits about work, careers, tech and creative jobs (*r/jobs, r/cscareerquestions, r/antiwork, ...*). We kept only posts that mention AI and removed 8,230 false matches (Adobe Illustrator `.ai` files, the law degree LL.M., ...).

  Result: **657,213 posts**.
- **Labelling.** Keywords cannot tell a worried post from a neutral one, so every post was labelled by an open language model, **Qwen3.5-9B** (temperature 0, fixed answer format): is there fear, what kind, is it about the author personally, is the post really about AI.
- **Check.** We labelled 99 posts by hand. The model agrees with us at **F1 = 0.74**; a keyword rule reaches only 0.61.
- **Analysis.**
  - year-by-year shares with 95% Wilson intervals, chi-square tests with Holm correction;
  - logistic regression with subreddit fixed effects and cluster-robust errors, so a change in the mix of subreddits cannot fake a trend;
  - a placebo event study: 14 AI releases vs 1,000 random dates (±14 days);
  - Spearman correlation with software job postings (Indeed, FRED), on levels and on monthly changes;
  - robustness checks on authors and seasonality.

## What we found

| Question | Result |
| :--- | :--- |
| Did fear grow? | **Yes, but only in *other communities*:** from **10.4% to 18.0%** of AI posts (2022 → 2024), and the rise holds within each subreddit (p < 0.001). **In *AI communities* it barely changed:** 5.1% → 7.1%, not significant. |
| Where most? | In ***Work & labor*** subreddits (*r/jobs, r/careerguidance, r/Layoffs, ...*): 18.1% → 28.3%. |
| Fear of what? | In *other communities*, almost only **jobs and income**. In *AI communities*, more about **humanity's future**. |
| Did it become personal? | **Yes**, in *other communities*: fear about the author's own job or situation went from **42.5% to 55.8%** of fearful posts. |
| Did AI releases cause jumps? | **No.** None of 14 releases (ChatGPT, GPT-4, Sora, ...) changed fear more than random days did. |
| Job market? | Software job postings fell by two thirds while fear doubled (**ρ = −0.78**). The month-to-month changes are not linked, so this is a shared trend, not proof of cause. |
| Do fearful posts get attention? | Yes, about **47% more comments**. |
| Is it robust? | The result holds for authors active before ChatGPT, without the 10 most active authors, and in every calendar month of 2024 vs 2022. |

### Two Key Figures

Share of AI posts that express fear, by month (shaded bands: 95% Wilson intervals). Fear rose far more outside AI communities:

![Share of fearful AI posts by month](figures/readme/fear_share_by_year.svg)

Software job postings on Indeed fell by two thirds while fear in work and career subreddits roughly doubled. The two trends move together in levels, but not month to month (correlation, not cause):

![Job postings vs fear](figures/readme/fear_vs_job_postings.svg)

### Communities (28 Active Subreddits)

- **AI communities (7):** `r/ChatGPT`, `r/MachineLearning`, `r/singularity`, `r/OpenAI`, `r/artificial`, `r/ClaudeAI`, `r/Anthropic` (`572,969` posts)
- **Tech careers (8):** `r/cscareerquestions`, `r/learnprogramming`, `r/datascience`, `r/programming`, `r/webdev`, `r/ITCareerQuestions`, `r/SoftwareEngineering`, `r/ExperiencedDevs` (`35,905` posts)
- **General tech & society (3):** `r/technology`, `r/Futurology`, `r/Journalism` (`30,957` posts)
- **Work & labor (6):** `r/careerguidance`, `r/jobs`, `r/resumes`, `r/antiwork`, `r/recruitinghell`, `r/Layoffs` (`15,257` posts)
- **Creative & language (4 active):** `r/copywriting`, `r/graphic_design`, `r/ArtistLounge`, `r/freelance` *(API blackout `2023-07`–`2024-01`)* (`2,125` posts; `r/translation` had 0 archived rows)

---

## How to run

### Reproduce the report (about a minute on a laptop)

Everything is in the repository except the labelled table (`reddit_ai_fear_final_657213.parquet`, ~86 MB), which is on Google Drive.

1. **Install the packages (Python 3.12 recommended):**

```bash
pip install -r requirements.txt
```

`requirements.txt` covers the whole project, including the GPU and HW3 tools (`torch`, `transformers`). To reproduce only the report, this smaller set is enough:

```bash
pip install pandas numpy scipy statsmodels scikit-learn matplotlib pyarrow jupyter
```

2. **Download the final labelled table** from the [Google Drive folder](https://drive.google.com/drive/folders/1mdcNlHASYMlzAEs4ntNBUuhqo7RVEgMy) and place it at:

```text
data/final/reddit_ai_fear_final_657213.parquet
```

3. **Run the four report scripts from the repository root** (details in [`src/report/README.md`](src/report/README.md)):

```bash
python src/report/analysis.py   # all statistics -> outputs/report/stats.json
python src/report/words.py      # Monroe et al. (2008) weighted log-odds -> outputs/report/fightin_words.csv
python src/report/figs.py       # figures -> figures/report/f01–f11.svg (except f08)
python src/report/fig8.py       # figure f08 (characteristic words)
```

   **Or simply open [`notebooks/final_analysis.ipynb`](notebooks/final_analysis.ipynb) and run all cells.** It runs the four scripts above and walks through the results for each research question (RQ1–RQ3), with the key tables and figures. The committed version already contains the outputs, so it can be read on GitHub without running anything.

### Full pipeline from the raw Reddit archives

Only needed to rebuild the dataset from scratch: the monthly archives take hundreds of GB, and labelling needs a GPU.

1. **Filter the monthly Pushshift `.zst` archives** to our subreddits (`config.json`):
   - `src/extraction/pipeline.py` (orchestrator), `reddit_zst_filter_zstandard.py`, `reddit_zst_filter_zstd_jq.py`, `reddit_filter_utils.py`
2. **Keep posts about AI and remove false matches** (`.ai` files, LL.M., ...):
   - `src/labelling/extract_ctx_for_llm.py`
3. **Label every post with Qwen3.5-9B:**
   - `src/labelling/llm_fear_vllm.py` (full corpus, vLLM on a rented RTX 5090) / `src/labelling/llm_fear_classify.py` (validation run, Ollama)
4. **Download external data** (already in `data/external/`):
   - `src/external/fetch_external_datasets.py` — retrieves FRED Indeed Software Development Job Postings (`IHLIDXUSTPSOFTDEVE`), BLS Information-Sector Unemployment (`LNU04032237`), and Google Trends.
5. **Run the analysis and figures** (see above):
   - `src/report/` (see above).

---

## Repository Structure

```text
.
├── 4_14.pdf                  # Final report
├── data/
│   ├── final/                # (not in git) labelled table from Google Drive goes here
│   ├── external/             # 14 AI events, FRED job postings, Google Trends
│   └── validation/           # Hand-labelled posts and model-vs-human metrics
├── src/
│   ├── extraction/           # Step 1: filter the raw Reddit archives
│   │   ├── pipeline.py       #   runs the filter over all 36 monthly archives (parallel, resumable)
│   │   ├── reddit_zst_filter_zstandard.py, reddit_zst_filter_zstd_jq.py, reddit_filter_utils.py
│   │   └── config.json       #   course template, see Credits
│   ├── labelling/            # Step 2: posts about AI -> labels from Qwen3.5-9B
│   │   ├── corpus_processor.py      # keyword rules and false-match cleaning
│   │   ├── extract_ctx_for_llm.py   # builds the model input
│   │   ├── llm_fear_vllm.py         # full run (vLLM)
│   │   └── llm_fear_classify.py     # validation run (Ollama)
│   ├── external/             # Step 3: fetch_external_datasets.py (FRED, Google Trends)
│   ├── report/               # Step 4: every number and figure in 4_14.pdf
│   │   ├── analysis.py, words.py, figs.py, fig8.py
│   │   └── README.md
│   └── legacy/               # HW3 and first HW4 draft, kept for reference
├── notebooks/
│   ├── final_analysis.ipynb  # Final analysis with outputs (RQ1–RQ3)
│   └── eda_hw3.ipynb         # Homework 3 exploratory analysis
├── figures/
│   ├── report/               # f01–f11, the figures of the report
│   ├── readme/               # figures shown in this README
│   ├── hw3/                  # Homework 3 figures (fig_01–fig_24)
│   └── template/             # images from the original extractor template
├── requirements.txt
└── LICENSE
```

Intermediate files (`stats.json`, `*.pkl`, ...) go to `outputs/`, which is ignored by git.


---

## Credits

- The streaming `.zst` filter scripts in `src/extraction/` (`reddit_zst_filter_zstandard.py`, `reddit_zst_filter_zstd_jq.py`, `reddit_filter_utils.py`) and the base `config.json` come from the course template [SanGreel/reddit-dump-extractor](https://github.com/SanGreel/reddit-dump-extractor) by Andrew Kurochkin and contributors. We adapted the configuration to our subreddits and years and added a fast byte-level pre-filter.
- Everything else was built by Team 14: the parallel, resumable extraction pipeline (`src/extraction/pipeline.py`), keyword filtering and false-match cleaning and LLM labelling (`src/labelling/`), the manual validation sets (`data/validation/`), the EDA (`notebooks/eda_hw3.ipynb`), and the analysis, figures and report (`src/report/`, `notebooks/final_analysis.ipynb`, `4_14.pdf`).
- Data: Reddit submissions from the Pushshift archives (via Academic Torrents); job postings from Indeed Hiring Lab via FRED; search interest from Google Trends.
- Use of AI tools: as stated in the report, we used ChatGPT (OpenAI) and Claude (Anthropic) to help write analysis code, design figures, search for literature and edit text. All numbers were produced by the scripts in this repository.
