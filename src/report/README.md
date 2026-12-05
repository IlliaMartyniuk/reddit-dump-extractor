# Scripts behind the report (4_14.pdf)

These scripts reproduce every number and figure in the final report.

## Files they need (paths relative to the repository root)

| File | What it is |
|---|---|
| `data/final/reddit_ai_fear_final_657213.parquet` | final labelled table, 657,213 posts (from the main pipeline) |
| `data/external/ai_events_timeline.csv` | list of 14 AI events |
| `data/external/raw/IHLIDXUSTPSOFTDEVE.csv` | Indeed software job postings index from FRED |
| `data/validation/production_llm_vs_human_independent100.csv` | model vs manual metrics on 99 independent posts |
| `data/validation/human_labels_270.csv` | manual labels (100 independent + 170 reviewed drafts) |
| `data/validation/keyword_labels_validation.csv` | keyword-rule labels for the validation posts |

All files except the final table are included in this repository. Download the final table from the dataset folder on Google Drive (https://drive.google.com/drive/folders/1mdcNlHASYMlzAEs4ntNBUuhqo7RVEgMy) and put it into `data/final/`.

## Run (from the repository root)

```
pip install pandas numpy scipy statsmodels scikit-learn matplotlib pyarrow
python src/report/analysis.py   # all statistics -> outputs/report/stats.json + intermediate tables
python src/report/words.py      # typical words -> outputs/report/fightin_words.csv
python src/report/figs.py       # figures -> figures/report/f01-f11.svg, except f08
python src/report/fig8.py       # figure -> figures/report/f08.svg
```

Or run everything at once with `notebooks/final_analysis.ipynb`.

Figures use the Inter font if it is installed; otherwise matplotlib uses its default font.
