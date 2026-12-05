"""Fetch real external datasets for CSS-2026 Homework #3 (Team 14).

Strict rules:
- ZERO hardcoded arrays, ZERO synthetic/simulated values, ZERO np.random calls.
- Every number comes from a real download saved in data/external/raw/:
  1. FRED IHLIDXUSTPSOFTDEVE (Indeed Software Development Job Postings Index):
     https://fred.stlouisfed.org/graph/fredgraph.csv?id=IHLIDXUSTPSOFTDEVE
  2. FRED LNU04032237 (US Information Industry Unemployment Rate):
     https://fred.stlouisfed.org/graph/fredgraph.csv?id=LNU04032237
  3. Google Trends ('AI replace jobs', 'AI deepfake', 'ChatGPT cheating', 'AI extinction'):
     Downloaded via pytrends for 2022-01-01 to 2024-12-31 and saved as raw CSVs in data/external/raw/.
  4. Tech layoffs: Removed because Layoffs.fyi does not provide a direct public raw CSV download endpoint without hardcoding.
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
EXT_DIR = ROOT_DIR / "data" / "external"
RAW_DIR = EXT_DIR / "raw"

FRED_URLS = {
    "IHLIDXUSTPSOFTDEVE": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=IHLIDXUSTPSOFTDEVE",
    "LNU04032237": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=LNU04032237",
}

GTRENDS_QUERIES = {
    "gtrends_ai_jobs": "AI replace jobs",
    "gtrends_ai_deepfake": "AI deepfake",
    "gtrends_ai_cheating": "ChatGPT cheating",
    "gtrends_ai_extinction": "AI extinction",
}


def fetch_fred_monthly(series_id: str, months: list[str]) -> pd.Series:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"{series_id}.csv"
    url = FRED_URLS[series_id]
    try:
        urllib.request.urlretrieve(url, raw_path)
        print(f"Downloaded real FRED CSV: {url} -> {raw_path}")
    except Exception as exc:
        if not raw_path.exists():
            raise RuntimeError(f"Failed to download {series_id} from FRED and no raw CSV exists: {exc}") from exc
        print(f"Using cached real FRED CSV at {raw_path} ({exc})")

    df = pd.read_csv(raw_path)
    date_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
    val_col = series_id if series_id in df.columns else df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[date_col, val_col])
    df["month"] = df[date_col].dt.strftime("%Y-%m")
    monthly = df.groupby("month")[val_col].mean().reindex(months)
    if monthly.isna().any():
        missing = monthly[monthly.isna()].index.tolist()
        raise ValueError(f"FRED series {series_id} is missing months in 2022-2024: {missing}")
    return monthly.round(2)


def fetch_gtrends_monthly(col_name: str, query: str, months: list[str]) -> pd.Series:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"{col_name}.csv"
    if not raw_path.exists():
        from pytrends.request import TrendReq

        time.sleep(1.5)
        pytrends = TrendReq(hl="en-US", tz=360)
        pytrends.build_payload([query], cat=0, timeframe="2022-01-01 2024-12-31", geo="", gprop="")
        gt_df = pytrends.interest_over_time()
        if gt_df.empty or query not in gt_df.columns:
            raise RuntimeError(f"pytrends returned empty data for query '{query}'")
        gt_df.to_csv(raw_path)
        print(f"Downloaded real Google Trends CSV via pytrends: '{query}' -> {raw_path}")
    else:
        print(f"Loaded real Google Trends raw CSV: {raw_path}")

    df = pd.read_csv(raw_path)
    date_col = "date" if "date" in df.columns else df.columns[0]
    val_col = query if query in df.columns else df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=[date_col, val_col])
    df["month"] = df[date_col].dt.strftime("%Y-%m")
    monthly = df.groupby("month")[val_col].mean().reindex(months)
    if monthly.isna().any():
        missing = monthly[monthly.isna()].index.tolist()
        raise ValueError(f"Google Trends series {col_name} is missing months in 2022-2024: {missing}")
    return monthly.round(2)


def generate_external_datasets() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    months = pd.period_range(start="2022-01", end="2024-12", freq="M").strftime("%Y-%m").tolist()

    fred_soft = fetch_fred_monthly("IHLIDXUSTPSOFTDEVE", months)
    fred_unemp = fetch_fred_monthly("LNU04032237", months)

    df_macro = pd.DataFrame({
        "month": months,
        "fred_software_job_index": fred_soft.to_numpy(),
        "us_info_unemployment_rate": fred_unemp.to_numpy(),
    })

    for col_name, query in GTRENDS_QUERIES.items():
        s_gt = fetch_gtrends_monthly(col_name, query, months)
        df_macro[col_name] = s_gt.to_numpy()

    out_csv = EXT_DIR / "macro_labor_tech_2022_2024.csv"
    df_macro.to_csv(out_csv, index=False)
    print(f"Saved real downloaded macro dataset to {out_csv} ({len(df_macro)} months, columns={list(df_macro.columns)})")


if __name__ == "__main__":
    generate_external_datasets()
