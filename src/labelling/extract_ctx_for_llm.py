"""
Extract all 657,244 ctx (AI-related) submissions from output/*/RS_*.csv using
the exact compute_ai_disambiguation() logic from src/labelling/corpus_processor.py.

Outputs:
  data/llm/llm_full_input_ctx.parquet
Sorted by priority so the LLM run completes in clean milestones:
  priority=0: 84,272 non-AI-core ai_exp submissions
  priority=1: 305,857 AI-core ai_exp submissions  (0+1 = all 390,129 ai_exp)
  priority=2: 267,115 AI-core ctx-only submissions (0+1+2 = all 657,244 ctx)
"""

from __future__ import annotations

import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR / "src" / "labelling"))

from corpus_processor import (  # noqa: E402
    SUB_LOWER_TO_CANONICAL,
    SUB_TO_COMMUNITY,
    compute_ai_disambiguation,
)

USECOLS = ["id", "subreddit", "title", "selftext"]


def extract_one_rs(filepath: str) -> pd.DataFrame:
    fname = os.path.basename(filepath)
    month = fname.replace("RS_", "").replace(".csv", "")
    df = pd.read_csv(
        filepath,
        usecols=USECOLS,
        dtype={"id": str, "subreddit": str, "title": str, "selftext": str},
        low_memory=False,
    )
    sub_raw = df["subreddit"].fillna("").astype(str)
    sub_low = sub_raw.str.lower()
    texts = (df["title"].fillna("") + " " + df["selftext"].fillna("")).str.strip()

    disamb = compute_ai_disambiguation(texts, sub_low, month)
    mask = disamb["ctx"]
    if not mask.any():
        return pd.DataFrame(
            columns=["id", "month", "subreddit", "community", "is_ai_core", "ai_exp", "title", "selftext"]
        )

    out = pd.DataFrame({
        "id": df.loc[mask, "id"].astype(str).to_numpy(),
        "month": month,
        "subreddit": sub_low.loc[mask].map(SUB_LOWER_TO_CANONICAL).fillna(sub_raw.loc[mask]).to_numpy(),
        "community": sub_low.loc[mask].map(SUB_TO_COMMUNITY).fillna("Other").to_numpy(),
        "is_ai_core": disamb["is_ai_core"][mask],
        "ai_exp": disamb["ai_exp"][mask],
        "title": df.loc[mask, "title"].fillna("").astype(str).to_numpy(),
        "selftext": df.loc[mask, "selftext"].fillna("").astype(str).str.slice(0, 1500).to_numpy(),
    })
    return out


def main() -> None:
    t0 = time.time()
    rs_files = sorted(glob.glob(str(ROOT_DIR / "output" / "*" / "RS_*.csv")))
    print(f"Found {len(rs_files)} RS files.", flush=True)

    parts: list[pd.DataFrame] = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(extract_one_rs, fp): fp for fp in rs_files}
        for i, fut in enumerate(as_completed(futs), 1):
            parts.append(fut.result())
            if i % 6 == 0 or i == len(rs_files):
                print(f"  processed {i}/{len(rs_files)} files ({time.time() - t0:.1f}s)", flush=True)

    full = pd.concat(parts, ignore_index=True)

    # Priority ordering: 0 = non-AI-core ai_exp, 1 = AI-core ai_exp, 2 = AI-core ctx-only
    full["priority"] = 2
    full.loc[full["ai_exp"] & full["is_ai_core"], "priority"] = 1
    full.loc[full["ai_exp"] & (~full["is_ai_core"]), "priority"] = 0
    full["priority"] = full["priority"].astype("int8")

    full = full.sort_values(["priority", "month", "id"], kind="mergesort").reset_index(drop=True)

    out_path = ROOT_DIR / "data" / "llm" / "llm_full_input_ctx.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_parquet(out_path, index=False, compression="zstd")

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved {out_path} ({mb:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    print(f"Total ctx rows: {len(full):,} | unique IDs: {full['id'].nunique():,}")
    print("By priority:", full["priority"].value_counts().sort_index().to_dict())
    print("ai_exp True:", int(full["ai_exp"].sum()))
    print("By community:", full["community"].value_counts().to_dict())


if __name__ == "__main__":
    main()
