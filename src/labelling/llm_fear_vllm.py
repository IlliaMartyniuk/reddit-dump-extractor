"""
High-throughput async vLLM client for Step 2 (full AI-related Reddit corpus)
and validation re-check on RTX 4090 / RTX 5090 (OpenAI-compatible vLLM server).

Strict rules:
- Exact verbatim System & User codebook prompt from Step 1.
- temperature = 0, seed = 42, enable_thinking = False (for Qwen3.5).
- JSON-schema-constrained output (vLLM guided decoding via response_format).
- Never invent, hardcode, or default to 0 / "none" on error: failed or invalid
  rows record null/NA in all label fields and the exact error string in `error`.
- Crash-safe append-only JSONL checkpointing with full --resume support.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

# Exact verbatim prompts from LLM_fear_classification_task_for_Illia.md
SYSTEM_PROMPT = (
    "You are annotating Reddit posts for a social-science study about fear "
    "related to artificial intelligence (AI). Follow the codebook exactly. "
    "Answer only with JSON."
)

USER_PROMPT_TEMPLATE = """CODEBOOK
ai_related: 1 if the post is really about artificial intelligence (AI, ChatGPT, LLMs, machine learning, AI art, automation by AI). 0 if "AI"/"ai" means something else (Adobe Illustrator file, a typo for "I", LL.M. law degree, Claude Monet), or AI is only a degree/job title or a passing mention.
fear: 1 only if the AUTHOR expresses worry, fear, anxiety or a sense of threat caused by AI. A neutral news headline, a calm prediction, a joke, or a technical question without emotion = 0. If ai_related = 0 then fear = 0.
If fear = 1, mark every type that applies (0/1 each):
  economic: jobs, careers, income, being replaced, hiring, layoffs
  social: deepfakes, misinformation, art theft/copyright, privacy, elections, trust online
  everyday: school/cheating, AI companions or relationships, kids/family, scams, health advice
  existential: extinction, loss of control, AGI/superintelligence
  If fear = 0, all four are 0.
locus: "personal" if the author fears for their own life/job ("my job", "I'm scared"); "abstract" if for society/people in general; "none" if fear = 0.
frame: one of "fear", "optimism", "skepticism", "practical", "neutral".

POST
Subreddit: r/{subreddit}
Title: {title}
Text: {selftext_first_1500_chars}

Return JSON: {{"ai_related":0|1,"fear":0|1,"economic":0|1,"social":0|1,"everyday":0|1,"existential":0|1,"locus":"personal|abstract|none","frame":"fear|optimism|skepticism|practical|neutral"}}"""

LABEL_FIELDS = [
    "ai_related",
    "fear",
    "economic",
    "social",
    "everyday",
    "existential",
    "locus",
    "frame",
]
BINARY_FIELDS = ["ai_related", "fear", "economic", "social", "everyday", "existential"]
VALID_LOCUS = {"personal", "abstract", "none"}
VALID_FRAME = {"fear", "optimism", "skepticism", "practical", "neutral"}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "ai_related": {"type": "integer", "enum": [0, 1]},
        "fear": {"type": "integer", "enum": [0, 1]},
        "economic": {"type": "integer", "enum": [0, 1]},
        "social": {"type": "integer", "enum": [0, 1]},
        "everyday": {"type": "integer", "enum": [0, 1]},
        "existential": {"type": "integer", "enum": [0, 1]},
        "locus": {"type": "string", "enum": ["personal", "abstract", "none"]},
        "frame": {
            "type": "string",
            "enum": ["fear", "optimism", "skepticism", "practical", "neutral"],
        },
    },
    "required": LABEL_FIELDS,
    "additionalProperties": False,
}


def build_user_prompt(subreddit: Any, title: Any, selftext: Any) -> str:
    sub_str = "" if pd.isna(subreddit) else str(subreddit).strip()
    if sub_str.startswith("r/"):
        sub_str = sub_str[2:]
    title_str = "" if pd.isna(title) else str(title)
    body_str = "" if pd.isna(selftext) else str(selftext)
    return USER_PROMPT_TEMPLATE.format(
        subreddit=sub_str,
        title=title_str,
        selftext_first_1500_chars=body_str[:1500],
    )


def validate_payload(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root not object: {type(obj).__name__}")
    missing = [k for k in LABEL_FIELDS if k not in obj]
    if missing:
        raise ValueError(f"Missing keys: {missing}")
    cleaned: dict[str, Any] = {}
    for k in BINARY_FIELDS:
        v = obj[k]
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError(f"Invalid binary {k}={v!r}")
        cleaned[k] = v
    locus = obj["locus"]
    if not isinstance(locus, str) or locus not in VALID_LOCUS:
        raise ValueError(f"Invalid locus={locus!r}")
    cleaned["locus"] = locus
    frame = obj["frame"]
    if not isinstance(frame, str) or frame not in VALID_FRAME:
        raise ValueError(f"Invalid frame={frame!r}")
    cleaned["frame"] = frame
    return cleaned


async def classify_one(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    row_id: str,
    sample_id: str | None,
    subreddit: Any,
    title: Any,
    selftext: Any,
    max_retries: int,
) -> dict[str, Any]:
    user_prompt = build_user_prompt(subreddit, title, selftext)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 128,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "ai_fear_classification",
                "strict": True,
                "schema": RESPONSE_SCHEMA,
            },
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }

    last_err = ""
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(url, json=payload)
            if resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if attempt < max_retries:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                break
            if resp.status_code != 200:
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                break
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            if not content:
                last_err = f"Empty content (finish_reason={data['choices'][0].get('finish_reason')})"
                if attempt < max_retries:
                    await asyncio.sleep(0.3)
                    continue
                break
            parsed = validate_payload(json.loads(content))
            rec: dict[str, Any] = {"id": row_id, **parsed, "error": ""}
            if sample_id is not None:
                rec = {"sample_id": sample_id, **rec}
            return rec
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:220]}"
            if attempt < max_retries:
                await asyncio.sleep(0.5 * (attempt + 1))
                continue
            break

    rec_err: dict[str, Any] = {"id": row_id, **{k: None for k in LABEL_FIELDS}, "error": last_err}
    if sample_id is not None:
        rec_err = {"sample_id": sample_id, **rec_err}
    return rec_err


def export_final(jsonl_path: Path, output_path: Path, input_ids: list[str], has_sample_id: bool) -> tuple[int, int]:
    rows_by_id: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rid = str(rec["id"])
            # Prefer non-error record if retried
            if rid not in rows_by_id or (rows_by_id[rid].get("error", "") != "" and rec.get("error", "") == ""):
                rows_by_id[rid] = rec

    ordered = [rows_by_id[rid] for rid in input_ids if rid in rows_by_id]
    out_df = pd.DataFrame(ordered)
    cols = (["sample_id"] if has_sample_id else []) + ["id"] + LABEL_FIELDS + ["error"]
    out_df = out_df[cols]

    for b in BINARY_FIELDS:
        out_df[b] = pd.array(out_df[b], dtype="Int8")

    n_err = int((out_df["error"].fillna("") != "").sum())
    n_ok = len(out_df) - n_err

    if output_path.suffix.lower() == ".csv":
        out_csv = out_df.copy()
        for c in LABEL_FIELDS:
            out_csv[c] = out_csv[c].astype(object).where(out_csv[c].notna(), "NA")
        out_csv.to_csv(output_path, index=False, encoding="utf-8")
    else:
        out_df.to_parquet(output_path, index=False, compression="zstd")
    return n_ok, n_err


async def run_async(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_path = Path(args.output)
    jsonl_path = Path(args.checkpoint) if args.checkpoint else output_path.with_suffix(".jsonl")
    meta_path = Path(args.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path)

    if args.max_priority is not None and "priority" in df.columns:
        df = df[df["priority"] <= args.max_priority].copy()
    if args.limit > 0:
        df = df.head(args.limit).copy()

    has_sample_id = "sample_id" in df.columns
    input_ids = df["id"].astype(str).tolist()

    done_ids: set[str] = set()
    if args.resume and jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("error", "") == "":
                    done_ids.add(str(rec["id"]))
        print(f"Resuming: {len(done_ids):,} already-completed rows in {jsonl_path}", flush=True)

    todo_df = df[~df["id"].astype(str).isin(done_ids)].reset_index(drop=True)
    n_total = len(df)
    n_todo = len(todo_df)
    print(
        f"Model={args.model} | Total={n_total:,} | Todo={n_todo:,} | Concurrency={args.concurrency}",
        flush=True,
    )

    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"
    t_start = time.time()
    completed = 0
    errors = 0
    buffer: list[str] = []

    if n_todo > 0:
        sem = asyncio.Semaphore(args.concurrency)
        limits = httpx.Limits(
            max_connections=args.concurrency + 32,
            max_keepalive_connections=args.concurrency + 32,
        )
        timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=120.0)

        async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
            # Verify server model is up
            m_resp = await client.get(f"{args.base_url.rstrip('/')}/v1/models")
            m_resp.raise_for_status()
            print("vLLM /v1/models:", [m["id"] for m in m_resp.json().get("data", [])], flush=True)

            async def worker(row_tuple: tuple[Any, ...]) -> dict[str, Any]:
                async with sem:
                    rid, sid, sub, title, body = row_tuple
                    return await classify_one(
                        client=client,
                        url=url,
                        model=args.model,
                        row_id=rid,
                        sample_id=sid,
                        subreddit=sub,
                        title=title,
                        selftext=body,
                        max_retries=args.retries,
                    )

            chunk_size = max(args.concurrency * 16, 2000)
            with jsonl_path.open("a", encoding="utf-8") as fout:
                for start in range(0, n_todo, chunk_size):
                    sub_df = todo_df.iloc[start : start + chunk_size]
                    sids = sub_df["sample_id"].astype(str).tolist() if has_sample_id else [None] * len(sub_df)
                    tuples = list(
                        zip(
                            sub_df["id"].astype(str).tolist(),
                            sids,
                            sub_df["subreddit"].tolist(),
                            sub_df["title"].tolist(),
                            sub_df["selftext"].tolist(),
                        )
                    )
                    tasks = [asyncio.create_task(worker(t)) for t in tuples]
                    for coro in asyncio.as_completed(tasks):
                        res = await coro
                        completed += 1
                        if res.get("error", "") != "":
                            errors += 1
                        buffer.append(json.dumps(res, ensure_ascii=False))
                        if len(buffer) >= 500:
                            fout.write("\n".join(buffer) + "\n")
                            fout.flush()
                            buffer.clear()

                    if buffer:
                        fout.write("\n".join(buffer) + "\n")
                        fout.flush()
                        buffer.clear()

                    elapsed = time.time() - t_start
                    rate = completed / elapsed if elapsed > 0 else 0.0
                    eta_m = ((n_todo - completed) / rate / 60.0) if rate > 0 else 0.0
                    print(
                        f"[{len(done_ids) + completed:7,d}/{n_total:,d}] "
                        f"rate={rate:6.1f} posts/s | err={errors} | ETA={eta_m:5.1f} min",
                        flush=True,
                    )

    total_elapsed = time.time() - t_start
    n_ok, n_err = export_final(jsonl_path, output_path, input_ids, has_sample_id)

    meta = {
        "step": args.step_name,
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "runtime": "vllm",
        "base_url": args.base_url,
        "temperature": 0,
        "seed": 42,
        "enable_thinking": False,
        "json_schema_constrained": True,
        "response_schema": RESPONSE_SCHEMA,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt_template": USER_PROMPT_TEMPLATE.replace("{{", "{").replace("}}", "}"),
        "input_file": str(input_path),
        "output_file": str(output_path),
        "n_rows": n_total,
        "n_ok": n_ok,
        "n_error": n_err,
        "elapsed_seconds": round(total_elapsed, 2),
        "posts_per_second": round(n_todo / max(total_elapsed, 1e-6), 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nDONE: {n_ok:,}/{n_total:,} OK, {n_err:,} errors in {total_elapsed/60:.2f} min. "
        f"Saved {output_path} and {meta_path}.",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="High-throughput async vLLM classifier for Reddit AI fear.")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--checkpoint", default="")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--concurrency", type=int, default=128)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--max-priority", type=int, default=None, help="Optional priority filter (1 = ai_exp only, 2 = all ctx).")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--step-name", default="step_2_full_ctx")
    args = p.parse_args()
    asyncio.run(run_async(args))


if __name__ == "__main__":
    main()
