"""
Step 1: Local LLM classification of AI fear on Reddit posts using Ollama
with JSON-schema-constrained output, temperature=0, and strict error handling.

Strict rules:
- Never invent, hardcode, simulate, or randomly generate any data or labels.
- Never feed human labels into the prompt.
- If the model call fails or returns invalid JSON, store "NA" in all label
  fields and record the error message in the `error` column (never default
  to 0 / "none" / "no fear").
- Save exact model name, verbatim prompts, date, and run statistics to
  data/llm/run_metadata.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# Verbatim prompts from LLM_fear_classification_task_for_Illia.md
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


def build_user_prompt(subreddit: str, title: str, selftext: str) -> str:
    sub_str = "" if pd.isna(subreddit) else str(subreddit).strip()
    if sub_str.startswith("r/"):
        sub_str = sub_str[2:]
    title_str = "" if pd.isna(title) else str(title)
    body_str = "" if pd.isna(selftext) else str(selftext)
    body_1500 = body_str[:1500]
    return USER_PROMPT_TEMPLATE.format(
        subreddit=sub_str,
        title=title_str,
        selftext_first_1500_chars=body_1500,
    )


def validate_payload(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"JSON root is not an object: {type(obj).__name__}")
    missing = [k for k in LABEL_FIELDS if k not in obj]
    if missing:
        raise ValueError(f"Missing keys: {missing}")

    cleaned: dict[str, Any] = {}
    for k in BINARY_FIELDS:
        v = obj[k]
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise ValueError(f"Invalid binary field {k}={v!r}")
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


def call_ollama_chat(
    base_url: str,
    model: str,
    user_prompt: str,
    think: bool,
    num_ctx: int,
    timeout_s: int,
) -> tuple[dict[str, Any] | None, str]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": RESPONSE_SCHEMA,
        "think": think,
        "options": {
            "temperature": 0,
            "seed": 42,
            "num_ctx": num_ctx,
            "num_predict": 2048 if think else 256,
        },
        "keep_alive": "30m",
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        err_detail = exc.read().decode("utf-8", errors="replace")[:300]
        return None, f"HTTPError {exc.code}: {err_detail}"
    except Exception as exc:
        return None, f"RequestError: {type(exc).__name__}: {exc}"

    try:
        outer = json.loads(raw_body)
        content = outer.get("message", {}).get("content", "")
        if not content or not isinstance(content, str):
            return None, f"Empty model content (done_reason={outer.get('done_reason')})"
        parsed = json.loads(content)
        validated = validate_payload(parsed)
        return validated, ""
    except Exception as exc:
        snippet = raw_body[:250].replace("\n", " ")
        return None, f"ParseOrValidationError: {exc} | raw={snippet}"


def fetch_model_info(base_url: str, model: str) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/show",
        data=json.dumps({"name": model}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        return {
            "details": info.get("details", {}),
            "model_info_keys": {
                k: v
                for k, v in info.get("model_info", {}).items()
                if k in ("general.architecture", "general.parameter_count", "general.quantization_version")
            },
        }
    except Exception as exc:
        return {"error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify Reddit posts for AI fear via local Ollama LLM.")
    parser.add_argument("--input", default="data/llm/llm_validation_input_270.csv")
    parser.add_argument("--output", default="data/llm/llm_labels_validation_270.csv")
    parser.add_argument("--metadata", default="data/llm/run_metadata.json")
    parser.add_argument("--model", default="qwen3.5:9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--think", action="store_true", help="Enable model reasoning/thinking tokens before JSON.")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for benchmarking (0 = all rows).")
    parser.add_argument("--resume", action="store_true", help="Resume from existing output CSV (skipping completed rows).")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    metadata_path = Path(args.metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    required_cols = {"sample_id", "id", "subreddit", "title", "selftext"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise SystemExit(f"Input CSV missing required columns: {missing_cols}")

    if args.limit > 0:
        df = df.head(args.limit).copy()

    # Load existing completed rows if --resume
    existing_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and output_path.exists():
        prev = pd.read_csv(output_path, dtype=str, keep_default_na=False)
        for _, r in prev.iterrows():
            if r.get("error", "") == "" and r.get("ai_related", "NA") != "NA":
                existing_by_id[str(r["id"])] = r.to_dict()
        print(f"Resuming: found {len(existing_by_id)} already-completed rows.", flush=True)

    out_cols = ["sample_id", "id"] + LABEL_FIELDS + ["error"]
    results: list[dict[str, Any]] = []
    t_start = time.time()
    n_total = len(df)
    n_ok = 0
    n_err = 0

    for idx, row in df.iterrows():
        post_id = str(row["id"])
        sample_id = str(row["sample_id"])

        if post_id in existing_by_id:
            rec = {c: existing_by_id[post_id][c] for c in out_cols}
            results.append(rec)
            n_ok += 1
            continue

        user_prompt = build_user_prompt(row["subreddit"], row["title"], row["selftext"])
        t0 = time.time()
        parsed, err = call_ollama_chat(
            base_url=args.base_url,
            model=args.model,
            user_prompt=user_prompt,
            think=args.think,
            num_ctx=args.num_ctx,
            timeout_s=args.timeout,
        )
        # Single retry on transient error only; still store NA if retry fails
        if parsed is None:
            time.sleep(1.0)
            parsed, err = call_ollama_chat(
                base_url=args.base_url,
                model=args.model,
                user_prompt=user_prompt,
                think=args.think,
                num_ctx=args.num_ctx,
                timeout_s=args.timeout,
            )

        dt = time.time() - t0
        if parsed is not None:
            rec = {"sample_id": sample_id, "id": post_id, **parsed, "error": ""}
            n_ok += 1
        else:
            rec = {
                "sample_id": sample_id,
                "id": post_id,
                **{k: "NA" for k in LABEL_FIELDS},
                "error": err,
            }
            n_err += 1

        results.append(rec)

        # Atomic checkpoint every 10 rows (and on the last row)
        if len(results) % 10 == 0 or len(results) == n_total:
            tmp_path = output_path.with_suffix(".csv.tmp")
            with tmp_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=out_cols)
                writer.writeheader()
                writer.writerows(results)
            os.replace(tmp_path, output_path)

        elapsed = time.time() - t_start
        rate = len(results) / elapsed if elapsed > 0 else 0.0
        eta = (n_total - len(results)) / rate if rate > 0 else 0.0
        if len(results) <= 5 or len(results) % 15 == 0 or len(results) == n_total or err:
            print(
                f"[{len(results):3d}/{n_total}] {sample_id} ({post_id}) "
                f"{dt:.2f}s | ai={rec['ai_related']} fear={rec['fear']} "
                f"locus={rec['locus']} frame={rec['frame']} "
                f"err={bool(err)} | ETA {eta:.0f}s",
                flush=True,
            )

    total_elapsed = time.time() - t_start
    meta = {
        "step": "step_1_validation_270",
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "ollama_model_info": fetch_model_info(args.base_url, args.model),
        "runtime": "ollama",
        "base_url": args.base_url,
        "temperature": 0,
        "seed": 42,
        "think": args.think,
        "num_ctx": args.num_ctx,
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
        "seconds_per_post": round(total_elapsed / max(n_total, 1), 3),
    }
    metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nDONE: {n_ok}/{n_total} OK, {n_err} errors in {total_elapsed:.1f}s "
        f"({total_elapsed/max(n_total,1):.2f}s/post). Saved {output_path} and {metadata_path}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
