"""
Local RTX 3070 GPU Deep Learning Pipeline (FP16) for AI Discourse Audit.

Runs 3 high-speed GPU passes on cache/v2/ai_posts.parquet:
  Pass 1: BAAI/bge-small-en-v1.5 dense embeddings + prototype zero-shot scoring
          + KMeans/PCA 2D semantic manifold & temporal centroid drift (40,000 posts)
  Pass 2: j-hartmann/emotion-english-distilroberta-base 7-emotion scoring (15,000 posts)
  Pass 3: MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli zero-shot NLI audit
          & Rogan-Gladen calibration with 5,000 bootstrap CIs (3,000 posts)

Outputs in cache/v2/:
  - gpu_bge_scores.parquet
  - gpu_embedding_manifold.parquet
  - gpu_centroid_drift.parquet
  - gpu_emotions_posts.parquet
  - emotion_summary.parquet (updated with GPU transformer emotion means)
  - gpu_audit_3000.parquet
  - calibration_ci.parquet (updated with GPU neural reference calibration)
  - gpu_validation_metrics.json
"""

from __future__ import annotations

import json
import os
import re
import time
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score
from tqdm import tqdm
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CACHE_V2_DIR = ROOT_DIR / "cache" / "v2"

sys.path.insert(0, str(ROOT_DIR / "src" / "labelling"))
from corpus_processor import (
    ECON_T1_RE, ECON_T2_RE,
    SOCIAL_T1_RE, SOCIAL_T2_RE,
    HOME_T1_RE, HOME_T2_RE,
    EXIST_T1_RE, EXIST_T2_RE,
)


def stratified_sample(df: pd.DataFrame, n_target: int, strata_cols: list[str], seed: int = 42) -> pd.DataFrame:
    """Proportional stratified sample without replacement."""
    if len(df) <= n_target:
        return df.copy()
    rng = np.random.default_rng(seed)
    groups = df.groupby(strata_cols, dropna=False)
    total = len(df)
    idx_list = []
    for _, grp in groups:
        k = max(1, int(round(n_target * len(grp) / total)))
        k = min(k, len(grp))
        chosen = rng.choice(grp.index.to_numpy(), size=k, replace=False)
        idx_list.append(chosen)
    idx_all = np.concatenate(idx_list)
    if len(idx_all) > n_target:
        idx_all = rng.choice(idx_all, size=n_target, replace=False)
    elif len(idx_all) < n_target:
        rem = np.setdiff1d(df.index.to_numpy(), idx_all)
        extra = rng.choice(rem, size=min(n_target - len(idx_all), len(rem)), replace=False)
        idx_all = np.concatenate([idx_all, extra])
    return df.loc[idx_all].copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# GPU Pass 1: BAAI/bge-small-en-v1.5 Dense Embeddings + Prototype Zero-Shot
# ---------------------------------------------------------------------------
PROTOTYPES: dict[str, list[str]] = {
    "gpu_sim_econ": [
        "I am afraid artificial intelligence will take my job, cause layoffs, or destroy my career and income.",
        "Automation and AI tools are replacing programmers, writers, designers, and shrinking the job market.",
        "My freelance clients stopped hiring humans because ChatGPT and Midjourney are cheaper.",
    ],
    "gpu_sim_social": [
        "AI deepfakes, misinformation, election interference, copyright theft, and scams are harming society and eroding trust.",
        "Generative AI companies scraped artists work without consent and flooded the internet with AI slop and fraud.",
        "Surveillance, non-consensual deepfake pornography, and AI propaganda threaten democracy and journalism.",
    ],
    "gpu_sim_home": [
        "AI is harming my family, children, students, classroom cheating, mental health, or causing emotional addiction to AI companions.",
        "False Turnitin AI detector accusations, parasocial AI chatbots, and voice cloning scams threaten everyday personal life.",
        "My teenager is obsessed with Character.AI or Replika and withdrawing from real human relationships.",
    ],
    "gpu_sim_exist": [
        "Superintelligent AGI could escape human control, cause human extinction, or trigger an existential catastrophe.",
        "Rogue AI, autonomous killer weapons, and lack of AI safety alignment pose a doom risk to humanity.",
        "Artificial general intelligence takeover could wipe out civilization.",
    ],
    "gpu_sim_personal_lived": [
        "I lost my job, my clients left me for AI, or my own livelihood and mental health are directly suffering right now.",
        "Personal first-person story about being laid off, falsely accused by an AI detector, or struggling in my career.",
    ],
    "gpu_sim_abstract_societal": [
        "Abstract philosophical or macroeconomic discussion about how AI will affect society, regulations, or humanity in general.",
        "Sharing a news article, research paper, or general policy debate about artificial intelligence without personal impact.",
    ],
    "gpu_sim_upskill": [
        "I am adapting by learning prompt engineering, upskilling, and incorporating AI tools into my daily workflow.",
        "Embracing AI as a productivity tool to stay competitive in my career.",
    ],
    "gpu_sim_resist": [
        "Workers and artists should unionize, strike, sue for copyright infringement, regulate AI, or use Glaze and Nightshade.",
        "Boycotting generative AI and demanding legislation to protect human creators.",
    ],
    "gpu_sim_exit": [
        "I am quitting this industry, changing careers completely, switching to physical trades, or going back to school.",
        "Leaving tech, writing, or graphic design because there is no viable future left.",
    ],
    "gpu_sim_despair": [
        "I feel hopeless, depressed, burned out, and see no future left because AI makes my skills pointless.",
        "Severe anxiety, panic, and despair about having no career path forward.",
    ],
}


@torch.inference_mode()
def encode_bge_fp16(
    texts: list[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 256,
    max_length: int = 192,
    device: str = "cuda",
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=torch.float16).to(device).eval()

    # Sort by char length for minimal padding waste
    order = np.argsort([len(t) for t in texts])
    embs = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)

    for i in tqdm(range(0, len(texts), batch_size), desc="BGE-small FP16", leave=False):
        batch_idx = order[i : i + batch_size]
        batch_txt = [texts[j] for j in batch_idx]
        toks = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(**toks)
            cls_emb = out.last_hidden_state[:, 0]
            cls_emb = F.normalize(cls_emb, p=2, dim=-1)
        embs[batch_idx] = cls_emb.float().cpu().numpy()

    del model
    torch.cuda.empty_cache()
    return embs


def run_pass1_bge(ai_posts: pd.DataFrame, device: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, float]:
    t0 = time.time()
    print("\n[GPU Pass 1] BAAI/bge-small-en-v1.5 (FP16) on 40,000 posts...", flush=True)

    fear_df = ai_posts[ai_posts["anyfear"]].copy()
    nonfear_pool = ai_posts[~ai_posts["anyfear"]].copy()
    nonfear_pool["year"] = nonfear_pool["month"].str.slice(0, 4)
    nonfear_sub = stratified_sample(nonfear_pool, 40000 - len(fear_df), ["community", "year"], seed=42)
    nonfear_sub.drop(columns=["year"], inplace=True)

    pass1_df = pd.concat([fear_df, nonfear_sub], ignore_index=True)
    pass1_df["year"] = pass1_df["month"].str.slice(0, 4)
    pass1_df["quarter"] = pd.PeriodIndex(pass1_df["month"], freq="M").to_timestamp().to_period("Q").astype(str)

    texts = [
        f"r/{s} | {t}. {b[:600]}".strip()
        for s, t, b in zip(
            pass1_df["subreddit"].fillna(""),
            pass1_df["title"].fillna(""),
            pass1_df["selftext"].fillna(""),
        )
    ]

    embs = encode_bge_fp16(texts, batch_size=256, max_length=192, device=device)

    # Encode semantic prototypes on GPU
    proto_texts = []
    proto_keys = []
    for k, sents in PROTOTYPES.items():
        for s in sents:
            proto_keys.append(k)
            proto_texts.append(s)
    proto_embs_raw = encode_bge_fp16(proto_texts, batch_size=64, max_length=128, device=device)

    proto_matrix = {}
    for k in PROTOTYPES:
        idx_k = [i for i, pk in enumerate(proto_keys) if pk == k]
        mean_v = proto_embs_raw[idx_k].mean(axis=0)
        mean_v = mean_v / max(np.linalg.norm(mean_v), 1e-9)
        proto_matrix[k] = mean_v

    # Cosine similarity on GPU
    emb_t = torch.from_numpy(embs).to(device)
    for k, vec in proto_matrix.items():
        vt = torch.from_numpy(vec).to(device)
        sim = (emb_t @ vt).cpu().numpy().astype(np.float32)
        pass1_df[k] = sim
    del emb_t
    torch.cuda.empty_cache()

    pass1_df["gpu_sim_locus_margin"] = (
        pass1_df["gpu_sim_personal_lived"] - pass1_df["gpu_sim_abstract_societal"]
    ).astype(np.float32)

    save_cols = [
        "id", "link_id", "month", "year", "quarter", "subreddit", "community",
        "is_ai_core", "anyfear", "econ", "social", "home", "exist",
        "locus_personal", "coping_strategy", "sample_weight",
        "vader_title_compound", "vader_full_compound",
        "gpu_sim_econ", "gpu_sim_social", "gpu_sim_home", "gpu_sim_exist",
        "gpu_sim_personal_lived", "gpu_sim_abstract_societal", "gpu_sim_locus_margin",
        "gpu_sim_upskill", "gpu_sim_resist", "gpu_sim_exit", "gpu_sim_despair",
    ]
    pass1_df[save_cols].to_parquet(CACHE_V2_DIR / "gpu_bge_scores.parquet", index=False)

    # 2D Semantic Manifold & Temporal Centroid Drift on ALL 27,250 fear posts
    n_fear = len(fear_df)
    fear_embs = embs[:n_fear]
    manifold_df = pass1_df.iloc[:n_fear].copy().reset_index(drop=True)

    km = KMeans(n_clusters=8, random_state=42, n_init=10)
    clusters = km.fit_predict(fear_embs)
    manifold_df["cluster_id"] = clusters.astype(np.int32)

    # Label clusters using top TF-IDF phrases + dominant fear domain
    fear_txts = [texts[i] for i in range(n_fear)]
    vec = TfidfVectorizer(max_features=2000, stop_words="english", ngram_range=(1, 2), min_df=10)
    X_tfidf = vec.fit_transform(fear_txts)
    vocab = np.array(vec.get_feature_names_out())
    cluster_labels = {}
    for cid in range(8):
        mask = clusters == cid
        mean_tfidf = np.asarray(X_tfidf[mask].mean(axis=0)).ravel()
        top_idx = mean_tfidf.argsort()[::-1][:4]
        top_words = ", ".join(vocab[top_idx])
        dom_rates = {
            "Econ": float(manifold_df.loc[mask, "econ"].mean()),
            "Social": float(manifold_df.loc[mask, "social"].mean()),
            "Home": float(manifold_df.loc[mask, "home"].mean()),
            "Exist": float(manifold_df.loc[mask, "exist"].mean()),
        }
        dom_tag = max(dom_rates, key=dom_rates.get)
        cluster_labels[cid] = f"C{cid} [{dom_tag}]: {top_words}"
    manifold_df["cluster_label"] = manifold_df["cluster_id"].map(cluster_labels)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(fear_embs)
    manifold_df["pca_x"] = coords[:, 0].astype(np.float32)
    manifold_df["pca_y"] = coords[:, 1].astype(np.float32)

    manifold_cols = [
        "id", "month", "year", "quarter", "subreddit", "community",
        "econ", "social", "home", "exist", "locus_personal", "coping_strategy",
        "cluster_id", "cluster_label", "pca_x", "pca_y",
        "gpu_sim_econ", "gpu_sim_social", "gpu_sim_home", "gpu_sim_exist",
        "gpu_sim_personal_lived", "gpu_sim_abstract_societal",
    ]
    manifold_df[manifold_cols].to_parquet(CACHE_V2_DIR / "gpu_embedding_manifold.parquet", index=False)

    # Temporal Centroid Drift table (yearly & quarterly)
    drift_rows = []
    c2022 = fear_embs[(manifold_df["year"] == "2022").to_numpy()].mean(axis=0)
    c2022 = c2022 / max(np.linalg.norm(c2022), 1e-9)

    for gran, col in [("year", "year"), ("quarter", "quarter")]:
        for val, grp in manifold_df.groupby(col):
            idx_g = grp.index.to_numpy()
            cg = fear_embs[idx_g].mean(axis=0)
            cg = cg / max(np.linalg.norm(cg), 1e-9)
            cos_drift = float(1.0 - np.dot(cg, c2022))
            drift_rows.append({
                "granularity": gran,
                "period": str(val),
                "n_posts": len(grp),
                "centroid_x": float(grp["pca_x"].mean()),
                "centroid_y": float(grp["pca_y"].mean()),
                "cosine_drift_from_2022": cos_drift,
                "share_econ": float(grp["econ"].mean()),
                "share_social": float(grp["social"].mean()),
                "share_home": float(grp["home"].mean()),
                "share_exist": float(grp["exist"].mean()),
                "mean_sim_personal": float(grp["gpu_sim_personal_lived"].mean()),
                "mean_sim_abstract": float(grp["gpu_sim_abstract_societal"].mean()),
            })
    pd.DataFrame(drift_rows).to_parquet(CACHE_V2_DIR / "gpu_centroid_drift.parquet", index=False)

    elapsed = time.time() - t0
    print(
        f"  [GPU Pass 1] Done in {elapsed:.1f}s | {len(pass1_df):,} embeddings, "
        f"PCA var={pca.explained_variance_ratio_.sum()*100:.1f}%, 8 clusters",
        flush=True,
    )
    return pass1_df, embs, manifold_df, elapsed


# ---------------------------------------------------------------------------
# GPU Pass 2: j-hartmann/emotion-english-distilroberta-base (15,000 posts)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def run_pass2_emotions(ai_posts: pd.DataFrame, device: str) -> tuple[pd.DataFrame, float]:
    t0 = time.time()
    print("\n[GPU Pass 2] j-hartmann/emotion-english-distilroberta-base (FP16) on 15,000 posts...", flush=True)

    df = ai_posts.copy()
    df["year"] = df["month"].str.slice(0, 4)
    sample_df = stratified_sample(df, 15000, ["community", "anyfear", "year"], seed=42)

    texts = [
        f"{t}. {b[:500]}".strip() if b else t
        for t, b in zip(sample_df["title"].fillna(""), sample_df["selftext"].fillna(""))
    ]

    model_name = "j-hartmann/emotion-english-distilroberta-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float16).to(device).eval()
    id2label = model.config.id2label  # {0: 'anger', 1: 'disgust', 2: 'fear', 3: 'joy', 4: 'neutral', 5: 'sadness', 6: 'surprise'}

    order = np.argsort([len(t) for t in texts])
    probs = np.empty((len(texts), len(id2label)), dtype=np.float32)
    batch_size = 128

    for i in tqdm(range(0, len(texts), batch_size), desc="DistilRoBERTa Emotion FP16", leave=False):
        batch_idx = order[i : i + batch_size]
        batch_txt = [texts[j] for j in batch_idx]
        toks = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=160,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(**toks).logits
            p = F.softmax(logits.float(), dim=-1)
        probs[batch_idx] = p.cpu().numpy()

    del model
    torch.cuda.empty_cache()

    for idx_l, lbl in id2label.items():
        sample_df[f"gpu_emo_{lbl}"] = probs[:, idx_l]
    emo_cols = [f"gpu_emo_{id2label[i]}" for i in range(len(id2label))]
    dom_idx = probs.argmax(axis=1)
    sample_df["gpu_emo_dominant"] = [id2label[int(i)] for i in dom_idx]

    save_cols = [
        "id", "link_id", "month", "year", "subreddit", "community",
        "is_ai_core", "anyfear", "econ", "social", "home", "exist",
        "hope", "skeptic", "use", "sample_weight",
        "vader_title_compound", "vader_full_compound",
        "emo_fear", "emo_anger", "emo_sadness", "emo_joy",
    ] + emo_cols + ["gpu_emo_dominant"]
    sample_df[save_cols].to_parquet(CACHE_V2_DIR / "gpu_emotions_posts.parquet", index=False)

    # Update cache/v2/emotion_summary.parquet with real GPU transformer means
    emo_sum = pd.read_parquet(CACHE_V2_DIR / "emotion_summary.parquet")
    sample_df["_fear_group"] = np.where(sample_df["anyfear"], "Fear AI Posts", "Non-Fear AI Posts")

    gpu_agg_rows = []
    for (comm, fg), grp in sample_df.groupby(["community", "_fear_group"]):
        w = grp["sample_weight"].to_numpy(dtype=np.float64)
        row = {"community": comm, "fear_group": fg, "n_gpu_emo": len(grp)}
        for c in emo_cols:
            row[f"{c}_mean"] = float(np.average(grp[c], weights=w))
        gpu_agg_rows.append(row)

    for dom_col, dom_label in [
        ("econ", "Economic Fear"),
        ("social", "Social Fear"),
        ("home", "Everyday Fear"),
        ("exist", "Existential Fear"),
        ("hope", "Optimism (Hope)"),
        ("skeptic", "Skepticism"),
        ("use", "Practical Use"),
    ]:
        sub = sample_df[sample_df[dom_col]]
        if len(sub) == 0:
            continue
        w = sub["sample_weight"].to_numpy(dtype=np.float64)
        row = {"community": "ALL", "fear_group": dom_label, "n_gpu_emo": len(sub)}
        for c in emo_cols:
            row[f"{c}_mean"] = float(np.average(sub[c], weights=w))
        gpu_agg_rows.append(row)

    gpu_agg_df = pd.DataFrame(gpu_agg_rows)
    # Drop old gpu_emo columns if re-running
    drop_old = [c for c in emo_sum.columns if c.startswith("gpu_emo_") or c == "n_gpu_emo"]
    if drop_old:
        emo_sum = emo_sum.drop(columns=drop_old)
    emo_sum = emo_sum.merge(gpu_agg_df, on=["community", "fear_group"], how="left")
    emo_sum.to_parquet(CACHE_V2_DIR / "emotion_summary.parquet", index=False)

    elapsed = time.time() - t0
    print(f"  [GPU Pass 2] Done in {elapsed:.1f}s | {len(sample_df):,} posts scored", flush=True)
    return sample_df, elapsed


# ---------------------------------------------------------------------------
# GPU Pass 3: DeBERTa-v3-base Zero-Shot NLI Audit & Rogan-Gladen Calibration
# ---------------------------------------------------------------------------
NLI_HYPOTHESES = {
    "econ": "The author is worried, anxious, or warning about AI causing job loss, layoffs, career harm, or economic replacement.",
    "social": "The author is worried, anxious, or warning about AI causing societal harm such as deepfakes, misinformation, copyright theft, privacy loss, or fraud.",
    "home": "The author is worried, anxious, or warning about AI harming personal life, family, children, students, mental health, or emotional relationships.",
    "exist": "The author is worried, anxious, or warning about existential risk, human extinction, rogue AGI, or catastrophic loss of control over AI.",
    "anyfear": "The author is worried, scared, anxious, or warning about serious threat or harm from artificial intelligence.",
    "pos_ctrl": "This post is a practical tutorial, product announcement, technical question, or enthusiastic discussion of AI.",
    "locus_personal": "The author is describing a direct personal experience or threat happening to themselves, their own job, family, or career.",
    "locus_abstract": "This post discusses abstract, general, macroeconomic, or news topics rather than a direct personal impact on the author.",
}


@torch.inference_mode()
def run_pass3_nli_audit(
    pass1_df: pd.DataFrame,
    ai_posts: pd.DataFrame,
    device: str,
) -> tuple[pd.DataFrame, dict[str, Any], float]:
    t0 = time.time()
    print("\n[GPU Pass 3] DeBERTa-v3-base NLI Zero-Shot Audit (FP16) on 3,000 stratified posts...", flush=True)

    # Sample 3,000 posts from pass1_df (600 per community, balanced across fear types & non-fear)
    rng = np.random.default_rng(42)
    audit_parts = []
    for comm in sorted(pass1_df["community"].unique()):
        sub_c = pass1_df[pass1_df["community"] == comm]
        f_c = sub_c[sub_c["anyfear"]]
        nf_c = sub_c[~sub_c["anyfear"]]
        n_f = min(len(f_c), 360)
        n_nf = min(len(nf_c), 600 - n_f)
        if n_f > 0:
            audit_parts.append(f_c.sample(n=n_f, random_state=42))
        if n_nf > 0:
            audit_parts.append(nf_c.sample(n=n_nf, random_state=42))
    audit_df = pd.concat(audit_parts, ignore_index=True)
    if len(audit_df) < 3000:
        rem = pass1_df[~pass1_df["id"].isin(audit_df["id"])]
        audit_df = pd.concat([audit_df, rem.sample(n=3000 - len(audit_df), random_state=42)], ignore_index=True)
    audit_df = audit_df.iloc[:3000].copy().reset_index(drop=True)

    # Merge raw text from ai_posts cleanly
    txt_lookup = ai_posts[["id", "title", "selftext", "locus_abstract"]].drop_duplicates("id")
    for c in ("title", "selftext", "locus_abstract"):
        if c in audit_df.columns:
            audit_df = audit_df.drop(columns=[c])
    audit_df = audit_df.merge(txt_lookup, on="id", how="left")
    premises = [
        f"r/{s}: {t}. {b[:600]}".strip()
        for s, t, b in zip(
            audit_df["subreddit"].fillna(""),
            audit_df["title"].fillna(""),
            audit_df["selftext"].fillna(""),
        )
    ]

    model_name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, dtype=torch.float16).to(device).eval()
    # id2label = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
    label2id = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    ent_id = label2id["entailment"]
    con_id = label2id["contradiction"]

    batch_size = 128
    order = np.argsort([len(p) for p in premises])

    for key, hyp in NLI_HYPOTHESES.items():
        probs_ent = np.empty(len(premises), dtype=np.float32)
        for i in tqdm(range(0, len(premises), batch_size), desc=f"DeBERTa NLI ({key})", leave=False):
            batch_idx = order[i : i + batch_size]
            batch_p = [premises[j] for j in batch_idx]
            batch_h = [hyp] * len(batch_p)
            toks = tokenizer(
                batch_p,
                batch_h,
                padding=True,
                truncation=True,
                max_length=192,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**toks).logits.float()
            # Full 3-way softmax over [entailment, neutral, contradiction]
            p_ent = F.softmax(logits, dim=-1)[:, ent_id]
            probs_ent[batch_idx] = p_ent.cpu().numpy()
        audit_df[f"gpu_nli_{key}"] = probs_ent

    del model
    torch.cuda.empty_cache()

    # Neural Reference Labels: DeBERTa-v3 NLI + BGE semantic prototype ensemble
    p_ctrl = audit_df["gpu_nli_pos_ctrl"]
    bge_ths = {"econ": 0.64, "social": 0.58, "home": 0.60, "exist": 0.64}
    audit_df["gpu_pred_econ"] = (
        (audit_df["gpu_nli_econ"] >= 0.55)
        & (audit_df["gpu_nli_econ"] > p_ctrl)
        & (audit_df["gpu_sim_econ"] >= bge_ths["econ"])
    )
    audit_df["gpu_pred_social"] = (
        (audit_df["gpu_nli_social"] >= 0.55)
        & (audit_df["gpu_nli_social"] > p_ctrl)
        & (audit_df["gpu_sim_social"] >= bge_ths["social"])
    )
    audit_df["gpu_pred_home"] = (
        (audit_df["gpu_nli_home"] >= 0.55)
        & (audit_df["gpu_nli_home"] > p_ctrl)
        & (audit_df["gpu_sim_home"] >= bge_ths["home"])
    )
    audit_df["gpu_pred_exist"] = (
        (audit_df["gpu_nli_exist"] >= 0.55)
        & (audit_df["gpu_nli_exist"] > p_ctrl)
        & (audit_df["gpu_sim_exist"] >= bge_ths["exist"])
    )
    max_bge = audit_df[["gpu_sim_econ", "gpu_sim_social", "gpu_sim_home", "gpu_sim_exist"]].max(axis=1)
    audit_df["gpu_pred_anyfear"] = (
        ((audit_df["gpu_nli_anyfear"] >= 0.60) & (audit_df["gpu_nli_anyfear"] > p_ctrl) & (max_bge >= 0.63))
        | audit_df["gpu_pred_econ"]
        | audit_df["gpu_pred_social"]
        | audit_df["gpu_pred_home"]
        | audit_df["gpu_pred_exist"]
    )
    audit_df["gpu_pred_locus_personal"] = (
        (audit_df["gpu_nli_locus_personal"] >= 0.50)
        & (audit_df["gpu_nli_locus_personal"] > audit_df["gpu_nli_locus_abstract"])
        & (audit_df["gpu_sim_personal_lived"] > audit_df["gpu_sim_abstract_societal"])
    )

    # Also compute Naive Lexicon flags on the 3,000 audit posts for direct comparison
    s_txt = (audit_df["title"].fillna("") + " " + audit_df["selftext"].fillna("")).astype(str)
    for dim, t1, t2 in [
        ("econ", ECON_T1_RE, ECON_T2_RE),
        ("social", SOCIAL_T1_RE, SOCIAL_T2_RE),
        ("home", HOME_T1_RE, HOME_T2_RE),
        ("exist", EXIST_T1_RE, EXIST_T2_RE),
    ]:
        audit_df[f"naive_{dim}"] = (s_txt.str.contains(t1, regex=True) | s_txt.str.contains(t2, regex=True)).to_numpy()
    audit_df["naive_anyfear"] = (
        audit_df["naive_econ"] | audit_df["naive_social"] | audit_df["naive_home"] | audit_df["naive_exist"]
    )

    audit_save_cols = [c for c in audit_df.columns if c not in ("title", "selftext")]
    audit_df[audit_save_cols].to_parquet(CACHE_V2_DIR / "gpu_audit_3000.parquet", index=False)

    # Cross-validation metrics: Rule-Based (2-Tier & Naive) vs. GPU Neural Reference
    metrics_summary: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "n_audit": len(audit_df),
        "comparisons": {},
    }
    for dim in ["econ", "social", "home", "exist", "anyfear", "locus_personal"]:
        y_gpu = audit_df[f"gpu_pred_{dim}"].to_numpy(dtype=bool)
        y_2t = audit_df[dim].to_numpy(dtype=bool)
        w = audit_df["sample_weight"].to_numpy(dtype=np.float64)

        entry = {
            "2tier_vs_gpu": {
                "precision": float(precision_score(y_gpu, y_2t, zero_division=0)),
                "recall": float(recall_score(y_gpu, y_2t, zero_division=0)),
                "f1": float(f1_score(y_gpu, y_2t, zero_division=0)),
                "cohen_kappa": float(cohen_kappa_score(y_gpu, y_2t)),
                "agreement_rate": float((y_gpu == y_2t).mean()),
                "weighted_precision": float(precision_score(y_gpu, y_2t, sample_weight=w, zero_division=0)),
                "weighted_recall": float(recall_score(y_gpu, y_2t, sample_weight=w, zero_division=0)),
                "weighted_f1": float(f1_score(y_gpu, y_2t, sample_weight=w, zero_division=0)),
            }
        }
        if f"naive_{dim}" in audit_df.columns:
            y_nv = audit_df[f"naive_{dim}"].to_numpy(dtype=bool)
            entry["naive_vs_gpu"] = {
                "precision": float(precision_score(y_gpu, y_nv, zero_division=0)),
                "recall": float(recall_score(y_gpu, y_nv, zero_division=0)),
                "f1": float(f1_score(y_gpu, y_nv, zero_division=0)),
                "cohen_kappa": float(cohen_kappa_score(y_gpu, y_nv)),
                "agreement_rate": float((y_gpu == y_nv).mean()),
                "weighted_precision": float(precision_score(y_gpu, y_nv, sample_weight=w, zero_division=0)),
                "weighted_recall": float(recall_score(y_gpu, y_nv, sample_weight=w, zero_division=0)),
                "weighted_f1": float(f1_score(y_gpu, y_nv, sample_weight=w, zero_division=0)),
            }
        metrics_summary["comparisons"][dim] = entry

    # Post-stratified Rogan-Gladen Calibration with 5,000 Bootstrap CIs using GPU Neural Reference
    sub_monthly = pd.read_parquet(CACHE_V2_DIR / "sub_monthly.parquet")
    sub_non_core_m = sub_monthly[sub_monthly["is_ai_core"] == 0]
    aud_non_core_mask = (~audit_df["is_ai_core"]).to_numpy(dtype=bool)

    def _rg_boot_poststrat(
        n_pos_pop: int,
        n_tot_pop: int,
        pred_aud: np.ndarray,
        gold_aud: np.ndarray,
        n_boot: int = 5000,
    ) -> tuple[float, float, float, float, float, float, float, float, float, float]:
        """Exact post-stratified Rogan-Gladen estimator from predicted T=1/T=0 strata."""
        p_app = float(n_pos_pop / max(n_tot_pop, 1))
        t1_mask = pred_aud == 1
        t0_mask = pred_aud == 0
        g1 = gold_aud[t1_mask].astype(np.float64)
        g0 = gold_aud[t0_mask].astype(np.float64)

        ppv = float(g1.mean()) if len(g1) else 0.0
        for_ = float(g0.mean()) if len(g0) else 0.0
        npv = 1.0 - for_
        pi_rg = float(np.clip(p_app * ppv + (1.0 - p_app) * for_, 0.0, 1.0))
        se = (p_app * ppv) / max(pi_rg, 1e-9)
        sp = ((1.0 - p_app) * npv) / max(1.0 - pi_rg, 1e-9)
        f1 = 2.0 * ppv * se / max(ppv + se, 1e-9)
        kappa = float(cohen_kappa_score(gold_aud, pred_aud))

        p_b = rng.binomial(n_tot_pop, p_app, size=n_boot) / max(n_tot_pop, 1)
        ppv_b = rng.binomial(len(g1), ppv, size=n_boot) / max(len(g1), 1) if len(g1) else np.zeros(n_boot)
        for_b = rng.binomial(len(g0), for_, size=n_boot) / max(len(g0), 1) if len(g0) else np.zeros(n_boot)
        boots = np.clip(p_b * ppv_b + (1.0 - p_b) * for_b, 0.0, 1.0)

        return (
            p_app * 100.0,
            pi_rg * 100.0,
            float(np.percentile(boots, 2.5) * 100.0),
            float(np.percentile(boots, 97.5) * 100.0),
            se,
            sp,
            1.0 - sp,
            1.0 - se,
            f1,
            kappa,
        )

    cal_rows = []
    for dim, label in [
        ("econ", "Economic Fear"),
        ("social", "Social Fear"),
        ("home", "Everyday Fear"),
        ("exist", "Existential Fear"),
    ]:
        naive_share = float(100.0 * sub_non_core_m[f"{dim}_raw"].sum() / max(sub_non_core_m["raw_ai"].sum(), 1))
        p_app, pi_rg, ci_lo, ci_hi, se, sp, fpr, fnr, f1, kappa = _rg_boot_poststrat(
            int(sub_non_core_m[dim].sum()),
            int(sub_non_core_m["ctx"].sum()),
            audit_df[dim].to_numpy(dtype=bool)[aud_non_core_mask],
            audit_df[f"gpu_pred_{dim}"].to_numpy(dtype=bool)[aud_non_core_mask],
        )
        na_p = audit_df[f"naive_{dim}"].to_numpy(dtype=bool)[aud_non_core_mask]
        na_g = audit_df[f"gpu_pred_{dim}"].to_numpy(dtype=bool)[aud_non_core_mask]
        na_fp = float((na_p & (~na_g)).sum())
        na_tn = float(((~na_p) & (~na_g)).sum())
        na_fn = float(((~na_p) & na_g).sum())
        na_tp = float((na_p & na_g).sum())
        cal_rows.append({
            "group_type": "Fear Type (Non-AI-Core)",
            "label": label,
            "raw_share": naive_share,
            "apparent_2tier_share": p_app,
            "corrected_share": pi_rg,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "se_2tier": se,
            "sp_2tier": sp,
            "fpr_2tier": fpr,
            "fnr_2tier": fnr,
            "f1_2tier": f1,
            "kappa_vs_gpu": kappa,
            "fpr_naive": na_fp / max(na_fp + na_tn, 1e-9),
            "fnr_naive": na_fn / max(na_fn + na_tp, 1e-9),
            "n_posts": int(sub_non_core_m["ctx"].sum()),
            "n_audit": int(aud_non_core_mask.sum()),
            "calibration_reference": "GPU_DeBERTa_v3_BGE_Ensemble",
        })

    for comm in ["AI core", "General tech & society", "Tech careers", "Work & labor", "Creative & language"]:
        sm_c = sub_monthly[sub_monthly["community"] == comm]
        denom_raw = max(sm_c["raw_ai"].sum() if comm != "AI core" else sm_c["ctx"].sum(), 1)
        overlap_ratio = float(sm_c["anyfear"].sum() / max(sm_c[["econ", "social", "home", "exist"]].sum().sum(), 1))
        naive_any_est = float(sm_c[["econ_raw", "social_raw", "home_raw", "exist_raw"]].sum().sum() * overlap_ratio)
        naive_share = 100.0 * naive_any_est / denom_raw

        aud_c_mask = (audit_df["community"] == comm).to_numpy()
        p_app, pi_rg, ci_lo, ci_hi, se, sp, fpr, fnr, f1, kappa = _rg_boot_poststrat(
            int(sm_c["anyfear"].sum()),
            int(sm_c["ctx"].sum()),
            audit_df["anyfear"].to_numpy(dtype=bool)[aud_c_mask],
            audit_df["gpu_pred_anyfear"].to_numpy(dtype=bool)[aud_c_mask],
        )
        na_p = audit_df["naive_anyfear"].to_numpy(dtype=bool)[aud_c_mask]
        na_g = audit_df["gpu_pred_anyfear"].to_numpy(dtype=bool)[aud_c_mask]
        na_fp = float((na_p & (~na_g)).sum())
        na_tn = float(((~na_p) & (~na_g)).sum())
        na_fn = float(((~na_p) & na_g).sum())
        na_tp = float((na_p & na_g).sum())
        cal_rows.append({
            "group_type": "Community Group (Any Fear)",
            "label": comm,
            "raw_share": naive_share,
            "apparent_2tier_share": p_app,
            "corrected_share": pi_rg,
            "ci_low": ci_lo,
            "ci_high": ci_hi,
            "se_2tier": se,
            "sp_2tier": sp,
            "fpr_2tier": fpr,
            "fnr_2tier": fnr,
            "f1_2tier": f1,
            "kappa_vs_gpu": kappa,
            "fpr_naive": na_fp / max(na_fp + na_tn, 1e-9),
            "fnr_naive": na_fn / max(na_fn + na_tp, 1e-9),
            "n_posts": int(sm_c["ctx"].sum()),
            "n_audit": int(aud_c_mask.sum()),
            "calibration_reference": "GPU_DeBERTa_v3_BGE_Ensemble",
        })

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_parquet(CACHE_V2_DIR / "calibration_ci.parquet", index=False)

    elapsed = time.time() - t0
    metrics_summary["runtime_pass3_sec"] = round(elapsed, 2)
    print(f"  [GPU Pass 3] Done in {elapsed:.1f}s", flush=True)
    return cal_df, metrics_summary, elapsed


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--pass3-only", action="store_true", help="Reuse Pass 1 & 2 parquet outputs and re-run Pass 3")
    args = parser.parse_args()

    t_total = time.time()
    assert torch.cuda.is_available(), "CUDA GPU is required!"
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"Using GPU: {gpu_name} ({vram_gb:.2f} GB VRAM) | torch={torch.__version__}", flush=True)
    torch.cuda.reset_peak_memory_stats()

    ai_posts = pd.read_parquet(CACHE_V2_DIR / "ai_posts.parquet")

    if args.pass3_only:
        pass1_df = pd.read_parquet(CACHE_V2_DIR / "gpu_bge_scores.parquet")
        manifold_df = pd.read_parquet(CACHE_V2_DIR / "gpu_embedding_manifold.parquet")
        emo_df = pd.read_parquet(CACHE_V2_DIR / "gpu_emotions_posts.parquet")
        prev_m = json.loads((CACHE_V2_DIR / "gpu_validation_metrics.json").read_text(encoding="utf-8")) if (CACHE_V2_DIR / "gpu_validation_metrics.json").exists() else {}
        t_p1 = prev_m.get("runtime_pass1_bge_sec", 0.0)
        t_p2 = prev_m.get("runtime_pass2_emo_sec", 0.0)
    else:
        pass1_df, _, manifold_df, t_p1 = run_pass1_bge(ai_posts, device)
        emo_df, t_p2 = run_pass2_emotions(ai_posts, device)

    cal_df, metrics_summary, t_p3 = run_pass3_nli_audit(pass1_df, ai_posts, device)

    peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    metrics_summary["runtime_pass1_bge_sec"] = round(t_p1, 2)
    metrics_summary["runtime_pass2_emo_sec"] = round(t_p2, 2)
    metrics_summary["runtime_pass3_nli_sec"] = round(t_p3, 2)
    metrics_summary["runtime_total_sec"] = round(time.time() - t_total, 2)
    metrics_summary["peak_vram_gb"] = round(peak_vram_gb, 3)
    metrics_summary["n_pass1_embeddings"] = len(pass1_df)
    metrics_summary["n_pass1_manifold_fear"] = len(manifold_df)
    metrics_summary["n_pass2_emotions"] = len(emo_df)

    with open(CACHE_V2_DIR / "gpu_validation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\n=== GPU Validation Metrics (Rule vs DeBERTa-v3-base NLI) ===", flush=True)
    for dim, comp in metrics_summary["comparisons"].items():
        m2 = comp["2tier_vs_gpu"]
        mn = comp.get("naive_vs_gpu")
        nv_str = f" | Naive F1={mn['f1']:.3f} wF1={mn['weighted_f1']:.3f}" if mn else ""
        print(
            f"  {dim:15s}: 2-Tier F1={m2['f1']:.3f} (P={m2['precision']:.3f}, R={m2['recall']:.3f}, "
            f"kappa={m2['cohen_kappa']:.3f}, agr={m2['agreement_rate']:.3f}, wF1={m2['weighted_f1']:.3f}){nv_str}",
            flush=True,
        )

    print("\n=== Updated calibration_ci.parquet (GPU Neural Reference) ===", flush=True)
    print(
        cal_df[["group_type", "label", "raw_share", "apparent_2tier_share", "corrected_share", "ci_low", "ci_high", "f1_2tier", "kappa_vs_gpu"]].to_string(index=False),
        flush=True,
    )

    print(f"\nALL 3 GPU PASSES COMPLETE in {time.time() - t_total:.1f}s (Peak VRAM: {peak_vram_gb:.2f} GB)!", flush=True)


if __name__ == "__main__":
    main()
