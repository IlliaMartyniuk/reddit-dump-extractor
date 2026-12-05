"""
Multi-core Reddit AI Fear & Discourse Corpus Processor (2022-01 to 2024-12).

Processes all 36 RS_*.csv (submissions) and 36 RC_*.csv (comments) in output/
and writes aggregated analytics tables to cache/v2/, plus:
  - 3_14.csv
  - data/enriched/candidates_for_gpu.parquet
"""

from __future__ import annotations

import glob
import json
import os
import pickle
import re
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = ROOT_DIR / "output"
CACHE_V2_DIR = ROOT_DIR / "cache" / "v2"
ENRICHED_DIR = ROOT_DIR / "data" / "enriched"
EXPORT_314_CSV = ROOT_DIR / "3_14.csv"
EXPORT_GPU_PARQUET = ENRICHED_DIR / "candidates_for_gpu.parquet"

MAX_WORKERS = 8
RC_CHUNK_SIZE = 250_000

# ---------------------------------------------------------------------------
# 1. Community Grouping
# ---------------------------------------------------------------------------
COMMUNITY_GROUPS: dict[str, list[str]] = {
    "AI core": [
        "chatgpt",
        "openai",
        "claudeai",
        "anthropic",
        "artificial",
        "singularity",
        "machinelearning",
    ],
    "General tech & society": [
        "technology",
        "futurology",
        "journalism",
    ],
    "Tech careers": [
        "programming",
        "cscareerquestions",
        "experienceddevs",
        "softwareengineering",
        "datascience",
        "learnprogramming",
        "webdev",
        "itcareerquestions",
    ],
    "Work & labor": [
        "jobs",
        "careerguidance",
        "antiwork",
        "recruitinghell",
        "layoffs",
        "resumes",
    ],
    "Creative & language": [
        "copywriting",
        "graphic_design",
        "artistlounge",
        "freelance",
        "translation",
    ],
}

SUB_TO_COMMUNITY: dict[str, str] = {
    sub.lower(): group for group, subs in COMMUNITY_GROUPS.items() for sub in subs
}
AI_CORE_SET = {s.lower() for s in COMMUNITY_GROUPS["AI core"]}

CAREER_CREATIVE_ORIGIN_SUBS = (
    {s.lower() for s in COMMUNITY_GROUPS["Tech careers"]}
    | {s.lower() for s in COMMUNITY_GROUPS["Creative & language"]}
    | {"jobs", "resumes"}
)
MIGRATION_DEST_MAP: dict[str, str] = {
    "chatgpt": "AI-Tool",
    "claudeai": "AI-Tool",
    "openai": "AI-Tool",
    "anthropic": "AI-Tool",
    "machinelearning": "AI-Tool",
    "artificial": "AI-Tool",
    "singularity": "AI-Tool",
    "layoffs": "Crisis",
    "antiwork": "Crisis",
    "recruitinghell": "Crisis",
    "careerguidance": "Career-Switch",
}

CANONICAL_SUB_ORDER = [
    "ChatGPT", "OpenAI", "ClaudeAI", "Anthropic", "artificial", "singularity", "MachineLearning",
    "technology", "Futurology", "Journalism",
    "programming", "cscareerquestions", "ExperiencedDevs", "SoftwareEngineering",
    "datascience", "learnprogramming", "webdev", "ITCareerQuestions",
    "jobs", "careerguidance", "antiwork", "recruitinghell", "Layoffs", "resumes",
    "copywriting", "graphic_design", "ArtistLounge", "freelance",
]
SUB_LOWER_TO_CANONICAL = {s.lower(): s for s in CANONICAL_SUB_ORDER}

# ---------------------------------------------------------------------------
# 2. Context-Aware AI Disambiguation Regexes
# ---------------------------------------------------------------------------
AI_RAW_RE = re.compile(
    r"\b(?:ai|artificial intelligence|chatgpt|gpt-?[345]\w*|openai|llms?|"
    r"large language model\w*|claude|anthropic|midjourney|stable diffusion|"
    r"dall-?e|copilot|deepfake\w*|generative ai|neural network\w*|"
    r"machine learning|deep learning|agi|superintelligence|sora|devin|"
    r"character\.?ai|replika|voice clon\w+|gemini|bard|ai slop|dead internet)\b",
    re.IGNORECASE,
)

# Terms in AI_RAW_RE that are unambiguous without homonym risk
UNAMBIG_NON_HOMONYM_RE = re.compile(
    r"\b(?:artificial intelligence|chatgpt|gpt-?[345]\w*|openai|"
    r"large language model\w*|anthropic|midjourney|stable diffusion|"
    r"dall-?e|copilot|deepfake\w*|generative ai|neural network\w*|"
    r"machine learning|deep learning|agi|superintelligence|sora|devin|"
    r"character\.?ai|replika|voice clon\w+|ai slop|dead internet)\b",
    re.IGNORECASE,
)

# Individual potentially-homonymous terms
WORD_AI_RE = re.compile(r"\bai\b", re.IGNORECASE)
WORD_LLM_RE = re.compile(r"\bllms?\b", re.IGNORECASE)
WORD_CLAUDE_RE = re.compile(r"\bclaude\b", re.IGNORECASE)
WORD_GEMINI_RE = re.compile(r"\bgemini\b", re.IGNORECASE)
WORD_BARD_RE = re.compile(r"\bbard\b", re.IGNORECASE)

# Homonym context patterns
ADOBE_SUBS = {"graphic_design", "artistlounge"}
ADOBE_CTX_RE = re.compile(
    r"(?:illustrator|indesign|photoshop|vector|\beps\b|\bsvg\b|adobe|\.ai\b)",
    re.IGNORECASE,
)
ADOBE_UNAMBIG_RE = re.compile(
    r"(?:chatgpt|openai|midjourney|stable diffusion|dall-?e|generative|prompt|"
    r"\bllms?\b|neural|machine learning|deepfake|artificial intelligence|"
    r"anthropic|gpt-?[345]|copilot|\bagi\b|superintelligence|\bsora\b|\bdevin\b|"
    r"character\.?ai|replika|voice clon|ai slop|dead internet)",
    re.IGNORECASE,
)

# Case-sensitive on ai/Ai to avoid filtering "AI will replace..."
PRONOUN_TYPO_RE = re.compile(
    r"\b(?:ai|Ai)\s+(?:am|was|were|have|had|will|would|could|should|"
    r"can'?t|don'?t|didn'?t|just|felt|think|thought|know|want|need|got|went)\b"
)

LAW_CTX_RE = re.compile(
    r"(?:law school|lawyer|legal|attorney|bar exam|\bjd\b|juris|cum laude|tax law)",
    re.IGNORECASE,
)

CLAUDE_HOMONYM_RE = re.compile(r"\bclaude\s+(?:monet|of)\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# 3. Two-Tier Fear Classification Regexes
# ---------------------------------------------------------------------------
FEAR_NEG_RE = re.compile(
    r"\b(?:fear\w*|afraid|scared|terrif\w+|anxi(?:ous|ety)|worr(?:y|ied|ies)|"
    r"panic\w*|dread\w*|doom\w*|threat\w*|danger\w*|risk\w*|harm\w*|destroy\w*|"
    r"ruin\w*|kill\w*|repla(?:ce|ced|cing)|lose|losing|lost|obsolete|useless|"
    r"worthless|unemploy\w+|fired|laid off|layoff\w*|steal\w*|stolen|theft|"
    r"scam\w*|fraud\w*|fake|abuse\w*|exploit\w*|toxic|addict\w+|lonely|isolat\w+|"
    r"depress\w*|crisis|collapse|extinction|apocalyp\w*|bleak|hopeless|struggl\w+|"
    r"suffer\w*|bad|worse|worst|hate|problem\w*|issue\w*|concern\w*)\b",
    re.IGNORECASE,
)

FEARWORD_RE = re.compile(
    r"\b(?:fear\w*|afraid|scared|terrif\w+|anxi(?:ous|ety)|worr(?:y|ied|ies)|"
    r"panic\w*|dread\w*|doom\w*|horrif\w+|petrif\w+|nightmare\w*)\b",
    re.IGNORECASE,
)

ECON_T1_RE = re.compile(
    r"(?:take(?:s|n|ing)?\s+(?:my|our|their|human)\s+jobs?|"
    r"replace(?:d|s|ing)?\s+(?:by ai|workers|humans|programmers|developers|writers|artists|designers|translators|me|us)|"
    r"job(?:s)?\s+(?:loss|displacement|obsolescence|eliminat\w+)|"
    r"automate(?:d)?\s+(?:away|out of)|"
    r"career is\s+(?:dead|over|doomed)|"
    r"\bunemployable\b|"
    r"(?:laid off|fired)\s+(?:because of|due to|by)\s+ai|"
    r"ai\s+(?:took|stealing|taking)\s+(?:my|our)\s+(?:job|work|clients))",
    re.IGNORECASE,
)
ECON_T2_RE = re.compile(
    r"\b(?:job market|automation|entry[- ]level|junior dev\w*|layoff\w*|laid off|"
    r"unemployment|downsiz\w+|outsourc\w+|hiring freeze|wages?|pay cut|"
    r"freelanc\w* rates?|client(?:s)? switched|career change|universal basic income|ubi)\b",
    re.IGNORECASE,
)

SOCIAL_T1_RE = re.compile(
    r"\b(?:deepfake\w*|disinformation|misinformation|fake news|art theft|"
    r"stolen art|scraped without consent|non-consensual|voice clon\w+ scam|"
    r"ai scam\w*|ai fraud|dead internet|ai slop|surveillance state|"
    r"election interference|propaganda machine|erosion of trust|plagiarism)\b",
    re.IGNORECASE,
)
SOCIAL_T2_RE = re.compile(
    r"\b(?:copyright|intellectual property|fair use|training data|privacy|"
    r"surveillance|facial recognition|biometric\w*|ethics|ethical|bias\w*|"
    r"discriminat\w+|regulation|democra\w+|elections?|journalism|media trust|censorship)\b",
    re.IGNORECASE,
)

HOME_T1_RE = re.compile(
    r"\b(?:cheating (?:with|using) (?:chatgpt|ai)|false positive\w* (?:on )?turnitin|"
    r"ai detector accused|(?:addict\w+|obsess\w+) (?:to|with) "
    r"(?:character\.?ai|replika|ai companion|ai girlfriend|ai boyfriend)|"
    r"ai (?:psychosis|stalker|harassment)|voice clon\w+ (?:call|parent|kid|family)|"
    r"fake medical advice)\b",
    re.IGNORECASE,
)
HOME_T2_RE = re.compile(
    r"\b(?:my (?:kids?|children|son|daughter|wife|husband|partner|boyfriend|girlfriend|"
    r"family|parents?|mother|father|students?|teacher)|classroom|homework|"
    r"school essay\w*|parenting|replika|character\.?ai|"
    r"ai (?:companion\w*|girlfriend\w*|boyfriend\w*|therapist\w*|friend\w*)|"
    r"parasocial|loneliness|lonely|mental health|therapy|therapist|"
    r"medical diagnosis|smart home|alexa|siri|self[- ]driving|"
    r"autonomous (?:car|vehicle)\w*|dating app\w*)\b",
    re.IGNORECASE,
)
HOME_EXCLUDE_RE = re.compile(
    r"\b(?:parent\s*(?:or|/)\s*child|parent\s+(?:comment|post|thread)|"
    r"child\s+(?:comment|post|thread)|"
    r"relationship\s+between\s+(?:variables|features|inputs|outputs))\b",
    re.IGNORECASE,
)

EXIST_T1_RE = re.compile(
    r"\b(?:human extinction|existential (?:risk|threat|doom|catastrophe)|x-risk|"
    r"p\s*\(\s*doom\s*\)|wipe(?:d)? out humanity|end of (?:humanity|the human race|civilization)|"
    r"destroy(?:ing)? humanity|rogue ai|uncontrollable (?:ai|agi|superintelligence)|"
    r"loss of human control|skynet|paperclip maximizer|kill(?:ing)? all humans|"
    r"autonomous weapons|slaughterbots|singularity doom)\b",
    re.IGNORECASE,
)
EXIST_T2_RE = re.compile(
    r"\b(?:artificial general intelligence|agi|superintelligence|asi|"
    r"the singularity|ai alignment|ai safety|sentient ai|ai consciousness|"
    r"machine takeover|nuclear war)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 4. Perception Frames, Locus & Coping Strategy
# ---------------------------------------------------------------------------
HOPE_RE = re.compile(
    r"\b(?:breakthrough\w*|revolution(?:ary|ize\w*)|empower\w*|excit(?:ed|ing) about ai|"
    r"amazing tool|game[- ]?changer|incredible potential|optimis\w+|bright future|"
    r"boost(?:ed|s|ing)? productivity|saves? (?:me |us )?hours|democratiz\w+|cure diseases?)\b",
    re.IGNORECASE,
)
HOPE_RAW_EXTRA_RE = re.compile(
    r"\b(?:help(?:s|ed|ing)?\s+me|benefits?|improv(?:e|ed|es|ing)|useful|helpful)\b",
    re.IGNORECASE,
)

SKEPTIC_RE = re.compile(
    r"\b(?:overhyped|hype bubble|ai bubble|snake oil|grift\w*|stochastic parrot\w*|"
    r"glorified autocomplete|hallucinat\w+|bullshit generator|vaporware|gimmick\w*|"
    r"useless slop|marketing buzzword)\b",
    re.IGNORECASE,
)

USE_RE = re.compile(
    r"\b(?:my prompt\w*|system prompt|prompt engineering|fine[- ]?tun\w+|rag|"
    r"langchain|llamaindex|local llm|ollama|vllm|cursor ide|github copilot|"
    r"using (?:chatgpt|claude|llm) (?:to|for)|ai workflow)\b",
    re.IGNORECASE,
)

FIRST_PERSON_RE = re.compile(r"\b(?:i|me|my|mine|we|our)\b", re.IGNORECASE)
PERSONAL_EVENT_RE = re.compile(
    r"(?:laid off|fired|lost my|my job|my clients?|my career|my kids?|my students?|"
    r"my art|accused me|replaced me|i'?m worried about my|i am terrified)",
    re.IGNORECASE,
)

COPE_UPSKILL_RE = re.compile(
    r"\b(?:upskill\w*|learn(?:ing)? (?:to use )?ai|adapt\w*|incorporat\w+ ai|"
    r"pivot\w+ to ai|using it as a tool|embrace)\b",
    re.IGNORECASE,
)
COPE_RESIST_RE = re.compile(
    r"\b(?:ban\w*|boycott\w*|strike|union\w*|lawsuit\w*|sue|regulat\w+|legislation|"
    r"watermark\w*|protect\w+|opt[- ]out|glaze|nightshade)\b",
    re.IGNORECASE,
)
COPE_EXIT_RE = re.compile(
    r"\b(?:leaving (?:the industry|tech|writing|design)|changing careers?|"
    r"quit(?:ting)?|switching to trades|going back to school|giving up)\b",
    re.IGNORECASE,
)
COPE_DESPAIR_RE = re.compile(
    r"\b(?:hopeless|depress\w+|pointless|doomed|no future|give up|burnout|"
    r"burned out|crying|suicid\w+|nothing matters)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# 5. 16 Concrete Micro-Narratives (N01..N16)
# ---------------------------------------------------------------------------
NARRATIVES: list[tuple[str, str, str, re.Pattern[str]]] = [
    ("N01", "Junior Dev & Coding Obsolescence", "econ", re.compile(
        r"\b(?:junior dev\w*|entry[- ]level.*(?:dev|coding|swe|programming)|"
        r"learn(?:ing)? to code.*(?:pointless|dead|worthless)|cs degree.*(?:worthless|dead)|"
        r"devin|copilot.*replac\w*|ai.*replac\w* (?:programmers|developers|coders|engineers))\b",
        re.IGNORECASE,
    )),
    ("N02", "Visual Art Theft & Commission Collapse", "econ", re.compile(
        r"(?:\b(?:glaze|nightshade|art theft|stolen art|ai art.*steal\w*)\b|"
        r"(?:commissions?.*(?:dried up|gone|dead|lost)|"
        r"(?:midjourney|stable diffusion).*(?:artist|illustrator|graphic design|steal|theft)))",
        re.IGNORECASE,
    )),
    ("N03", "Writing & Copywriting Market Collapse", "econ", re.compile(
        r"(?:\b(?:copywrit\w*|freelance writ\w*|content writ\w*|upwork|fiverr)\b.*"
        r"\b(?:dead|dying|dried up|clients?|rates?|replac\w*|chatgpt)\b|"
        r"\bchatgpt\b.*\b(?:copywrit\w*|freelance writ\w*|content writ\w*)\b)",
        re.IGNORECASE,
    )),
    ("N04", "Corporate Layoffs & Hiring Freezes", "econ", re.compile(
        r"(?:\b(?:layoff\w*|laid off|hiring freeze|downsiz\w*|headcount)\b.*"
        r"\b(?:ai|automat\w+|chatgpt|cost[- ]?cut\w*)\b|"
        r"\b(?:ai|automat\w+)\b.*\b(?:layoff\w*|laid off|hiring freeze|downsiz\w*)\b)",
        re.IGNORECASE,
    )),
    ("N05", "AI Recruiting, ATS & Ghost Jobs", "econ", re.compile(
        r"\b(?:ats|applicant tracking|ai recruiter\w*|ai interview\w*|one[- ]way interview\w*|"
        r"ghost job\w*|auto[- ]reject\w*|ai.*screen\w* resumes?|resume.*ai detector)\b",
        re.IGNORECASE,
    )),
    ("N06", "Labor Strikes & Union Bargaining", "econ", re.compile(
        r"\b(?:wga|sag-?aftra|writers.? strike|actors.? strike|union\w*.*ai|"
        r"collective bargaining|residual\w*.*ai)\b",
        re.IGNORECASE,
    )),
    ("N07", "Copyright, Fair Use & Training Data Lawsuits", "social", re.compile(
        r"\b(?:copyright|fair use|training data|scraped without|intellectual property|"
        r"lawsuit\w*.*(?:openai|midjourney|stability|anthropic)|nyt lawsuit)\b",
        re.IGNORECASE,
    )),
    ("N08", "Deepfakes, Voice Cloning & Scams", "social", re.compile(
        r"\b(?:deepfake\w*|non-?consensual|voice clon\w+|ai scam\w*|ai fraud|"
        r"robocall\w*.*ai|impersonat\w*.*ai)\b",
        re.IGNORECASE,
    )),
    ("N09", "Election Interference & Disinformation", "social", re.compile(
        r"\b(?:election\w*.*(?:ai|deepfake|disinfo|misinfo)|disinformation|misinformation|"
        r"fake news|propaganda machine|media trust|erosion of trust)\b",
        re.IGNORECASE,
    )),
    ("N10", "Dead Internet & AI Slop Flood", "social", re.compile(
        r"\b(?:dead internet|ai slop|google search.*(?:ruined|unusable|spam)|"
        r"bot\w*.*flood|spam.*chatgpt|internet.*(?:dead|flooded).*ai)\b",
        re.IGNORECASE,
    )),
    ("N11", "Privacy, Surveillance & Biometrics", "social", re.compile(
        r"\b(?:surveillance state|facial recognition|biometric\w*|"
        r"(?:privacy|harvesting|user data).*(?:train\w*|scrape\w*|ai))\b",
        re.IGNORECASE,
    )),
    ("N12", "Academic Cheating & Turnitin False Positives", "home", re.compile(
        r"\b(?:turnitin|gptzero|ai detector\w*|false positive\w*.*(?:turnitin|ai|detector)|"
        r"falsely accused.*ai|cheating (?:with|using) (?:chatgpt|ai)|"
        r"homework.*(?:chatgpt|ai)|school essay\w*)\b",
        re.IGNORECASE,
    )),
    ("N13", "AI Companions, Parasocial Bonds & Mental Health", "home", re.compile(
        r"\b(?:character\.?ai|replika|ai girlfriend\w*|ai boyfriend\w*|"
        r"ai companion\w*|parasocial|ai psychosis|(?:addict\w+|obsess\w+).*ai|"
        r"ai therapist\w*)\b",
        re.IGNORECASE,
    )),
    ("N14", "AI Safety, Alignment & Pause Open Letter", "exist", re.compile(
        r"\b(?:ai alignment|ai safety|pause.*ai|6[- ]month.*moratorium|"
        r"open letter.*ai|existential risk|x-risk|p\s*\(\s*doom\s*\))\b",
        re.IGNORECASE,
    )),
    ("N15", "AGI, Extinction & Rogue Superintelligence", "exist", re.compile(
        r"\b(?:human extinction|wipe(?:d)? out humanity|end of (?:humanity|civilization)|"
        r"rogue ai|uncontrollable (?:ai|agi|superintelligence)|skynet|"
        r"kill(?:ing)? all humans|machine takeover|paperclip maximizer)\b",
        re.IGNORECASE,
    )),
    ("N16", "Autonomous Weapons & Military Escalation", "exist", re.compile(
        r"\b(?:autonomous weapons?|killer robots?|slaughterbots?|military ai|"
        r"drone swarm\w*|nuclear.*ai|pentagon.*ai)\b",
        re.IGNORECASE,
    )),
]

# Bot forensics helpers
AUTOMOD_HOME_FALSE_RE = re.compile(r"parent\s*(?:or|/)\s*child", re.IGNORECASE)
AUTOMOD_USE_FALSE_RE = re.compile(r"\bprompt\b", re.IGNORECASE)
BOT_BODY_RE = re.compile(
    r"i am a bot|this action was performed automatically", re.IGNORECASE
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def deterministic_mod(series: pd.Series, mod_n: int) -> np.ndarray:
    """Fast deterministic hash(id) % mod_n using zlib.crc32."""
    arr = series.fillna("").astype(str).tolist()
    return np.fromiter((zlib.crc32(s.encode("utf-8")) % mod_n for s in arr), dtype=np.uint32, count=len(arr))


def compute_ai_disambiguation(
    texts: pd.Series, sub_low: pd.Series, month: str
) -> dict[str, np.ndarray]:
    """Compute raw_ai, homonym breakdown, homonym_filtered, ai_exp, is_ai_core, ctx."""
    raw_ai = texts.str.contains(AI_RAW_RE, regex=True).to_numpy(dtype=bool)
    is_ai_core = sub_low.isin(AI_CORE_SET).to_numpy(dtype=bool)

    n = len(texts)
    homonym_filtered = np.zeros(n, dtype=bool)
    hom_adobe = np.zeros(n, dtype=bool)
    hom_pronoun = np.zeros(n, dtype=bool)
    hom_llm = np.zeros(n, dtype=bool)
    hom_claude = np.zeros(n, dtype=bool)
    hom_gemini = np.zeros(n, dtype=bool)
    hom_bard = np.zeros(n, dtype=bool)

    idx_raw = np.flatnonzero(raw_ai)
    if len(idx_raw) > 0:
        sub_txt = texts.iloc[idx_raw]
        sub_s = sub_low.iloc[idx_raw]

        has_unambig = sub_txt.str.contains(UNAMBIG_NON_HOMONYM_RE, regex=True).to_numpy(dtype=bool)

        has_ai_word = sub_txt.str.contains(WORD_AI_RE, regex=True).to_numpy(dtype=bool)
        has_llm = sub_txt.str.contains(WORD_LLM_RE, regex=True).to_numpy(dtype=bool)
        has_claude = sub_txt.str.contains(WORD_CLAUDE_RE, regex=True).to_numpy(dtype=bool)
        has_gemini = sub_txt.str.contains(WORD_GEMINI_RE, regex=True).to_numpy(dtype=bool)
        has_bard = sub_txt.str.contains(WORD_BARD_RE, regex=True).to_numpy(dtype=bool)

        # Adobe Illustrator check
        in_adobe_sub = sub_s.isin(ADOBE_SUBS).to_numpy(dtype=bool)
        has_adobe_ctx = sub_txt.str.contains(ADOBE_CTX_RE, regex=True).to_numpy(dtype=bool)
        has_adobe_unambig = sub_txt.str.contains(ADOBE_UNAMBIG_RE, regex=True).to_numpy(dtype=bool)
        is_adobe_hom = has_ai_word & (in_adobe_sub | has_adobe_ctx) & (~has_adobe_unambig)

        # Pronoun typo check (case-sensitive!)
        has_pronoun_typo = sub_txt.str.contains(PRONOUN_TYPO_RE, regex=True).to_numpy(dtype=bool)
        other_ai_besides_word = has_unambig | has_llm | has_claude | has_gemini | has_bard
        is_pronoun_hom = has_ai_word & has_pronoun_typo & (~other_ai_besides_word)

        # Law degree LL.M. check
        has_law_ctx = sub_txt.str.contains(LAW_CTX_RE, regex=True).to_numpy(dtype=bool)
        is_llm_hom = has_llm & has_law_ctx & (~has_unambig) & (~(has_ai_word & (~is_adobe_hom) & (~is_pronoun_hom)))

        # Claude Monet / clause of check
        has_claude_hom_pat = sub_txt.str.contains(CLAUDE_HOMONYM_RE, regex=True).to_numpy(dtype=bool)
        is_claude_hom = has_claude & has_claude_hom_pat & (~has_unambig)

        # Gemini before 2023-12, Bard before 2023-02
        is_gemini_hom = has_gemini & (month < "2023-12")
        is_bard_hom = has_bard & (month < "2023-02")

        ai_word_ok = has_ai_word & (~is_adobe_hom) & (~is_pronoun_hom)
        llm_ok = has_llm & (~is_llm_hom)
        claude_ok = has_claude & (~is_claude_hom)
        gemini_ok = has_gemini & (~is_gemini_hom)
        bard_ok = has_bard & (~is_bard_hom)

        any_valid = has_unambig | ai_word_ok | llm_ok | claude_ok | gemini_ok | bard_ok
        hom_mask = ~any_valid

        homonym_filtered[idx_raw] = hom_mask
        hom_adobe[idx_raw] = hom_mask & is_adobe_hom
        hom_pronoun[idx_raw] = hom_mask & is_pronoun_hom
        hom_llm[idx_raw] = hom_mask & is_llm_hom
        hom_claude[idx_raw] = hom_mask & is_claude_hom
        hom_gemini[idx_raw] = hom_mask & is_gemini_hom
        hom_bard[idx_raw] = hom_mask & is_bard_hom

    ai_exp = raw_ai & (~homonym_filtered)
    ctx = ai_exp | is_ai_core
    return {
        "raw_ai": raw_ai,
        "homonym_filtered": homonym_filtered,
        "hom_adobe": hom_adobe,
        "hom_pronoun": hom_pronoun,
        "hom_llm": hom_llm,
        "hom_claude": hom_claude,
        "hom_gemini": hom_gemini,
        "hom_bard": hom_bard,
        "ai_exp": ai_exp,
        "is_ai_core": is_ai_core,
        "ctx": ctx,
    }


def compute_fears_and_frames(
    texts: pd.Series, ctx: np.ndarray, raw_ctx: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Compute two-tier fears, frames, and optional naive *_raw flags."""
    n = len(texts)
    out: dict[str, np.ndarray] = {
        k: np.zeros(n, dtype=bool)
        for k in (
            "econ", "social", "home", "exist", "anyfear", "fearword",
            "hope", "skeptic", "use",
        )
    }

    idx_ctx = np.flatnonzero(ctx)
    if len(idx_ctx) > 0:
        t = texts.iloc[idx_ctx]
        fear_neg = t.str.contains(FEAR_NEG_RE, regex=True).to_numpy(dtype=bool)
        fearword = t.str.contains(FEARWORD_RE, regex=True).to_numpy(dtype=bool)

        econ_t1 = t.str.contains(ECON_T1_RE, regex=True).to_numpy(dtype=bool)
        econ_t2 = t.str.contains(ECON_T2_RE, regex=True).to_numpy(dtype=bool)
        econ = econ_t1 | (econ_t2 & fear_neg)

        social_t1 = t.str.contains(SOCIAL_T1_RE, regex=True).to_numpy(dtype=bool)
        social_t2 = t.str.contains(SOCIAL_T2_RE, regex=True).to_numpy(dtype=bool)
        social = social_t1 | (social_t2 & fear_neg)

        home_t1 = t.str.contains(HOME_T1_RE, regex=True).to_numpy(dtype=bool)
        home_t2 = t.str.contains(HOME_T2_RE, regex=True).to_numpy(dtype=bool)
        home_excl = t.str.contains(HOME_EXCLUDE_RE, regex=True).to_numpy(dtype=bool)
        home = home_t1 | (home_t2 & fear_neg & (~home_excl))

        exist_t1 = t.str.contains(EXIST_T1_RE, regex=True).to_numpy(dtype=bool)
        exist_t2 = t.str.contains(EXIST_T2_RE, regex=True).to_numpy(dtype=bool)
        exist = exist_t1 | (exist_t2 & fear_neg)

        anyfear = econ | social | home | exist

        hope = t.str.contains(HOPE_RE, regex=True).to_numpy(dtype=bool)
        skeptic = t.str.contains(SKEPTIC_RE, regex=True).to_numpy(dtype=bool)
        use = t.str.contains(USE_RE, regex=True).to_numpy(dtype=bool)

        out["econ"][idx_ctx] = econ
        out["social"][idx_ctx] = social
        out["home"][idx_ctx] = home
        out["exist"][idx_ctx] = exist
        out["anyfear"][idx_ctx] = anyfear
        out["fearword"][idx_ctx] = fearword
        out["hope"][idx_ctx] = hope
        out["skeptic"][idx_ctx] = skeptic
        out["use"][idx_ctx] = use

    if raw_ctx is not None:
        for k in ("econ_raw", "social_raw", "home_raw", "exist_raw", "hope_raw"):
            out[k] = np.zeros(n, dtype=bool)
        idx_r = np.flatnonzero(raw_ctx)
        if len(idx_r) > 0:
            tr = texts.iloc[idx_r]
            out["econ_raw"][idx_r] = (
                tr.str.contains(ECON_T1_RE, regex=True).to_numpy(dtype=bool)
                | tr.str.contains(ECON_T2_RE, regex=True).to_numpy(dtype=bool)
            )
            out["social_raw"][idx_r] = (
                tr.str.contains(SOCIAL_T1_RE, regex=True).to_numpy(dtype=bool)
                | tr.str.contains(SOCIAL_T2_RE, regex=True).to_numpy(dtype=bool)
            )
            out["home_raw"][idx_r] = (
                tr.str.contains(HOME_T1_RE, regex=True).to_numpy(dtype=bool)
                | tr.str.contains(HOME_T2_RE, regex=True).to_numpy(dtype=bool)
            )
            out["exist_raw"][idx_r] = (
                tr.str.contains(EXIST_T1_RE, regex=True).to_numpy(dtype=bool)
                | tr.str.contains(EXIST_T2_RE, regex=True).to_numpy(dtype=bool)
            )
            out["hope_raw"][idx_r] = (
                tr.str.contains(HOPE_RE, regex=True).to_numpy(dtype=bool)
                | tr.str.contains(HOPE_RAW_EXTRA_RE, regex=True).to_numpy(dtype=bool)
            )

    return out


# ---------------------------------------------------------------------------
# Pass 1 Worker: Submissions (RS_YYYY-MM.csv)
# ---------------------------------------------------------------------------
RS_USECOLS = [
    "id", "name", "author", "created_utc", "subreddit", "title", "selftext",
    "score", "num_comments", "upvote_ratio", "link_flair_text", "permalink",
]


def process_rs_file(filepath: str) -> dict[str, Any]:
    fname = os.path.basename(filepath)
    month = fname.replace("RS_", "").replace(".csv", "")

    df = pd.read_csv(
        filepath,
        usecols=RS_USECOLS,
        dtype={
            "id": str, "name": str, "author": str, "subreddit": str,
            "title": str, "selftext": str, "link_flair_text": str, "permalink": str,
        },
        low_memory=False,
    )
    df["created_utc"] = pd.to_numeric(df["created_utc"], errors="coerce").fillna(0.0)
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
    df["num_comments"] = pd.to_numeric(df["num_comments"], errors="coerce").fillna(0.0)
    df["upvote_ratio"] = pd.to_numeric(df["upvote_ratio"], errors="coerce").fillna(np.nan)

    sub_raw = df["subreddit"].fillna("").astype(str)
    sub_low = sub_raw.str.lower()
    df["subreddit_canon"] = sub_low.map(SUB_LOWER_TO_CANONICAL).fillna(sub_raw)
    df["community"] = sub_low.map(SUB_TO_COMMUNITY).fillna("Other")

    texts = (df["title"].fillna("") + " " + df["selftext"].fillna("")).str.strip()

    disamb = compute_ai_disambiguation(texts, sub_low, month)
    raw_ctx = disamb["raw_ai"] | disamb["is_ai_core"]
    ff = compute_fears_and_frames(texts, disamb["ctx"], raw_ctx=raw_ctx)

    # Locus & Coping on anyfear == True
    n = len(df)
    anyfear = ff["anyfear"]
    locus_personal = np.zeros(n, dtype=bool)
    locus_abstract = np.zeros(n, dtype=bool)
    cope_upskill = np.zeros(n, dtype=bool)
    cope_resist = np.zeros(n, dtype=bool)
    cope_exit = np.zeros(n, dtype=bool)
    cope_despair = np.zeros(n, dtype=bool)
    coping_strategy = np.full(n, "", dtype=object)

    idx_fear = np.flatnonzero(anyfear)
    if len(idx_fear) > 0:
        tf = texts.iloc[idx_fear]
        fp = tf.str.contains(FIRST_PERSON_RE, regex=True).to_numpy(dtype=bool)
        pe = tf.str.contains(PERSONAL_EVENT_RE, regex=True).to_numpy(dtype=bool)
        lp = fp & pe
        locus_personal[idx_fear] = lp
        locus_abstract[idx_fear] = ~lp

        cu = tf.str.contains(COPE_UPSKILL_RE, regex=True).to_numpy(dtype=bool)
        cr = tf.str.contains(COPE_RESIST_RE, regex=True).to_numpy(dtype=bool)
        ce = tf.str.contains(COPE_EXIT_RE, regex=True).to_numpy(dtype=bool)
        cd = tf.str.contains(COPE_DESPAIR_RE, regex=True).to_numpy(dtype=bool)

        cope_upskill[idx_fear] = cu
        cope_resist[idx_fear] = cr
        cope_exit[idx_fear] = ce
        cope_despair[idx_fear] = cd

        strat = np.full(len(idx_fear), "unclassified", dtype=object)
        strat[cu] = "upskilling_adaptation"
        strat[cr] = "resistance_regulation"
        strat[ce] = "career_exit"
        strat[cd] = "despair_helplessness"
        coping_strategy[idx_fear] = strat

    # 16 Micro-narratives on ctx == True
    idx_ctx = np.flatnonzero(disamb["ctx"])
    narr_rows = []
    if len(idx_ctx) > 0:
        tc = texts.iloc[idx_ctx]
        sub_c = df["community"].iloc[idx_ctx]
        for nid, nlabel, ndom, nre in NARRATIVES:
            m = tc.str.contains(nre, regex=True).to_numpy(dtype=bool)
            total_m = int(m.sum())
            by_comm = sub_c[m].value_counts().to_dict() if total_m > 0 else {}
            narr_rows.append({
                "month": month,
                "narrative_id": nid,
                "narrative_label": nlabel,
                "fear_domain": ndom,
                "ctx_posts_total": int(len(idx_ctx)),
                "narrative_posts": total_m,
                "by_community": by_comm,
            })
    else:
        for nid, nlabel, ndom, _ in NARRATIVES:
            narr_rows.append({
                "month": month,
                "narrative_id": nid,
                "narrative_label": nlabel,
                "fear_domain": ndom,
                "ctx_posts_total": 0,
                "narrative_posts": 0,
                "by_community": {},
            })

    # Attach flags for grouping
    flag_df = pd.DataFrame({
        "month": month,
        "community": df["community"],
        "subreddit": df["subreddit_canon"],
        "total_posts": 1,
        "raw_ai": disamb["raw_ai"].astype(np.int64),
        "homonym_filtered": disamb["homonym_filtered"].astype(np.int64),
        "hom_adobe": disamb["hom_adobe"].astype(np.int64),
        "hom_pronoun": disamb["hom_pronoun"].astype(np.int64),
        "hom_llm": disamb["hom_llm"].astype(np.int64),
        "hom_claude": disamb["hom_claude"].astype(np.int64),
        "hom_gemini": disamb["hom_gemini"].astype(np.int64),
        "hom_bard": disamb["hom_bard"].astype(np.int64),
        "ai_exp": disamb["ai_exp"].astype(np.int64),
        "is_ai_core": disamb["is_ai_core"].astype(np.int64),
        "ctx": disamb["ctx"].astype(np.int64),
        "econ": ff["econ"].astype(np.int64),
        "social": ff["social"].astype(np.int64),
        "home": ff["home"].astype(np.int64),
        "exist": ff["exist"].astype(np.int64),
        "anyfear": ff["anyfear"].astype(np.int64),
        "fearword": ff["fearword"].astype(np.int64),
        "econ_raw": ff["econ_raw"].astype(np.int64),
        "social_raw": ff["social_raw"].astype(np.int64),
        "home_raw": ff["home_raw"].astype(np.int64),
        "exist_raw": ff["exist_raw"].astype(np.int64),
        "hope": ff["hope"].astype(np.int64),
        "hope_raw": ff["hope_raw"].astype(np.int64),
        "skeptic": ff["skeptic"].astype(np.int64),
        "use": ff["use"].astype(np.int64),
        "locus_personal": locus_personal.astype(np.int64),
        "locus_abstract": locus_abstract.astype(np.int64),
        "cope_upskill": cope_upskill.astype(np.int64),
        "cope_resist": cope_resist.astype(np.int64),
        "cope_exit": cope_exit.astype(np.int64),
        "cope_despair": cope_despair.astype(np.int64),
        "score_sum": df["score"],
        "num_comments_sum": df["num_comments"],
    })
    sub_monthly = (
        flag_df.groupby(["month", "community", "subreddit"], as_index=False)
        .sum(numeric_only=True)
    )

    # Link lookup for ALL ctx posts
    link_ids_all = ("t3_" + df["id"].fillna("").astype(str)).to_numpy()
    ctx_post_utc = dict(zip(link_ids_all[idx_ctx], df["created_utc"].iloc[idx_ctx].to_numpy()))

    # Sample selection for ai_posts: 100% ctx & anyfear + 5% (hash % 20 == 0) of ctx & ~anyfear
    id_mod20 = deterministic_mod(df["id"], 20)
    keep_ai_posts = (disamb["ctx"] & anyfear) | (disamb["ctx"] & (~anyfear) & (id_mod20 == 0))

    # Candidate GPU sample: all ai_exp & ~is_ai_core + 10% (hash % 10 == 0) of ai_exp & is_ai_core
    id_mod10 = deterministic_mod(df["id"], 10)
    keep_gpu = (disamb["ai_exp"] & (~disamb["is_ai_core"])) | (
        disamb["ai_exp"] & disamb["is_ai_core"] & (id_mod10 == 0)
    )
    keep_314 = disamb["ai_exp"] & anyfear

    keep_any = keep_ai_posts | keep_gpu | keep_314
    saved_cols_df = pd.DataFrame({
        "id": df["id"].iloc[keep_any].values,
        "link_id": link_ids_all[keep_any],
        "name": df["name"].iloc[keep_any].values,
        "created_utc": df["created_utc"].iloc[keep_any].values,
        "month": month,
        "subreddit": df["subreddit_canon"].iloc[keep_any].values,
        "community": df["community"].iloc[keep_any].values,
        "is_ai_core": disamb["is_ai_core"][keep_any],
        "ai_exp": disamb["ai_exp"][keep_any],
        "ctx": disamb["ctx"][keep_any],
        "author": df["author"].fillna("").iloc[keep_any].values,
        "score": df["score"].iloc[keep_any].values,
        "num_comments": df["num_comments"].iloc[keep_any].values,
        "upvote_ratio": df["upvote_ratio"].iloc[keep_any].values,
        "link_flair_text": df["link_flair_text"].fillna("").iloc[keep_any].values,
        "title": df["title"].fillna("").iloc[keep_any].values,
        "selftext": df["selftext"].fillna("").iloc[keep_any].values,
        "permalink": df["permalink"].fillna("").iloc[keep_any].values,
        "econ": ff["econ"][keep_any],
        "social": ff["social"][keep_any],
        "home": ff["home"][keep_any],
        "exist": ff["exist"][keep_any],
        "anyfear": anyfear[keep_any],
        "fearword": ff["fearword"][keep_any],
        "hope": ff["hope"][keep_any],
        "skeptic": ff["skeptic"][keep_any],
        "use": ff["use"][keep_any],
        "locus_personal": locus_personal[keep_any],
        "locus_abstract": locus_abstract[keep_any],
        "coping_strategy": coping_strategy[keep_any],
        "_is_ai_post": keep_ai_posts[keep_any],
        "_is_gpu": keep_gpu[keep_any],
        "_is_314": keep_314[keep_any],
    })
    saved_cols_df["sample_weight"] = np.where(saved_cols_df["anyfear"], 1.0, 20.0)

    # Clean human authors for longitudinal, network, and migration origin
    auth = df["author"].fillna("").astype(str)
    auth_low = auth.str.lower()
    is_bot_sub = (
        auth_low.isin({"automoderator", "[deleted]", "chatgpt-modteam", ""})
        | auth_low.str.endswith(("bot", "_bot", "-bot"))
    )
    human_mask = ~is_bot_sub

    # Author longitudinal (submissions contribution)
    wave = 1 if month <= "2023-06" else 2
    sub_auth_df = pd.DataFrame({
        "author": auth[human_mask].values,
        "n_total": np.ones(int(human_mask.sum()), dtype=np.int32),
        "n_ctx": disamb["ctx"][human_mask].astype(np.int32),
        "n_fear": ff["anyfear"][human_mask].astype(np.int32),
        "n_skeptic": ff["skeptic"][human_mask].astype(np.int32),
        "n_use_hope": (ff["use"][human_mask] | ff["hope"][human_mask]).astype(np.int32),
        "n_general": (
            disamb["ctx"][human_mask]
            & (~ff["anyfear"][human_mask])
            & (~ff["skeptic"][human_mask])
            & (~(ff["use"][human_mask] | ff["hope"][human_mask]))
        ).astype(np.int32),
    })
    auth_wave_agg = sub_auth_df.groupby("author", as_index=False).sum()

    # Author network (author, subreddit) counts
    net_df = pd.DataFrame({
        "author": auth[human_mask].values,
        "subreddit": df["subreddit_canon"].iloc[human_mask].values,
        "cnt": np.ones(int(human_mask.sum()), dtype=np.int32),
    }).groupby(["author", "subreddit"], as_index=False).sum()

    # Origin AI-fear posts in Career/Creative subreddits
    origin_mask = human_mask & disamb["ctx"] & anyfear & sub_low.isin(CAREER_CREATIVE_ORIGIN_SUBS).to_numpy()
    origin_df = pd.DataFrame({
        "author": auth[origin_mask].values,
        "origin_subreddit": df["subreddit_canon"].iloc[origin_mask].values,
        "origin_community": df["community"].iloc[origin_mask].values,
        "first_fear_utc": df["created_utc"].iloc[origin_mask].values,
        "first_fear_month": month,
        "econ": ff["econ"][origin_mask],
        "social": ff["social"][origin_mask],
        "home": ff["home"][origin_mask],
        "exist": ff["exist"][origin_mask],
    })
    if len(origin_df) > 0:
        origin_df = origin_df.sort_values("first_fear_utc").drop_duplicates("author", keep="first")

    # Also record submission-side migration destinations (in case user posted a submission in dest sub)
    dest_mask = human_mask & sub_low.isin(set(MIGRATION_DEST_MAP)).to_numpy()
    sub_mig_dest = pd.DataFrame({
        "author": auth[dest_mask].values,
        "dest_subreddit": df["subreddit_canon"].iloc[dest_mask].values,
        "dest_category": sub_low[dest_mask].map(MIGRATION_DEST_MAP).values,
        "created_utc": df["created_utc"].iloc[dest_mask].values,
    })

    return {
        "month": month,
        "sub_monthly": sub_monthly,
        "narr_rows": narr_rows,
        "ctx_post_utc": ctx_post_utc,
        "saved_df": saved_cols_df,
        "wave": wave,
        "auth_wave_agg": auth_wave_agg,
        "net_df": net_df,
        "origin_df": origin_df,
        "sub_mig_dest": sub_mig_dest,
    }


# ---------------------------------------------------------------------------
# Pass 2 Worker: Comments (RC_YYYY-MM.csv)
# ---------------------------------------------------------------------------
RC_USECOLS = [
    "id", "author", "created_utc", "subreddit", "body", "score",
    "link_id", "parent_id", "controversiality",
]

_WORKER_CTX_POST_UTC: dict[str, float] = {}
_WORKER_AI_POSTS_UTC: dict[str, float] = {}
_WORKER_ORIGIN_AUTHORS: set[str] = set()


def _init_rc_worker(shared_pkl_path: str) -> None:
    global _WORKER_CTX_POST_UTC, _WORKER_AI_POSTS_UTC, _WORKER_ORIGIN_AUTHORS
    with open(shared_pkl_path, "rb") as f:
        data = pickle.load(f)
    _WORKER_CTX_POST_UTC = data["ctx_post_utc"]
    _WORKER_AI_POSTS_UTC = data["ai_posts_utc"]
    _WORKER_ORIGIN_AUTHORS = data["origin_authors"]


def process_rc_file(filepath: str) -> dict[str, Any]:
    fname = os.path.basename(filepath)
    month = fname.replace("RC_", "").replace(".csv", "")
    wave = 1 if month <= "2023-06" else 2

    # Accumulators
    com_monthly_chunks: list[pd.DataFrame] = []
    echo_chunks: list[pd.DataFrame] = []
    mig_chunks: list[pd.DataFrame] = []
    auth_wave_chunks: list[pd.DataFrame] = []
    net_chunks: list[pd.DataFrame] = []

    # Bot forensics per-thread earliest responders (for ctx threads)
    # link_id -> (utc, author, is_bot_flag)
    first_all: dict[str, tuple[float, str, bool]] = {}
    first_clean: dict[str, tuple[float, str]] = {}
    automod_total = 0
    automod_false_home = 0
    automod_false_use = 0

    reader = pd.read_csv(
        filepath,
        usecols=RC_USECOLS,
        dtype={
            "id": str, "author": str, "subreddit": str, "body": str,
            "link_id": str, "parent_id": str,
        },
        chunksize=RC_CHUNK_SIZE,
        low_memory=False,
    )

    for chunk in reader:
        chunk["created_utc"] = pd.to_numeric(chunk["created_utc"], errors="coerce").fillna(0.0)
        chunk["score"] = pd.to_numeric(chunk["score"], errors="coerce").fillna(0.0)
        chunk["controversiality"] = pd.to_numeric(chunk["controversiality"], errors="coerce").fillna(0).astype(np.int64)

        sub_raw = chunk["subreddit"].fillna("").astype(str)
        sub_low = sub_raw.str.lower()
        sub_canon = sub_low.map(SUB_LOWER_TO_CANONICAL).fillna(sub_raw)
        comm = sub_low.map(SUB_TO_COMMUNITY).fillna("Other")

        body = chunk["body"].fillna("").astype(str)
        auth = chunk["author"].fillna("").astype(str)
        auth_low = auth.str.lower()

        is_deleted = (
            chunk["body"].isna().to_numpy()
            | body.isin(["[deleted]", "[removed]", ""]).to_numpy()
            | auth_low.eq("[deleted]").to_numpy()
        )
        is_bot = (
            auth_low.isin({"automoderator", "chatgpt-modteam"}).to_numpy()
            | auth_low.str.endswith(("bot", "_bot", "-bot")).to_numpy()
            | body.str.contains(BOT_BODY_RE, regex=True).to_numpy()
        )
        is_clean = (~is_bot) & (~is_deleted)

        # AutoModerator false-trigger forensics
        am_mask = auth_low.eq("automoderator").to_numpy()
        if am_mask.any():
            am_bodies = body.iloc[am_mask]
            automod_total += int(am_mask.sum())
            automod_false_home += int(am_bodies.str.contains(AUTOMOD_HOME_FALSE_RE, regex=True).sum())
            automod_false_use += int(am_bodies.str.contains(AUTOMOD_USE_FALSE_RE, regex=True).sum())

        # Bot forensics: earliest responder for ctx threads where comment_utc >= post_utc
        link_arr = chunk["link_id"].fillna("").astype(str).to_numpy()
        utc_arr = chunk["created_utc"].to_numpy()
        auth_arr = auth.to_numpy()
        in_ctx_thread = np.fromiter(
            (lid in _WORKER_CTX_POST_UTC for lid in link_arr), dtype=bool, count=len(link_arr)
        )
        if in_ctx_thread.any():
            idx_t = np.flatnonzero(in_ctx_thread)
            for idx in idx_t:
                lid = link_arr[idx]
                c_utc = float(utc_arr[idx])
                p_utc = _WORKER_CTX_POST_UTC[lid]
                if c_utc < p_utc:
                    continue
                if not is_deleted[idx]:
                    prev = first_all.get(lid)
                    if prev is None or c_utc < prev[0]:
                        first_all[lid] = (c_utc, str(auth_arr[idx]), bool(is_bot[idx]))
                if is_clean[idx]:
                    prev_c = first_clean.get(lid)
                    if prev_c is None or c_utc < prev_c[0]:
                        first_clean[lid] = (c_utc, str(auth_arr[idx]))

        # Thread echo: clean comments in saved ai_posts threads
        in_ai_posts = np.fromiter(
            (lid in _WORKER_AI_POSTS_UTC for lid in link_arr), dtype=bool, count=len(link_arr)
        )
        echo_mask = is_clean & in_ai_posts
        if echo_mask.any():
            idx_e = np.flatnonzero(echo_mask)
            ebody = body.iloc[idx_e]
            e_ff = compute_fears_and_frames(ebody, np.ones(len(idx_e), dtype=bool))
            elids = link_arr[idx_e]
            e_c_utc = utc_arr[idx_e]
            e_p_utc = np.fromiter((_WORKER_AI_POSTS_UTC[l] for l in elids), dtype=np.float64, count=len(elids))
            delta_min = (e_c_utc - e_p_utc) / 60.0

            edf = pd.DataFrame({
                "link_id": elids,
                "n_com_clean": np.ones(len(idx_e), dtype=np.int64),
                "com_econ": e_ff["econ"].astype(np.int64),
                "com_social": e_ff["social"].astype(np.int64),
                "com_home": e_ff["home"].astype(np.int64),
                "com_exist": e_ff["exist"].astype(np.int64),
                "com_anyfear": e_ff["anyfear"].astype(np.int64),
                "com_hope": e_ff["hope"].astype(np.int64),
                "com_skeptic": e_ff["skeptic"].astype(np.int64),
                "com_use": e_ff["use"].astype(np.int64),
                "controversial_count": chunk["controversiality"].iloc[idx_e].to_numpy(),
                "lat_lt5m": ((delta_min >= 0) & (delta_min < 5)).astype(np.int64),
                "lat_5_15m": ((delta_min >= 5) & (delta_min < 15)).astype(np.int64),
                "lat_15_60m": ((delta_min >= 15) & (delta_min < 60)).astype(np.int64),
                "lat_1_6h": ((delta_min >= 60) & (delta_min < 360)).astype(np.int64),
                "lat_6_24h": ((delta_min >= 360) & (delta_min < 1440)).astype(np.int64),
                "lat_gt24h": (delta_min >= 1440).astype(np.int64),
            })
            echo_chunks.append(edf.groupby("link_id", as_index=False).sum())

        # Exact volume counts + 10% deterministic sample for com_monthly
        id_mod10 = deterministic_mod(chunk["id"], 10)
        sample_clean = is_clean & (id_mod10 == 0)

        vol_df = pd.DataFrame({
            "month": month,
            "community": comm.values,
            "subreddit": sub_canon.values,
            "total_comments": np.ones(len(chunk), dtype=np.int64),
            "bot_comments": is_bot.astype(np.int64),
            "deleted_comments": is_deleted.astype(np.int64),
            "clean_comments": is_clean.astype(np.int64),
            "sample_clean_comments": sample_clean.astype(np.int64),
            "sample_raw_ai": np.zeros(len(chunk), dtype=np.int64),
            "sample_homonym_filtered": np.zeros(len(chunk), dtype=np.int64),
            "sample_ai_exp": np.zeros(len(chunk), dtype=np.int64),
            "sample_ctx": np.zeros(len(chunk), dtype=np.int64),
            "sample_econ": np.zeros(len(chunk), dtype=np.int64),
            "sample_social": np.zeros(len(chunk), dtype=np.int64),
            "sample_home": np.zeros(len(chunk), dtype=np.int64),
            "sample_exist": np.zeros(len(chunk), dtype=np.int64),
            "sample_anyfear": np.zeros(len(chunk), dtype=np.int64),
            "sample_fearword": np.zeros(len(chunk), dtype=np.int64),
            "sample_hope": np.zeros(len(chunk), dtype=np.int64),
            "sample_skeptic": np.zeros(len(chunk), dtype=np.int64),
            "sample_use": np.zeros(len(chunk), dtype=np.int64),
            "sample_econ_raw": np.zeros(len(chunk), dtype=np.int64),
            "sample_social_raw": np.zeros(len(chunk), dtype=np.int64),
            "sample_home_raw": np.zeros(len(chunk), dtype=np.int64),
            "sample_exist_raw": np.zeros(len(chunk), dtype=np.int64),
            "sample_hope_raw": np.zeros(len(chunk), dtype=np.int64),
        })

        if sample_clean.any():
            idx_s = np.flatnonzero(sample_clean)
            s_dis = compute_ai_disambiguation(body.iloc[idx_s], sub_low.iloc[idx_s], month)
            s_ff = compute_fears_and_frames(
                body.iloc[idx_s], s_dis["ctx"], raw_ctx=(s_dis["raw_ai"] | s_dis["is_ai_core"])
            )
            vol_df.iloc[idx_s, vol_df.columns.get_loc("sample_raw_ai")] = s_dis["raw_ai"].astype(np.int64)
            vol_df.iloc[idx_s, vol_df.columns.get_loc("sample_homonym_filtered")] = s_dis["homonym_filtered"].astype(np.int64)
            vol_df.iloc[idx_s, vol_df.columns.get_loc("sample_ai_exp")] = s_dis["ai_exp"].astype(np.int64)
            vol_df.iloc[idx_s, vol_df.columns.get_loc("sample_ctx")] = s_dis["ctx"].astype(np.int64)
            for k in (
                "econ", "social", "home", "exist", "anyfear", "fearword",
                "hope", "skeptic", "use",
                "econ_raw", "social_raw", "home_raw", "exist_raw", "hope_raw",
            ):
                vol_df.iloc[idx_s, vol_df.columns.get_loc(f"sample_{k}")] = s_ff[k].astype(np.int64)

        com_monthly_chunks.append(
            vol_df.groupby(["month", "community", "subreddit"], as_index=False).sum(numeric_only=True)
        )

        # Clean human comments for author longitudinal, migration, network
        human_mask = is_clean & (auth.ne("").to_numpy()) & (auth_low.ne("[deleted]").to_numpy())
        if human_mask.any():
            idx_h = np.flatnonzero(human_mask)
            h_auth = auth_arr[idx_h]
            h_sub_canon = sub_canon.iloc[idx_h].to_numpy()
            h_sub_low = sub_low.iloc[idx_h]

            # Network (author, subreddit) count
            ndf = pd.DataFrame({
                "author": h_auth,
                "subreddit": h_sub_canon,
                "cnt": np.ones(len(idx_h), dtype=np.int32),
            }).groupby(["author", "subreddit"], as_index=False).sum()
            net_chunks.append(ndf)

            # Migration destination hits
            in_origin = np.fromiter(
                (a in _WORKER_ORIGIN_AUTHORS for a in h_auth), dtype=bool, count=len(h_auth)
            )
            in_dest = h_sub_low.isin(set(MIGRATION_DEST_MAP)).to_numpy()
            mig_mask = in_origin & in_dest
            if mig_mask.any():
                idx_m = np.flatnonzero(mig_mask)
                mig_chunks.append(pd.DataFrame({
                    "author": h_auth[idx_m],
                    "dest_subreddit": h_sub_canon[idx_m],
                    "dest_category": h_sub_low.iloc[idx_m].map(MIGRATION_DEST_MAP).to_numpy(),
                    "created_utc": utc_arr[idx_h[idx_m]],
                }))

            # Longitudinal stances on ALL clean human comments
            h_dis = compute_ai_disambiguation(body.iloc[idx_h], h_sub_low, month)
            h_ff = compute_fears_and_frames(body.iloc[idx_h], h_dis["ctx"])
            adf = pd.DataFrame({
                "author": h_auth,
                "n_total": np.ones(len(idx_h), dtype=np.int32),
                "n_ctx": h_dis["ctx"].astype(np.int32),
                "n_fear": h_ff["anyfear"].astype(np.int32),
                "n_skeptic": h_ff["skeptic"].astype(np.int32),
                "n_use_hope": (h_ff["use"] | h_ff["hope"]).astype(np.int32),
                "n_general": (
                    h_dis["ctx"]
                    & (~h_ff["anyfear"])
                    & (~h_ff["skeptic"])
                    & (~(h_ff["use"] | h_ff["hope"]))
                ).astype(np.int32),
            }).groupby("author", as_index=False).sum()
            auth_wave_chunks.append(adf)

    com_monthly = (
        pd.concat(com_monthly_chunks, ignore_index=True)
        .groupby(["month", "community", "subreddit"], as_index=False)
        .sum(numeric_only=True)
        if com_monthly_chunks
        else pd.DataFrame()
    )
    echo_df = (
        pd.concat(echo_chunks, ignore_index=True).groupby("link_id", as_index=False).sum()
        if echo_chunks
        else pd.DataFrame()
    )
    mig_df = pd.concat(mig_chunks, ignore_index=True) if mig_chunks else pd.DataFrame()
    auth_wave_df = (
        pd.concat(auth_wave_chunks, ignore_index=True).groupby("author", as_index=False).sum()
        if auth_wave_chunks
        else pd.DataFrame()
    )
    net_df = (
        pd.concat(net_chunks, ignore_index=True).groupby(["author", "subreddit"], as_index=False).sum()
        if net_chunks
        else pd.DataFrame()
    )

    return {
        "month": month,
        "wave": wave,
        "com_monthly": com_monthly,
        "echo_df": echo_df,
        "first_all": first_all,
        "first_clean": first_clean,
        "automod_total": automod_total,
        "automod_false_home": automod_false_home,
        "automod_false_use": automod_false_use,
        "mig_df": mig_df,
        "auth_wave_df": auth_wave_df,
        "net_df": net_df,
    }


def _assign_dominant_stance(df: pd.DataFrame, prefix: str) -> pd.Series:
    ctx = df[f"{prefix}_ctx"].to_numpy()
    fear = df[f"{prefix}_fear"].to_numpy()
    skep = df[f"{prefix}_skeptic"].to_numpy()
    uh = df[f"{prefix}_use_hope"].to_numpy()

    stance = np.full(len(df), "General Discussion", dtype=object)
    has_active = (ctx > 0) & ((fear > 0) | (skep > 0) | (uh > 0))
    # Tie-break: Fear > Skepticism > Practical Use / Optimism
    is_uh = has_active & (uh > fear) & (uh > skep)
    is_skep = has_active & (skep > fear) & (skep >= uh)
    is_fear = has_active & (fear >= skep) & (fear >= uh)
    stance[is_uh] = "Practical Use / Optimism"
    stance[is_skep] = "Skepticism / Hype-Criticism"
    stance[is_fear] = "Fear / Threat"
    return pd.Series(stance, index=df.index)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    CACHE_V2_DIR.mkdir(parents=True, exist_ok=True)
    ENRICHED_DIR.mkdir(parents=True, exist_ok=True)

    rs_files = sorted(glob.glob(str(OUTPUT_DIR / "*" / "RS_*.csv")))
    rc_files = sorted(glob.glob(str(OUTPUT_DIR / "*" / "RC_*.csv")))
    print(f"Found {len(rs_files)} RS files and {len(rc_files)} RC files.", flush=True)
    if not rs_files or not rc_files:
        raise FileNotFoundError("Expected RS_*.csv and RC_*.csv in output/*/")

    # ------------------------------------------------------------------
    # PASS 1: Submissions
    # ------------------------------------------------------------------
    t_p1 = time.time()
    print(f"[Pass 1] Processing {len(rs_files)} RS_*.csv files with {MAX_WORKERS} workers...", flush=True)

    sub_monthly_list: list[pd.DataFrame] = []
    narr_agg: dict[tuple[str, str], dict[str, Any]] = {}
    ctx_post_utc: dict[str, float] = {}
    saved_dfs: list[pd.DataFrame] = []
    wave1_auth_parts: list[pd.DataFrame] = []
    wave2_auth_parts: list[pd.DataFrame] = []
    net_parts: list[pd.DataFrame] = []
    origin_parts: list[pd.DataFrame] = []
    sub_mig_dest_parts: list[pd.DataFrame] = []

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(process_rs_file, f): f for f in rs_files}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            sub_monthly_list.append(res["sub_monthly"])
            ctx_post_utc.update(res["ctx_post_utc"])
            saved_dfs.append(res["saved_df"])
            if len(res["auth_wave_agg"]) > 0:
                if res["wave"] == 1:
                    wave1_auth_parts.append(res["auth_wave_agg"])
                else:
                    wave2_auth_parts.append(res["auth_wave_agg"])
            if len(res["net_df"]) > 0:
                net_parts.append(res["net_df"])
            if len(res["origin_df"]) > 0:
                origin_parts.append(res["origin_df"])
            if len(res["sub_mig_dest"]) > 0:
                sub_mig_dest_parts.append(res["sub_mig_dest"])

            for nr in res["narr_rows"]:
                key = (nr["month"], nr["narrative_id"])
                narr_agg[key] = nr
            print(f"  [Pass 1] ({i}/{len(rs_files)}) finished {res['month']}", flush=True)

    sub_monthly = (
        pd.concat(sub_monthly_list, ignore_index=True)
        .sort_values(["month", "community", "subreddit"])
        .reset_index(drop=True)
    )
    sub_monthly.to_parquet(CACHE_V2_DIR / "sub_monthly.parquet", index=False)

    # Community summary (28 active + documented 0s)
    comm_sum = (
        sub_monthly.groupby(["community", "subreddit"], as_index=False)
        .sum(numeric_only=True)
    )
    present_subs = set(comm_sum["subreddit"].str.lower())
    zero_rows = []
    for grp, subs in COMMUNITY_GROUPS.items():
        for s in subs:
            if s.lower() not in present_subs:
                zero_rows.append({
                    "community": grp,
                    "subreddit": "FreelanceWriters" if s == "freelancewriters" else s,
                    **{c: 0 for c in comm_sum.columns if c not in ("community", "subreddit")},
                })
    if zero_rows:
        comm_sum = pd.concat([comm_sum, pd.DataFrame(zero_rows)], ignore_index=True)
    comm_sum.to_parquet(CACHE_V2_DIR / "community_summary.parquet", index=False)

    # Micro-narratives monthly + community breakdown
    narr_df = pd.DataFrame([
        {
            "month": v["month"],
            "narrative_id": v["narrative_id"],
            "narrative_label": v["narrative_label"],
            "fear_domain": v["fear_domain"],
            "ctx_posts_total": v["ctx_posts_total"],
            "narrative_posts": v["narrative_posts"],
            "share_of_ctx_pct": (100.0 * v["narrative_posts"] / v["ctx_posts_total"]) if v["ctx_posts_total"] > 0 else 0.0,
        }
        for v in narr_agg.values()
    ]).sort_values(["narrative_id", "month"]).reset_index(drop=True)
    max_cnt = narr_df.groupby("narrative_id")["narrative_posts"].transform("max").replace(0, 1)
    max_shr = narr_df.groupby("narrative_id")["share_of_ctx_pct"].transform("max").replace(0.0, 1.0)
    narr_df["peak_norm_count"] = narr_df["narrative_posts"] / max_cnt
    narr_df["peak_norm_share"] = narr_df["share_of_ctx_pct"] / max_shr
    narr_df.to_parquet(CACHE_V2_DIR / "sub_narratives_monthly.parquet", index=False)

    narr_comm_rows = []
    for v in narr_agg.values():
        for c_name, c_cnt in v["by_community"].items():
            narr_comm_rows.append({
                "month": v["month"],
                "narrative_id": v["narrative_id"],
                "narrative_label": v["narrative_label"],
                "fear_domain": v["fear_domain"],
                "community": c_name,
                "narrative_posts": c_cnt,
            })
    pd.DataFrame(narr_comm_rows).to_parquet(CACHE_V2_DIR / "sub_narratives_community.parquet", index=False)

    # Combine saved submission subsets
    all_saved = pd.concat(saved_dfs, ignore_index=True)
    ai_posts_df = all_saved[all_saved["_is_ai_post"]].drop(
        columns=["_is_ai_post", "_is_gpu", "_is_314"]
    ).reset_index(drop=True)
    ai_posts_df.to_parquet(CACHE_V2_DIR / "ai_posts.parquet", index=False)

    # 3_14.csv: all explicit AI & fear posts across all 36 months
    df_314 = all_saved[all_saved["_is_314"]].drop(
        columns=["_is_ai_post", "_is_gpu", "_is_314", "sample_weight", "ctx"]
    ).sort_values(["created_utc", "id"]).reset_index(drop=True)
    df_314.to_csv(EXPORT_314_CSV, index=False)

    # candidates_for_gpu.parquet: all explicit non-AI-core AI posts + stratified AI-core sample
    gpu_df = all_saved[all_saved["_is_gpu"]].drop(
        columns=["_is_ai_post", "_is_gpu", "_is_314", "sample_weight"]
    ).copy()
    gpu_df["candidate_pool"] = np.where(
        gpu_df["is_ai_core"], "ai_core_stratified_10pct", "non_ai_core_explicit_all"
    )
    gpu_df["pool_weight"] = np.where(gpu_df["is_ai_core"], 10.0, 1.0)
    gpu_df.to_parquet(EXPORT_GPU_PARQUET, index=False)

    # Lookup tables for Pass 2
    ai_posts_utc = dict(zip(ai_posts_df["link_id"], ai_posts_df["created_utc"]))

    origin_df = (
        pd.concat(origin_parts, ignore_index=True)
        .sort_values("first_fear_utc")
        .drop_duplicates("author", keep="first")
        if origin_parts
        else pd.DataFrame(columns=["author", "origin_subreddit", "origin_community", "first_fear_utc", "first_fear_month", "econ", "social", "home", "exist"])
    )
    origin_authors = set(origin_df["author"].tolist())

    shared_pkl = CACHE_V2_DIR / "_tmp_worker_ctx.pkl"
    with open(shared_pkl, "wb") as f:
        pickle.dump({
            "ctx_post_utc": ctx_post_utc,
            "ai_posts_utc": ai_posts_utc,
            "origin_authors": origin_authors,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"[Pass 1] Done in {time.time() - t_p1:.1f}s | "
        f"RS total={int(sub_monthly['total_posts'].sum()):,}, "
        f"ctx={len(ctx_post_utc):,}, ai_posts={len(ai_posts_df):,}, "
        f"3_14={len(df_314):,}, gpu={len(gpu_df):,}, origin_authors={len(origin_authors):,}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # PASS 2: Comments
    # ------------------------------------------------------------------
    t_p2 = time.time()
    print(f"[Pass 2] Processing {len(rc_files)} RC_*.csv files with {MAX_WORKERS} workers...", flush=True)

    com_monthly_list: list[pd.DataFrame] = []
    echo_parts: list[pd.DataFrame] = []
    mig_parts: list[pd.DataFrame] = list(sub_mig_dest_parts)

    global_first_all: dict[str, tuple[float, str, bool]] = {}
    global_first_clean: dict[str, tuple[float, str]] = {}
    automod_total = 0
    automod_false_home = 0
    automod_false_use = 0

    with ProcessPoolExecutor(
        max_workers=MAX_WORKERS,
        initializer=_init_rc_worker,
        initargs=(str(shared_pkl),),
    ) as ex:
        futs = {ex.submit(process_rc_file, f): f for f in rc_files}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if len(res["com_monthly"]) > 0:
                com_monthly_list.append(res["com_monthly"])
            if len(res["echo_df"]) > 0:
                echo_parts.append(res["echo_df"])
            if len(res["mig_df"]) > 0:
                mig_parts.append(res["mig_df"])
            if len(res["auth_wave_df"]) > 0:
                if res["wave"] == 1:
                    wave1_auth_parts.append(res["auth_wave_df"])
                else:
                    wave2_auth_parts.append(res["auth_wave_df"])
            if len(res["net_df"]) > 0:
                net_parts.append(res["net_df"])

            automod_total += res["automod_total"]
            automod_false_home += res["automod_false_home"]
            automod_false_use += res["automod_false_use"]

            for lid, tup in res["first_all"].items():
                prev = global_first_all.get(lid)
                if prev is None or tup[0] < prev[0]:
                    global_first_all[lid] = tup
            for lid, tup in res["first_clean"].items():
                prev_c = global_first_clean.get(lid)
                if prev_c is None or tup[0] < prev_c[0]:
                    global_first_clean[lid] = tup

            print(f"  [Pass 2] ({i}/{len(rc_files)}) finished {res['month']}", flush=True)

    if shared_pkl.exists():
        shared_pkl.unlink()

    print(f"[Pass 2] Workers finished in {time.time() - t_p2:.1f}s. Finalizing tables...", flush=True)

    # ------------------------------------------------------------------
    # Save com_monthly.parquet
    # ------------------------------------------------------------------
    com_monthly = (
        pd.concat(com_monthly_list, ignore_index=True)
        .groupby(["month", "community", "subreddit"], as_index=False)
        .sum(numeric_only=True)
        .sort_values(["month", "community", "subreddit"])
        .reset_index(drop=True)
    )
    scale = (com_monthly["clean_comments"] / com_monthly["sample_clean_comments"].replace(0, np.nan)).fillna(10.0)
    com_monthly["scale_factor"] = scale
    for col in [c for c in com_monthly.columns if c.startswith("sample_") and c != "sample_clean_comments"]:
        est_col = col.replace("sample_", "")
        com_monthly[est_col] = (com_monthly[col] * scale).round(1)
    com_monthly.to_parquet(CACHE_V2_DIR / "com_monthly.parquet", index=False)

    # ------------------------------------------------------------------
    # Save thread_echo.parquet
    # ------------------------------------------------------------------
    if echo_parts:
        echo_agg = pd.concat(echo_parts, ignore_index=True).groupby("link_id", as_index=False).sum()
    else:
        echo_agg = pd.DataFrame(columns=["link_id"])

    echo_cols_base = [
        "id", "link_id", "month", "subreddit", "community", "is_ai_core",
        "econ", "social", "home", "exist", "anyfear", "hope", "skeptic", "use", "sample_weight",
        "score", "num_comments",
    ]
    thread_echo = ai_posts_df[echo_cols_base].merge(echo_agg, on="link_id", how="left")
    fill_zero_cols = [c for c in thread_echo.columns if c not in echo_cols_base]
    for c in fill_zero_cols:
        thread_echo[c] = thread_echo[c].fillna(0).astype(np.int64)
    thread_echo.to_parquet(CACHE_V2_DIR / "thread_echo.parquet", index=False)

    # ------------------------------------------------------------------
    # Save bot_forensics.parquet
    # ------------------------------------------------------------------
    bf_rows: list[dict[str, Any]] = []

    # 1) Top 15 first responders (All vs Clean/Bots removed)
    cnt_all = Counter(v[1] for v in global_first_all.values())
    cnt_clean = Counter(v[1] for v in global_first_clean.values())
    tot_all_first = max(len(global_first_all), 1)
    tot_clean_first = max(len(global_first_clean), 1)
    bot_first_count = sum(1 for v in global_first_all.values() if v[2])

    for rank, (auth_name, cnt) in enumerate(cnt_all.most_common(15), 1):
        bf_rows.append({
            "section": "first_responder_top15_all",
            "rank": rank,
            "label": auth_name,
            "count_all": cnt,
            "count_no_bot": cnt_clean.get(auth_name, 0),
            "pct_all": 100.0 * cnt / tot_all_first,
            "pct_no_bot": 100.0 * cnt_clean.get(auth_name, 0) / tot_clean_first,
        })
    for rank, (auth_name, cnt) in enumerate(cnt_clean.most_common(15), 1):
        bf_rows.append({
            "section": "first_responder_top15_no_bot",
            "rank": rank,
            "label": auth_name,
            "count_all": cnt_all.get(auth_name, 0),
            "count_no_bot": cnt,
            "pct_all": 100.0 * cnt_all.get(auth_name, 0) / tot_all_first,
            "pct_no_bot": 100.0 * cnt / tot_clean_first,
        })

    # 2) Latency histogram (delta_minutes) All vs Bots removed
    deltas_all = np.array(
        [(v[0] - ctx_post_utc[lid]) / 60.0 for lid, v in global_first_all.items()],
        dtype=np.float64,
    )
    deltas_clean = np.array(
        [(v[0] - ctx_post_utc[lid]) / 60.0 for lid, v in global_first_clean.items()],
        dtype=np.float64,
    )
    bins = [0.0, 0.5, 1.0, 2.0, 5.0, 15.0, 60.0, 360.0, 1440.0, float("inf")]
    bin_labels = ["<0.5m", "0.5-1m", "1-2m", "2-5m", "5-15m", "15-60m", "1-6h", "6-24h", ">24h"]
    hist_all, _ = np.histogram(deltas_all, bins=bins)
    hist_clean, _ = np.histogram(deltas_clean, bins=bins)
    for idx_b, blab in enumerate(bin_labels):
        bf_rows.append({
            "section": "latency_hist",
            "rank": idx_b + 1,
            "label": blab,
            "count_all": int(hist_all[idx_b]),
            "count_no_bot": int(hist_clean[idx_b]),
            "pct_all": 100.0 * int(hist_all[idx_b]) / max(len(deltas_all), 1),
            "pct_no_bot": 100.0 * int(hist_clean[idx_b]) / max(len(deltas_clean), 1),
            "bin_left": float(bins[idx_b]),
            "bin_right": float(bins[idx_b + 1]) if np.isfinite(bins[idx_b + 1]) else 100000.0,
            "bin_mid": np.nan,
        })

    # 50-bin log-latency step histogram from real per-comment latencies (0.005 to 10,000 minutes)
    log_edges = np.geomspace(0.005, 10000.0, 51)
    d_all_clip = np.clip(deltas_all, 0.005, 9999.99)
    d_cln_clip = np.clip(deltas_clean, 0.005, 9999.99)
    h50_all, _ = np.histogram(d_all_clip, bins=log_edges)
    h50_cln, _ = np.histogram(d_cln_clip, bins=log_edges)
    for b_i in range(50):
        bl, br = float(log_edges[b_i]), float(log_edges[b_i + 1])
        bf_rows.append({
            "section": "latency_log50",
            "rank": b_i + 1,
            "label": f"{bl:.4g}-{br:.4g}m",
            "count_all": float(h50_all[b_i]),
            "count_no_bot": float(h50_cln[b_i]),
            "pct_all": 100.0 * int(h50_all[b_i]) / max(len(deltas_all), 1),
            "pct_no_bot": 100.0 * int(h50_cln[b_i]) / max(len(deltas_clean), 1),
            "bin_left": bl,
            "bin_right": br,
            "bin_mid": float(np.sqrt(bl * br)),
        })

    # Latency percentiles summary
    for pct_name, pct_val in [("median_min", 50), ("p10_min", 10), ("p25_min", 25), ("p75_min", 75), ("p90_min", 90)]:
        bf_rows.append({
            "section": "latency_summary",
            "rank": pct_val,
            "label": pct_name,
            "count_all": float(np.percentile(deltas_all, pct_val)) if len(deltas_all) else 0.0,
            "count_no_bot": float(np.percentile(deltas_clean, pct_val)) if len(deltas_clean) else 0.0,
            "pct_all": float(len(deltas_all)),
            "pct_no_bot": float(len(deltas_clean)),
        })

    # 3) AutoModerator false triggers
    bf_rows.extend([
        {
            "section": "automod_false_triggers",
            "rank": 1,
            "label": "automod_total_comments",
            "count_all": automod_total,
            "count_no_bot": 0,
            "pct_all": 100.0,
            "pct_no_bot": 0.0,
        },
        {
            "section": "automod_false_triggers",
            "rank": 2,
            "label": "automod_false_home_parent_or_child",
            "count_all": automod_false_home,
            "count_no_bot": 0,
            "pct_all": 100.0 * automod_false_home / max(automod_total, 1),
            "pct_no_bot": 0.0,
        },
        {
            "section": "automod_false_triggers",
            "rank": 3,
            "label": "automod_false_use_prompt",
            "count_all": automod_false_use,
            "count_no_bot": 0,
            "pct_all": 100.0 * automod_false_use / max(automod_total, 1),
            "pct_no_bot": 0.0,
        },
        {
            "section": "automod_false_triggers",
            "rank": 4,
            "label": "ctx_threads_first_responder_is_bot",
            "count_all": bot_first_count,
            "count_no_bot": tot_all_first - bot_first_count,
            "pct_all": 100.0 * bot_first_count / tot_all_first,
            "pct_no_bot": 100.0 * (tot_all_first - bot_first_count) / tot_all_first,
        },
    ])
    pd.DataFrame(bf_rows).to_parquet(CACHE_V2_DIR / "bot_forensics.parquet", index=False)

    # ------------------------------------------------------------------
    # Save author_longitudinal.parquet
    # ------------------------------------------------------------------
    w1_df = (
        pd.concat(wave1_auth_parts, ignore_index=True).groupby("author", as_index=False).sum()
        if wave1_auth_parts
        else pd.DataFrame(columns=["author", "n_total", "n_ctx", "n_fear", "n_skeptic", "n_use_hope", "n_general"])
    )
    w2_df = (
        pd.concat(wave2_auth_parts, ignore_index=True).groupby("author", as_index=False).sum()
        if wave2_auth_parts
        else pd.DataFrame(columns=["author", "n_total", "n_ctx", "n_fear", "n_skeptic", "n_use_hope", "n_general"])
    )
    w1_df = w1_df.rename(columns={
        "n_total": "w1_total", "n_ctx": "w1_ctx", "n_fear": "w1_fear",
        "n_skeptic": "w1_skeptic", "n_use_hope": "w1_use_hope", "n_general": "w1_general",
    })
    w2_df = w2_df.rename(columns={
        "n_total": "w2_total", "n_ctx": "w2_ctx", "n_fear": "w2_fear",
        "n_skeptic": "w2_skeptic", "n_use_hope": "w2_use_hope", "n_general": "w2_general",
    })
    author_long = w1_df.merge(w2_df, on="author", how="inner")
    author_long["w1_dominant_stance"] = _assign_dominant_stance(author_long, "w1")
    author_long["w2_dominant_stance"] = _assign_dominant_stance(author_long, "w2")
    author_long["stance_transition"] = (
        author_long["w1_dominant_stance"] + " -> " + author_long["w2_dominant_stance"]
    )
    author_long.to_parquet(CACHE_V2_DIR / "author_longitudinal.parquet", index=False)

    # ------------------------------------------------------------------
    # Save author_migration.parquet
    # ------------------------------------------------------------------
    if mig_parts and len(origin_df) > 0:
        mig_all = pd.concat(mig_parts, ignore_index=True)
        mig_joined = mig_all.merge(origin_df, on="author", how="inner")
        mig_joined = mig_joined[mig_joined["created_utc"] > mig_joined["first_fear_utc"]].copy()
        mig_joined["days_to_migration"] = (
            (mig_joined["created_utc"] - mig_joined["first_fear_utc"]) / 86400.0
        )
        author_migration = (
            mig_joined.sort_values("created_utc")
            .groupby(
                ["author", "origin_subreddit", "origin_community", "first_fear_utc",
                 "first_fear_month", "econ", "social", "home", "exist",
                 "dest_category", "dest_subreddit"],
                as_index=False,
            )
            .agg(
                first_dest_utc=("created_utc", "min"),
                days_to_migration=("days_to_migration", "min"),
                dest_activity_count=("created_utc", "count"),
            )
        )
    else:
        author_migration = pd.DataFrame(columns=[
            "author", "origin_subreddit", "origin_community", "first_fear_utc",
            "first_fear_month", "econ", "social", "home", "exist",
            "dest_category", "dest_subreddit", "first_dest_utc",
            "days_to_migration", "dest_activity_count",
        ])
    author_migration.to_parquet(CACHE_V2_DIR / "author_migration.parquet", index=False)

    # ------------------------------------------------------------------
    # Save author_network.parquet
    # ------------------------------------------------------------------
    net_all = (
        pd.concat(net_parts, ignore_index=True)
        .groupby(["author", "subreddit"], as_index=False)
        .sum()
    )
    # Active authors overall >= 5
    auth_tot = net_all.groupby("author")["cnt"].transform("sum")
    net_ge5_overall = net_all[auth_tot >= 5]
    net_ge5_sub = net_all[net_all["cnt"] >= 5]

    subs_list = sorted(net_all["subreddit"].unique())
    sub_to_idx = {s: i for i, s in enumerate(subs_list)}
    n_subs = len(subs_list)

    def _cooc_matrix(df_sub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
        if len(df_sub) == 0:
            return np.zeros((n_subs, n_subs), dtype=np.int64), np.zeros(n_subs, dtype=np.int64), 0
        auth_codes, _ = pd.factorize(df_sub["author"])
        sub_codes = df_sub["subreddit"].map(sub_to_idx).to_numpy()
        n_a = int(auth_codes.max()) + 1
        mat = np.zeros((n_a, n_subs), dtype=np.int8)
        mat[auth_codes, sub_codes] = 1
        cooc = (mat.T.astype(np.int64) @ mat.astype(np.int64))
        diag = np.diag(cooc).copy()
        return cooc, diag, n_a

    cooc_both, diag_both, total_a_both = _cooc_matrix(net_ge5_sub)
    cooc_ov, diag_ov, total_a_ov = _cooc_matrix(net_ge5_overall)

    net_rows = []
    for i in range(n_subs):
        for j in range(i + 1, n_subs):
            sa, sb = subs_list[i], subs_list[j]
            sh_both = int(cooc_both[i, j])
            sh_ov = int(cooc_ov[i, j])
            if sh_both == 0 and sh_ov == 0:
                continue
            aa, ab = int(diag_both[i]), int(diag_both[j])
            union_both = aa + ab - sh_both
            jacc = sh_both / union_both if union_both > 0 else 0.0
            pmi = (
                float(np.log2((sh_both * total_a_both) / (aa * ab)))
                if sh_both > 0 and aa > 0 and ab > 0 and total_a_both > 0
                else 0.0
            )
            net_rows.append({
                "subreddit_a": sa,
                "community_a": SUB_TO_COMMUNITY.get(sa.lower(), "Other"),
                "subreddit_b": sb,
                "community_b": SUB_TO_COMMUNITY.get(sb.lower(), "Other"),
                "active_authors_a_ge5": aa,
                "active_authors_b_ge5": ab,
                "shared_active_both_ge5": sh_both,
                "shared_overall_ge5": sh_ov,
                "jaccard_both_ge5": jacc,
                "pmi_both_ge5": pmi,
            })
    pd.DataFrame(net_rows).sort_values("shared_active_both_ge5", ascending=False).reset_index(drop=True).to_parquet(
        CACHE_V2_DIR / "author_network.parquet", index=False
    )

    # ------------------------------------------------------------------
    # Save corpus_stats.json
    # ------------------------------------------------------------------
    stats = {
        "runtime_sec": round(time.time() - t_start, 2),
        "rs_files": len(rs_files),
        "rc_files": len(rc_files),
        "submissions_total": int(sub_monthly["total_posts"].sum()),
        "submissions_raw_ai": int(sub_monthly["raw_ai"].sum()),
        "submissions_homonym_filtered": int(sub_monthly["homonym_filtered"].sum()),
        "submissions_homonym_breakdown": {
            "adobe": int(sub_monthly["hom_adobe"].sum()),
            "pronoun": int(sub_monthly["hom_pronoun"].sum()),
            "llm_law": int(sub_monthly["hom_llm"].sum()),
            "claude": int(sub_monthly["hom_claude"].sum()),
            "gemini": int(sub_monthly["hom_gemini"].sum()),
            "bard": int(sub_monthly["hom_bard"].sum()),
        },
        "submissions_ai_exp": int(sub_monthly["ai_exp"].sum()),
        "submissions_ctx": int(sub_monthly["ctx"].sum()),
        "submissions_anyfear": int(sub_monthly["anyfear"].sum()),
        "submissions_econ": int(sub_monthly["econ"].sum()),
        "submissions_social": int(sub_monthly["social"].sum()),
        "submissions_home": int(sub_monthly["home"].sum()),
        "submissions_exist": int(sub_monthly["exist"].sum()),
        "submissions_econ_raw": int(sub_monthly["econ_raw"].sum()),
        "submissions_social_raw": int(sub_monthly["social_raw"].sum()),
        "submissions_home_raw": int(sub_monthly["home_raw"].sum()),
        "submissions_exist_raw": int(sub_monthly["exist_raw"].sum()),
        "submissions_hope": int(sub_monthly["hope"].sum()),
        "submissions_hope_raw": int(sub_monthly["hope_raw"].sum()),
        "submissions_skeptic": int(sub_monthly["skeptic"].sum()),
        "submissions_use": int(sub_monthly["use"].sum()),
        "submissions_locus_personal": int(sub_monthly["locus_personal"].sum()),
        "submissions_locus_abstract": int(sub_monthly["locus_abstract"].sum()),
        "comments_total": int(com_monthly["total_comments"].sum()),
        "comments_bot": int(com_monthly["bot_comments"].sum()),
        "comments_deleted": int(com_monthly["deleted_comments"].sum()),
        "comments_clean": int(com_monthly["clean_comments"].sum()),
        "comments_est_ai_exp": float(com_monthly["ai_exp"].sum()),
        "comments_est_anyfear": float(com_monthly["anyfear"].sum()),
        "automod_total": automod_total,
        "automod_false_home": automod_false_home,
        "automod_false_use": automod_false_use,
        "ctx_threads_with_first_all": len(global_first_all),
        "ctx_threads_with_first_clean": len(global_first_clean),
        "bot_first_responder_threads": bot_first_count,
        "ai_posts_rows": len(ai_posts_df),
        "thread_echo_rows": len(thread_echo),
        "author_longitudinal_both_waves": len(author_long),
        "author_migration_rows": len(author_migration),
        "author_migration_unique_authors": int(author_migration["author"].nunique()) if len(author_migration) else 0,
        "author_network_edges": len(net_rows),
        "export_3_14_rows": len(df_314),
        "export_gpu_candidates_rows": len(gpu_df),
        "documented_zero_subreddits": [r["subreddit"] for r in zero_rows],
    }
    with open(CACHE_V2_DIR / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats, indent=2), flush=True)
    print(f"ALL DONE in {time.time() - t_start:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
