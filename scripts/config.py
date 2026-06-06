"""
config.py
Central configuration for the Extel All-America Research Team scraping pipeline.

Search:           Anthropic web_search tool (paid, ~$10/1k searches).
Text extraction:  DeepSeek (cheap, text-only chat completion).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Paths
# ============================================================
# Resolve the project root from this file's location (scripts/ -> project root)
# instead of a hard-coded absolute path, so renaming/moving the folder (e.g.
# "RAs" -> "ra") never splits outputs across two trees.
BASE_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = BASE_DIR / "extel_pipeline_output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DB = OUT_DIR / "cache.sqlite"

SEARCH_CANDIDATES  = OUT_DIR / "search_candidates.csv"
OCR_RAW_FILE       = OUT_DIR / "ocr_raw_results.jsonl"
ANALYST_LEVEL_FILE = OUT_DIR / "analyst_level_records.csv"
TEAM_LEVEL_FILE    = OUT_DIR / "team_level_records.csv"
MANUAL_REVIEW_FILE = OUT_DIR / "manual_review.csv"

# ============================================================
# API Keys
# ============================================================
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
DEEPSEEK_API_KEY  = os.getenv("DEEPSEEK_API_KEY")

def assert_keys():
    missing = []
    if not ANTHROPIC_API_KEY: missing.append("ANTHROPIC_API_KEY")
    if not DEEPSEEK_API_KEY:  missing.append("DEEPSEEK_API_KEY")
    if missing:
        raise RuntimeError(
            f"Missing env vars: {missing}. "
            f"Edit .env and fill in the keys."
        )

# ============================================================
# Pipeline settings
# ============================================================
# IMPORTANT: YEARS must be a LIST. e.g. [2025] or list(range(2015, 2026)).
# NEVER write YEARS = 2025.
# Override from the shell without editing code, e.g.:
#     PowerShell : $env:EXTEL_YEARS="2024"   ; python run_all.py
#     cmd.exe    : set EXTEL_YEARS=2024       &  python run_all.py
#     mac/linux  : EXTEL_YEARS=2024 python run_all.py
#     multiple   : $env:EXTEL_YEARS="2023,2024"
# Defaults to [2025] when the env var is unset.
_yenv = os.getenv("EXTEL_YEARS", "").replace(" ", "")
YEARS = [int(y) for y in _yenv.split(",") if y] or [2025]

BROKERAGES_SEED = [
    "JPMorgan", "J.P. Morgan", "Morgan Stanley", "Bank of America",
    "BofA Securities", "Goldman Sachs", "Wells Fargo",
    "Wells Fargo Securities", "RBC Capital Markets", "KBW",
    "Keefe Bruyette & Woods", "Piper Sandler", "Evercore ISI",
    "Evercore", "Jefferies", "UBS", "Barclays", "Citi", "Citigroup",
    "Deutsche Bank", "Bernstein", "Sanford Bernstein", "TD Cowen",
    "Cowen", "Stifel", "William Blair", "Baird", "Truist",
    "Raymond James", "Mizuho", "Oppenheimer", "KeyBanc", "Needham",
    "Wolfe Research", "Guggenheim", "Cantor Fitzgerald",
    "Leerink Partners", "BMO Capital Markets", "Scotiabank",
    "Susquehanna", "Macquarie", "Nomura", "Daiwa",
    "Redburn Atlantic", "Roth MKM", "Wedbush", "Benchmark Company",
    "Atlantic Equities", "Loop Capital", "Compass Point",
    "JMP Securities", "Northland Capital", "HSBC", "Berenberg",
    "ROTH Capital",
    # --- additional US-coverage firms (expand recall toward full team) ---
    "MoffettNathanson", "Melius Research", "New Street Research",
    "Autonomous Research", "Exane BNP Paribas", "BNP Paribas",
    "Societe Generale", "Canaccord Genuity", "B. Riley Securities",
    "Craig-Hallum", "Stephens", "Telsey Advisory Group", "Gordon Haskett",
    "Seaport Research Partners", "D.A. Davidson", "Janney Montgomery Scott",
    "CLSA", "Citizens JMP", "Arete Research", "TD Securities",
    "Morningstar", "CFRA", "Argus Research",
]

# Rate limits (seconds between calls)
ANTHROPIC_SLEEP     = 1.0
DEEPSEEK_SLEEP      = 0.3
ARTICLE_FETCH_SLEEP = 1.0

# Budget caps. Stages stop gracefully when hit.
MAX_DEEPSEEK_CALLS = 2000
MAX_SEARCH_QUERIES = 1500   # Anthropic web_search budget (raised from 1000 to
                            # leave room for legacy-brand backfill queries on
                            # 2024 and earlier years; ~769 used as of May 2026)

# Anthropic model for search dispatch (cheap haiku is plenty)
ANTHROPIC_SEARCH_MODEL = "claude-haiku-4-5"

USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
]
