"""
utils.py
Shared utilities: SQLite cache, HTTP session, text helpers, cost tracking.
"""

import re
import csv
import json
import time
import random
import sqlite3
import hashlib
from pathlib import Path
from urllib.parse import urlparse

import requests
import pandas as pd

from config import CACHE_DB, USER_AGENTS


# ============================================================
# SQLite cache: avoid re-running expensive queries
# ============================================================
def init_cache():
    conn = sqlite3.connect(CACHE_DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS api_cache (
            key      TEXT PRIMARY KEY,
            value    TEXT NOT NULL,
            created  REAL NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS api_costs (
            ts        REAL,
            provider  TEXT,
            endpoint  TEXT,
            n_calls   INTEGER,
            est_usd   REAL
        )
    """)
    conn.commit()
    return conn

def cache_key(*parts):
    raw = "||".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def cache_get(conn, key):
    row = conn.execute("SELECT value FROM api_cache WHERE key=?", (key,)).fetchone()
    if row is None:
        return None
    try:
        return json.loads(row[0])
    except Exception:
        return None

def cache_put(conn, key, value):
    conn.execute(
        "INSERT OR REPLACE INTO api_cache (key, value, created) VALUES (?,?,?)",
        (key, json.dumps(value, ensure_ascii=False), time.time())
    )
    conn.commit()

def log_cost(conn, provider, endpoint, n_calls, est_usd):
    conn.execute(
        "INSERT INTO api_costs (ts, provider, endpoint, n_calls, est_usd) VALUES (?,?,?,?,?)",
        (time.time(), provider, endpoint, n_calls, est_usd)
    )
    conn.commit()

def total_cost(conn, provider=None):
    if provider:
        row = conn.execute(
            "SELECT COALESCE(SUM(est_usd), 0) FROM api_costs WHERE provider=?",
            (provider,)
        ).fetchone()
    else:
        row = conn.execute("SELECT COALESCE(SUM(est_usd), 0) FROM api_costs").fetchone()
    return row[0]

def call_count(conn, provider, endpoint=None):
    if endpoint:
        row = conn.execute(
            "SELECT COALESCE(SUM(n_calls),0) FROM api_costs WHERE provider=? AND endpoint=?",
            (provider, endpoint)
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT COALESCE(SUM(n_calls),0) FROM api_costs WHERE provider=?",
            (provider,)
        ).fetchone()
    return row[0]


# ============================================================
# HTTP helpers
# ============================================================
def make_headers():
    return {
        "User-Agent": random.choice(USER_AGENTS),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

def safe_get(url, timeout=20, **kwargs):
    try:
        return requests.get(url, headers=make_headers(), timeout=timeout, **kwargs)
    except Exception as e:
        print(f"[GET error] {url[:80]} -> {e}")
        return None


# ============================================================
# Text helpers
# ============================================================
def clean_text(x):
    if x is None:
        return ""
    x = str(x).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return re.sub(r"\s+", " ", x).strip()

def normalize_domain(url):
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""

# Brokerage name normalization (collapse variants to canonical form)
BROKERAGE_ALIASES = {
    "j.p. morgan": "JPMorgan",
    "j.p.morgan": "JPMorgan",
    "jp morgan": "JPMorgan",
    "jpmorgan chase": "JPMorgan",
    "jpmorgan": "JPMorgan",
    "jpm": "JPMorgan",
    "bofa securities": "Bank of America",
    "bofa global research": "Bank of America",
    "bank of america securities": "Bank of America",
    "bank of america merrill lynch": "Bank of America",
    "merrill lynch": "Bank of America",
    "bofa": "Bank of America",
    "bank of america": "Bank of America",
    "morgan stanley": "Morgan Stanley",
    "goldman sachs": "Goldman Sachs",
    "goldman": "Goldman Sachs",
    "wells fargo securities": "Wells Fargo",
    "wells fargo": "Wells Fargo",
    "rbc capital markets": "RBC Capital Markets",
    "rbc": "RBC Capital Markets",
    "keefe bruyette & woods": "KBW",
    "keefe, bruyette & woods": "KBW",
    "keefe bruyette woods": "KBW",
    "kbw": "KBW",
    "evercore isi": "Evercore ISI",
    "evercore": "Evercore ISI",
    "piper sandler": "Piper Sandler",
    "piper sandler & co": "Piper Sandler",
    "td cowen": "TD Cowen",
    "cowen": "TD Cowen",
    "cowen & company": "TD Cowen",
    "citi": "Citi",
    "citigroup": "Citi",
    "citi research": "Citi",
    "deutsche bank": "Deutsche Bank",
    "sanford bernstein": "Bernstein",
    "sanford c. bernstein": "Bernstein",
    "bernstein": "Bernstein",
    "bernstein societe generale": "Bernstein",
    "bmo capital markets": "BMO Capital Markets",
    "bmo": "BMO Capital Markets",
    "keybanc capital markets": "KeyBanc",
    "keybanc": "KeyBanc",
    "leerink partners": "Leerink Partners",
    "leerink": "Leerink Partners",
    "svb leerink": "Leerink Partners",
    "jefferies": "Jefferies",
    "ubs": "UBS",
    "barclays": "Barclays",
    "stifel": "Stifel",
    "stifel nicolaus": "Stifel",
    "william blair": "William Blair",
    "baird": "Baird",
    "robert w. baird": "Baird",
    "truist": "Truist",
    "truist securities": "Truist",
    "raymond james": "Raymond James",
    "mizuho": "Mizuho",
    "mizuho securities": "Mizuho",
    "oppenheimer": "Oppenheimer",
    "needham": "Needham",
    "needham & company": "Needham",
    "wolfe research": "Wolfe Research",
    "guggenheim": "Guggenheim",
    "guggenheim securities": "Guggenheim",
    "cantor fitzgerald": "Cantor Fitzgerald",
    "cantor": "Cantor Fitzgerald",
    "scotiabank": "Scotiabank",
    "susquehanna": "Susquehanna",
    "susquehanna financial group": "Susquehanna",
    "sig": "Susquehanna",
    "macquarie": "Macquarie",
    "nomura": "Nomura",
    "daiwa": "Daiwa",
    "redburn atlantic": "Redburn Atlantic",
    "redburn": "Redburn Atlantic",
    "roth mkm": "Roth MKM",
    "roth capital": "Roth MKM",
    "roth capital partners": "Roth MKM",
    "wedbush": "Wedbush",
    "wedbush securities": "Wedbush",
    "benchmark company": "Benchmark Company",
    "the benchmark company": "Benchmark Company",
    "atlantic equities": "Atlantic Equities",
    "loop capital": "Loop Capital",
    "loop capital markets": "Loop Capital",
    "compass point": "Compass Point",
    "jmp securities": "JMP Securities",
    "northland capital": "Northland Capital",
    "northland capital markets": "Northland Capital",
    "hsbc": "HSBC",
    "berenberg": "Berenberg",
    # --- additional US-coverage firms ---
    "moffettnathanson": "MoffettNathanson",
    "moffett nathanson": "MoffettNathanson",
    "melius research": "Melius Research",
    "melius": "Melius Research",
    "new street research": "New Street Research",
    "new street": "New Street Research",
    "autonomous research": "Autonomous Research",
    "autonomous": "Autonomous Research",
    "exane bnp paribas": "Exane BNP Paribas",
    "bnp paribas exane": "Exane BNP Paribas",
    "exane": "Exane BNP Paribas",
    "bnp paribas": "BNP Paribas",
    "societe generale": "Societe Generale",
    "société générale": "Societe Generale",
    "socgen": "Societe Generale",
    "canaccord genuity": "Canaccord Genuity",
    "canaccord": "Canaccord Genuity",
    "b. riley": "B. Riley Securities",
    "b riley": "B. Riley Securities",
    "b. riley securities": "B. Riley Securities",
    "craig-hallum": "Craig-Hallum",
    "craig hallum": "Craig-Hallum",
    "stephens": "Stephens",
    "stephens inc": "Stephens",
    "telsey advisory group": "Telsey Advisory Group",
    "telsey": "Telsey Advisory Group",
    "gordon haskett": "Gordon Haskett",
    "seaport research partners": "Seaport Research Partners",
    "seaport global": "Seaport Research Partners",
    "d.a. davidson": "D.A. Davidson",
    "da davidson": "D.A. Davidson",
    "janney montgomery scott": "Janney Montgomery Scott",
    "janney": "Janney Montgomery Scott",
    "clsa": "CLSA",
    "citizens jmp": "JMP Securities",
    "arete research": "Arete Research",
    "arete": "Arete Research",
    "td securities": "TD Securities",
    "morningstar": "Morningstar",
    "cfra": "CFRA",
    "argus research": "Argus Research",
    "argus": "Argus Research",
}

def normalize_brokerage(name):
    if not name:
        return ""
    key = name.lower().strip().rstrip(",.").replace("  ", " ")
    return BROKERAGE_ALIASES.get(key, name.strip())


# ============================================================
# CSV / JSONL writers that survive Excel having the file open
# ============================================================
def safe_to_csv(df, path):
    try:
        df.to_csv(
            path, index=False, encoding="utf-8-sig",
            quoting=csv.QUOTE_ALL, escapechar="\\",
            doublequote=True, lineterminator="\n"
        )
    except PermissionError:
        ts = time.strftime("%Y%m%d_%H%M%S")
        alt = Path(path).with_name(Path(path).stem + f"_{ts}" + Path(path).suffix)
        print(f"[PermissionError] {path} is open in Excel. Saving as {alt}")
        df.to_csv(
            alt, index=False, encoding="utf-8-sig",
            quoting=csv.QUOTE_ALL, escapechar="\\",
            doublequote=True, lineterminator="\n"
        )

def jsonl_append(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def jsonl_read(path):
    if not Path(path).exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
