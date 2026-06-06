"""
stage3_extract.py  (DeepSeek text extraction, two-pass)

Text-only extraction with DeepSeek's chat-completions API. (No image /
vision step is used; everything operates on the article/PDF text already
gathered in stages 2 and 2b.)

Pass A: Strict prompt for narrative press releases. Rejects vague,
        biographical claims. Good for newswire-style content.

Pass B: Table-mode prompt for structured documents (brokerage PDFs
        with explicit "First Team", "Second Team", "Third Team",
        "Runners-Up" section headers). Trusts document structure.

Pass C: Roster-mode prompt for "category leader" / voter-guide documents
        that list (analyst, sector) pairs but assign NO explicit rank
        (e.g. Morgan Stanley's "2025 All-America Extel Poll" category-leads
        sheet). These are the firm's *fielded / promoted* analysts, NOT
        confirmed winners, so every entry is tagged record_type so Stage 4
        keeps them OUT of the verified analyst_level table and in a separate
        roster_candidates table. doc_kind distinguishes a pre-poll voting
        solicitation ("please give us 5-star votes") from a results roster.

Documents that match the "looks tabular" detector run passes A+B.
Documents that match the "looks like roster" detector run pass C.
Outputs are merged into the same jsonl. Stage 4 dedupes + routes by type.
"""

import json
import time
import pandas as pd
from pathlib import Path
from openai import OpenAI

from config import (
    DEEPSEEK_API_KEY, SEARCH_CANDIDATES, OCR_RAW_FILE,
    DEEPSEEK_SLEEP, MAX_DEEPSEEK_CALLS,
)
from utils import (
    init_cache, cache_key, cache_get, cache_put,
    log_cost, call_count, jsonl_append, jsonl_read,
)


def deepseek_client():
    return OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")


# ============================================================
# PASS A: strict narrative prompt
# ============================================================
STRICT_PROMPT = """You extract Extel / Institutional Investor "All-America Research Team" sell-side analyst rankings from press releases and news articles.

GOLDEN RULE: Be conservative. It is far better to skip an entry than to invent one. If you cannot point to the literal text in the article that confirms ALL of (year, brokerage, analyst, sector, rank) for an entry, DO NOT emit the entry.

Return JSON only:

{
  "is_relevant": true | false,
  "survey_year": <int> | null,
  "entries": [
    {
      "entry_type": "analyst" | "team" | "firm_leaderboard",
      "year":      <int> | null,
      "brokerage": "<canonical brokerage name>" | null,
      "analyst":   "<full name>" | null,
      "sector_category": "<exact sector text from article>" | null,
      "rank":      "1" | "2" | "3" | "4" | "Runner-up" | "<positions count int>" | null,
      "evidence_excerpt": "<verbatim phrase from article, < 200 chars>"
    }
  ]
}

RELEVANT means: Extel / II All-America Research Team (sell-side analyst, US).
NOT RELEVANT: Europe / Asia / Global / Latam / Japan / Executive Team / Sales Team surveys.

ANTI-HALLUCINATION RULES:
(a) Year must appear close to the rank statement. No year nearby = skip.
(b) Sector must be copied verbatim from the article.
(c) Rank must be stated for THAT specific sector in the article.
(d) entry_type="analyst" requires a named individual.
(e) entry_type="firm_leaderboard" ONLY for an explicit COUNT of total ranked
    positions a firm earned, e.g. "JPMorgan earned 49 total positions" or
    "BofA had 43 ranked spots" (rank = that integer count). Do NOT emit a
    firm_leaderboard entry from a phrase like "ranked No. 1" or "named the
    top firm" - that is an ordinal placement, not a positions count. If no
    explicit positions/spots count is stated, do NOT emit firm_leaderboard.
(f) evidence_excerpt must be a verbatim copy supporting the entry.

EXAMPLES that you should NOT emit:
- "Mr. X has been ranked No. 1 on 24 occasions" -> no year/sector specified, skip.
- "Ranked in biotech, pharma and specialty pharma sectors" -> no rank per sector, skip.
- "Evercore ISI ranked No. 1 firm" -> ordinal placement, NOT a positions count; do not emit firm_leaderboard.

EXAMPLE that you SHOULD emit:
- "Chris McGratty is ranked No. 2 Midcap Banks Analyst" + article context "2024 Extel All-America"
  -> entry_type=analyst, year=2024, analyst="Chris McGratty", sector="Midcap Banks", rank="2"
- "J.P. Morgan led with 49 total ranked positions in 2025"
  -> entry_type=firm_leaderboard, year=2025, brokerage="JPMorgan", rank="49"

Output VALID JSON only. No commentary."""


# ============================================================
# PASS B: table-mode prompt for structured docs
# ============================================================
TABLE_PROMPT = """You are parsing a structured Extel / Institutional Investor "All-America Research Team" ranking document, typically a brokerage's own press release PDF.

The document is divided into sections by RANK header:
- "First Team"   -> rank = "1"
- "Second Team"  -> rank = "2"
- "Third Team"   -> rank = "3"
- "Runners-Up" / "Runner-Up" / "Runners Up"  -> rank = "Runner-up"

Each section header is followed by a list of (analyst_name, sector) pairs.
An analyst may appear in MULTIPLE sectors -> emit each as separate entry.
An analyst may appear in MULTIPLE sections (different ranks for different sectors) -> emit each as separate entry.

The document title or first paragraph identifies:
- year:      e.g. "2025"
- brokerage: e.g. "Evercore ISI"

The list format may look like:
    First Team
    Analyst        Sector
    Amit Daryanani IT Hardware & Electronics Manufacturing Services
    David Motemaden Insurance Nonlife
    ...

OR inline:
    First Team Analyst Sector Amit Daryanani IT Hardware... David Motemaden Insurance Nonlife...

You must parse out each (analyst, sector) pair under each section.

Return JSON only:

{
  "is_relevant": true | false,
  "year":      <int>,
  "brokerage": "<canonical brokerage name>",
  "entries": [
    {"analyst": "Amit Daryanani", "sector": "IT Hardware & Electronics Manufacturing Services", "rank": "1"},
    {"analyst": "David Motemaden", "sector": "Insurance Nonlife", "rank": "1"},
    {"analyst": "Glenn Schorr", "sector": "Brokers, Asset Managers & Exchanges", "rank": "3"},
    {"analyst": "Glenn Schorr", "sector": "Banks Largecap", "rank": "Runner-up"},
    ...
  ]
}

RULES:
- Only set is_relevant=true if the document is clearly about Extel/II All-America RESEARCH Team (sell-side analyst, US).
  Reject Europe/Asia/Executive Team docs.
- Be exhaustive. Emit one entry per (analyst, sector) appearance under a section header.
- Maintain the section's rank. When you cross a new section header, change rank.
- If document lists pre-vote "support us" candidates (no rank assigned, just the list of MS analysts to vote for), set is_relevant=false. These are not actual rankings.

Output VALID JSON only. No commentary."""


# ============================================================
# PASS C: roster mode (analyst+sector lists with NO explicit rank)
# ============================================================
ROSTER_PROMPT = """You are parsing a brokerage document that lists its equity research analysts and the sectors they cover for the Extel / Institutional Investor "All-America Research Team" survey. These documents list (analyst, sector) pairs but usually DO NOT assign an explicit rank (#1/#2/etc.) to each analyst.

Two common kinds:
- "vote_solicitation": a PRE-POLL document asking voters to support the firm's analysts (phrases like "please consider giving 5-star votes", "request your ballot", "vote for our analysts", "support us"). The analysts listed are the firm's CANDIDATES, NOT confirmed winners.
- "results_roster": a POST-RESULTS list of the firm's ranked analysts but where the rank/team is not stated per analyst.

Typical format is "Analyst Name <bullet> Sector1 <bullet> Sector2" grouped under macro group headers like BASIC MATERIALS, CONSUMER, ENERGY, FINANCIAL INSTITUTIONS, HEALTHCARE, TECHNOLOGY MEDIA & TELECOMMUNICATIONS, MACRO, THEMATIC RESEARCH. An analyst may cover MULTIPLE sectors -> emit each (analyst, sector) as a SEPARATE entry.

The document title / first lines identify:
- year:      e.g. "2025"
- brokerage: e.g. "Morgan Stanley"

Return JSON only:

{
  "is_relevant": true | false,
  "doc_kind": "vote_solicitation" | "results_roster",
  "year":      <int>,
  "brokerage": "<canonical brokerage name>",
  "entries": [
    {"analyst": "Betsy Graseck", "sector": "Banks Largecap"},
    {"analyst": "Adam Jonas", "sector": "Autos & Auto Parts"},
    {"analyst": "Adam Jonas", "sector": "Thematic Research"},
    ...
  ]
}

RULES:
- is_relevant=true ONLY for the US "All-America" Extel/II survey. Reject Asia / Japan / Europe / Global / Latin America / Canada / Executive Team / Sales / Corporate Access documents (set is_relevant=false, entries=[]).
- Be exhaustive: one entry per (analyst, sector) pair. Sectors are the short phrases after each bullet; do NOT merge two sectors into one string.
- Copy analyst names and sector text verbatim. Do NOT invent a rank — there is no rank field here.
- The macro group headers (e.g. "ENERGY", "HEALTHCARE") are NOT sectors; the sectors are the per-analyst bullet items.
- If the document is actually a ranked results announcement with explicit #1/#2/First Team/Second Team labels, set is_relevant=false here (it is handled by another pass), entries=[].

Output VALID JSON only. No commentary."""


# ============================================================
# Helpers
# ============================================================
def looks_tabular(text):
    """Detect documents with explicit team-rank section headers."""
    if not text:
        return False
    low = text.lower()
    markers = ["first team", "second team", "third team",
               "runners-up", "runner-up", "runners up"]
    hits = sum(1 for m in markers if m in low)
    return hits >= 2


def looks_like_roster(text):
    """Detect 'analyst + sector' roster / voter-guide documents that list
    many (analyst, sector) pairs WITHOUT explicit team-rank headers.

    Must mention the All-America survey AND contain many bullet-separated
    name/sector pairs (the '•' or '·' layout MS-style sheets use), OR carry
    voter-solicitation language. We require it to NOT already look tabular
    (those go through Pass B)."""
    if not text:
        return False
    low = text.lower()
    if looks_tabular(text):
        return False
    mentions_aa = ("all-america" in low or "all america" in low)
    if not mentions_aa:
        return False
    bullets = text.count("•") + text.count("·")
    solicitation = any(p in low for p in [
        "5-star", "5 star", "five-star", "request your ballot",
        "vote for", "your support in the", "consider giving",
        "support us", "category leads", "category leaders",
    ])
    # Many bullet pairs => roster layout; or explicit solicitation language.
    return bullets >= 8 or solicitation


def detect_doc_kind(text):
    """vote_solicitation if the doc is a pre-poll 'please vote for us' sheet,
    else results_roster."""
    low = (text or "").lower()
    if any(p in low for p in [
        "5-star", "5 star", "five-star", "request your ballot",
        "consider giving", "vote for our", "support in the 2",
        "poll opening", "voting begins", "request a vote",
    ]):
        return "vote_solicitation"
    return "results_roster"


def call_deepseek(prompt, text, conn, version_tag):
    if not text or len(text) < 200:
        return {"is_relevant": False, "entries": []}

    ck = cache_key(version_tag, text[:8000])
    cached = cache_get(conn, ck)
    if cached is not None:
        return cached

    if call_count(conn, "deepseek") >= MAX_DEEPSEEK_CALLS:
        return {"_skipped": "budget_cap"}

    client = deepseek_client()
    try:
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text[:18000]},
            ],
            temperature=0.0,
            max_tokens=4000,
            response_format={"type": "json_object"},
        )
    except Exception as e:
        print(f"  [deepseek error] {e}")
        return {"_error": str(e)}

    raw = resp.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"_parse_error": True, "raw": raw[:500]}

    log_cost(conn, "deepseek", "extract_entries", 1, 0.003)
    cache_put(conn, ck, parsed)
    time.sleep(DEEPSEEK_SLEEP)
    return parsed


def normalize_strict_entries(parsed, fallback_year, fallback_broker):
    """Strict-pass already returns entries in the right shape."""
    if not isinstance(parsed, dict):
        return []
    if not parsed.get("is_relevant"):
        return []
    return parsed.get("entries", []) or []


def normalize_table_entries(parsed, fallback_year, fallback_broker):
    """Table-pass returns {analyst, sector, rank}. We expand to full schema."""
    if not isinstance(parsed, dict):
        return []
    if not parsed.get("is_relevant"):
        return []
    year     = parsed.get("year") or fallback_year
    broker   = parsed.get("brokerage") or fallback_broker
    entries  = parsed.get("entries", []) or []
    expanded = []
    for e in entries:
        analyst = e.get("analyst") or ""
        sector  = e.get("sector") or e.get("sector_category") or ""
        rank    = e.get("rank")
        if not analyst or not sector or not rank:
            continue
        expanded.append({
            "entry_type":       "analyst",
            "year":             year,
            "brokerage":        broker,
            "analyst":          analyst,
            "sector_category":  sector,
            "rank":             rank,
            "evidence_excerpt": f"From table section: {analyst} listed under "
                                f"rank {rank} for {sector} in {broker} {year} "
                                f"All-America Research document.",
        })
    return expanded


def normalize_roster_entries(parsed, fallback_year, fallback_broker):
    """Pass-C roster entries: (analyst, sector) with NO rank. Tag entry_type
    'roster_analyst' + doc_kind so Stage 4 keeps them separate from the
    verified ranked table."""
    if not isinstance(parsed, dict):
        return []
    if not parsed.get("is_relevant"):
        return []
    year     = parsed.get("year") or fallback_year
    broker   = parsed.get("brokerage") or fallback_broker
    doc_kind = parsed.get("doc_kind") or "results_roster"
    entries  = parsed.get("entries", []) or []
    expanded = []
    for e in entries:
        analyst = (e.get("analyst") or "").strip()
        sector  = (e.get("sector") or e.get("sector_category") or "").strip()
        if not analyst or not sector:
            continue
        expanded.append({
            "entry_type":       "roster_analyst",
            "doc_kind":         doc_kind,
            "year":             year,
            "brokerage":        broker,
            "analyst":          analyst,
            "sector_category":  sector,
            "rank":             None,
            "rank_status":      "unspecified",
            "evidence_excerpt": f"Roster ({doc_kind}): {analyst} listed for "
                                f"{sector} in {broker} {year} All-America "
                                f"document. NOT a confirmed ranking.",
        })
    return expanded


# ============================================================
# Runner
# ============================================================
def run():
    conn = init_cache()
    if not Path(SEARCH_CANDIDATES).exists():
        print(f"Missing {SEARCH_CANDIDATES}. Run stage2 first.")
        return

    df = pd.read_csv(SEARCH_CANDIDATES)
    if "text" not in df.columns:
        print(f"{SEARCH_CANDIDATES} has no 'text' column.")
        return
    df = df[df["text"].astype(str).str.len() > 200].reset_index(drop=True)
    print(f"{len(df)} candidate articles to extract.")
    print(f"DeepSeek calls done: {call_count(conn,'deepseek')}")
    print(f"DeepSeek budget cap: {MAX_DEEPSEEK_CALLS}")

    done_urls = set()
    roster_seen_urls = set()   # URLs already evaluated by Pass C (new code)
    for rec in jsonl_read(OCR_RAW_FILE):
        u = rec.get("url")
        if not u:
            continue
        done_urls.add(u)
        if "roster_doc" in rec:        # record produced by Pass-C-aware code
            roster_seen_urls.add(u)
    print(f"Resuming: {len(done_urls)} URLs already extracted "
          f"({len(roster_seen_urls)} already roster-checked).")

    n_relevant = 0
    n_entries  = 0
    n_table    = 0
    n_roster   = 0
    n_roster_entries = 0
    n_processed = 0

    for i, row in df.iterrows():
        url = row["url"]
        text = str(row["text"])

        # Self-heal: a doc processed BEFORE Pass C existed, that now looks
        # like a roster, gets a roster-only top-up (strict/table already
        # recorded on its original line, so we don't re-run or duplicate
        # them). This lets a plain `--stage 2` re-run capture roster docs
        # without deleting ocr_raw_results.jsonl.
        if url in done_urls:
            if looks_like_roster(text) and url not in roster_seen_urls:
                if call_count(conn, "deepseek") >= MAX_DEEPSEEK_CALLS:
                    print(f"[stop] DeepSeek budget cap.")
                    break
                n_roster += 1
                doc_kind = detect_doc_kind(text)
                roster = call_deepseek(ROSTER_PROMPT, text, conn,
                                       version_tag="ds_roster_v1")
                roster_entries = normalize_roster_entries(
                    roster, row.get("search_year"),
                    row.get("search_broker", ""))
                n_roster_entries += len(roster_entries)
                roster_seen_urls.add(url)
                jsonl_append(OCR_RAW_FILE, {
                    "url":             url,
                    "search_year":     row.get("search_year"),
                    "search_broker":   row.get("search_broker"),
                    "search_sector":   row.get("search_sector"),
                    "domain":          row.get("domain"),
                    "title":           row.get("title", ""),
                    "is_relevant":     bool(roster_entries),
                    "tabular_doc":     False,
                    "roster_doc":      True,
                    "roster_doc_kind": doc_kind,
                    "supplement":      True,   # roster-only top-up record
                    "extracted":       roster_entries,
                    "raw_roster_entries": len(roster_entries),
                })
            continue

        if call_count(conn, "deepseek") >= MAX_DEEPSEEK_CALLS:
            print(f"[stop] DeepSeek budget cap.")
            break

        n_processed += 1

        # Pass A: strict
        strict = call_deepseek(STRICT_PROMPT, text, conn,
                               version_tag="ds_strict_v3")
        strict_entries = normalize_strict_entries(
            strict, row.get("search_year"), row.get("search_broker", ""))

        # Pass B: table mode (only if document looks tabular)
        table_entries = []
        is_table_doc = looks_tabular(text)
        if is_table_doc:
            n_table += 1
            table = call_deepseek(TABLE_PROMPT, text, conn,
                                  version_tag="ds_table_v1")
            table_entries = normalize_table_entries(
                table, row.get("search_year"), row.get("search_broker", ""))

        # Pass C: roster mode (analyst+sector lists with no explicit rank)
        roster_entries = []
        is_roster_doc = looks_like_roster(text)
        doc_kind = None
        if is_roster_doc:
            n_roster += 1
            doc_kind = detect_doc_kind(text)
            roster = call_deepseek(ROSTER_PROMPT, text, conn,
                                   version_tag="ds_roster_v1")
            roster_entries = normalize_roster_entries(
                roster, row.get("search_year"), row.get("search_broker", ""))
            n_roster_entries += len(roster_entries)

        combined = strict_entries + table_entries + roster_entries
        is_relevant = (bool(strict.get("is_relevant"))
                       or bool(table_entries) or bool(roster_entries))

        if is_relevant and (strict_entries or table_entries):
            n_relevant += 1
            n_entries += len(strict_entries) + len(table_entries)

        jsonl_append(OCR_RAW_FILE, {
            "url":             url,
            "search_year":     row.get("search_year"),
            "search_broker":   row.get("search_broker"),
            "search_sector":   row.get("search_sector"),
            "domain":          row.get("domain"),
            "title":           row.get("title", ""),
            "is_relevant":     is_relevant,
            "tabular_doc":     is_table_doc,
            "roster_doc":      is_roster_doc,
            "roster_doc_kind": doc_kind,
            "extracted":       combined,
            "raw_strict":      strict,
            "raw_table_entries":  len(table_entries),
            "raw_roster_entries": len(roster_entries),
        })

        if (i + 1) % 10 == 0:
            cost = call_count(conn, "deepseek") * 0.003
            print(f"  [{i+1}/{len(df)}] processed: {n_processed}, "
                  f"relevant: {n_relevant}, entries: {n_entries}, "
                  f"table-docs: {n_table}, roster-docs: {n_roster}, "
                  f"roster-entries: {n_roster_entries}, est cost: ${cost:.2f}")

    print(f"\nExtraction done.")
    print(f"  Newly processed:        {n_processed}")
    print(f"  Table documents:        {n_table}")
    print(f"  Roster documents:       {n_roster}")
    print(f"  Relevant (ranked) docs: {n_relevant}")
    print(f"  Ranked entries:         {n_entries}")
    print(f"  Roster entries:         {n_roster_entries}")
    print(f"Raw results -> {OCR_RAW_FILE}")


if __name__ == "__main__":
    run()
