"""
social_pipeline.py  —  Stage "S": social-media discovery + extraction.

Extends the existing Extel pipeline (which is almost entirely press-release /
newswire based) to harvest Extel / Institutional Investor "All-America Research
Team" rankings that ANALYSTS and FIRMS publish on social media — chiefly
LinkedIn profile headlines / About sections / posts, and X (Twitter) posts.

--------------------------------------------------------------------------
METHOD & COMPLIANCE  (read this before changing the approach)
--------------------------------------------------------------------------
We do NOT log into or directly scrape LinkedIn / X. Authenticated scraping
of those sites violates their Terms of Service, trips anti-bot defenses
(account + IP bans), and breaks on every UI change. Instead we REUSE the
project's existing Anthropic web_search backend with site:-scoped queries
(site:linkedin.com, site:x.com). Public search engines index public LinkedIn
posts / profiles and public X posts; we fetch only those public result pages
(via the same `requests` fetcher used elsewhere) and run the same DeepSeek
text-extraction step the rest of the pipeline uses. This is drop-in
compatible with config.py / utils.py and shares the SQLite cache + budget
caps, so a re-run only pays for genuinely new queries.

Instagram is intentionally NOT targeted: sell-side analysts effectively never
post Extel ranking news there, so the expected yield is ~zero. Add it later
if needed by appending to SOCIAL_PLATFORMS.

--------------------------------------------------------------------------
SUB-STAGES
--------------------------------------------------------------------------
  S1  discover : site:-scoped Anthropic searches + fetch -> social_candidates.csv
  S2  extract  : DeepSeek SOCIAL_PROMPT over title+text   -> social_extracted.jsonl

Then dedupe / merge against the master list with the companion script:
  python compare_to_master.py --candidates social_extracted.jsonl

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
  python social_pipeline.py --discover                 # S1 only
  python social_pipeline.py --extract                  # S2 only
  python social_pipeline.py                             # S1 then S2
  python social_pipeline.py --discover --limit 40      # cap queries this run
  python social_pipeline.py --discover --platforms linkedin
  python social_pipeline.py --discover --no-per-analyst # brokerage+sector sweep only

Cost is controlled by:
  * --limit N            (hard cap on NEW searches issued this run)
  * config.MAX_SEARCH_QUERIES / MAX_DEEPSEEK_CALLS  (shared global caps)
  * the SQLite cache     (cached queries are free on re-run)
"""

import time
import argparse
import pandas as pd
from pathlib import Path

from openai import OpenAI

from config import (
    YEARS, BROKERAGES_SEED, OUT_DIR,
    DEEPSEEK_API_KEY, DEEPSEEK_SLEEP, MAX_DEEPSEEK_CALLS,
    MAX_SEARCH_QUERIES,
)
from utils import (
    init_cache, cache_key, cache_get, cache_put,
    log_cost, call_count, clean_text, normalize_domain,
    safe_to_csv, jsonl_append, jsonl_read,
)
# Reuse the already-built, already-debugged search + fetch helpers.
from stage1_search_discovery import (
    anthropic_search, fetch_article_text,
    is_useful_domain, is_wrong_survey, SECTOR_SEEDS,
)


# ============================================================
# Paths / settings
# ============================================================
SOCIAL_CANDIDATES = OUT_DIR / "social_candidates.csv"
SOCIAL_EXTRACTED  = OUT_DIR / "social_extracted.jsonl"

# Existing master/roster names we most want to *confirm a rank for*. Used to
# seed precise per-analyst queries. Resolved relative to this script so it
# works regardless of config.BASE_DIR.
_HERE       = Path(__file__).resolve().parent
_AGENDA_DIR = None
for cand in [_HERE / "Agenda_RA_star_analysts",
             _HERE.parent / "Agenda_RA_star_analysts"]:
    if cand.exists():
        _AGENDA_DIR = cand
        break

SOCIAL_PLATFORMS = {
    "linkedin": "linkedin.com",
    "x":        "x.com",
}

# Domains we keep from social searches (public profile / post pages).
SOCIAL_KEEP_DOMAINS = ("linkedin.com", "x.com", "twitter.com")


# ============================================================
# Seed-name loading
# ============================================================
def _load_seed_names():
    """(name, firm) pairs from the master list + roster + confirmed records.
    These are the analysts we most want to pin a rank onto. Best-effort: any
    file that is missing is simply skipped."""
    pairs = {}

    def _add(name, firm):
        name = clean_text(name)
        if not name or name.lower() == "nan":
            return
        firm = clean_text(firm)
        pairs.setdefault(name, firm)

    # the master list (xlsx) – Master + Roster sheets
    if _AGENDA_DIR:
        mp = _AGENDA_DIR / "master_list_2025.xlsx"
        if mp.exists():
            try:
                m = pd.read_excel(mp, sheet_name="Master_2025")
                for _, r in m.iterrows():
                    _add(r.get("analyst"), r.get("firm"))
            except Exception as e:
                print(f"  [seed] master_list_2025 Master sheet: {e}")
            try:
                rs = pd.read_excel(mp, sheet_name="Roster")
                for _, r in rs.iterrows():
                    _add(r.get("analyst"), r.get("brokerage"))
            except Exception:
                pass

    # Pipeline outputs (csv)
    for fn, namecol, firmcol in [
        ("analyst_level_records.csv", "analyst", "brokerage"),
        ("roster_candidates.csv",     "analyst", "brokerage"),
    ]:
        p = OUT_DIR / fn
        if p.exists():
            try:
                d = pd.read_csv(p)
                for _, r in d.iterrows():
                    _add(r.get(namecol), r.get(firmcol))
            except Exception as e:
                print(f"  [seed] {fn}: {e}")

    return pairs


# ============================================================
# Query plan
# ============================================================
def generate_social_queries(years=None, platforms=None,
                            per_analyst=True, per_broker=True,
                            per_sector=True):
    """Build the site:-scoped social query plan.

    Three angles, mirroring the main pipeline's recall strategy:
      * per_analyst : confirm a KNOWN analyst's rank from their own profile/post
                      (year-agnostic: a profile lists every year at once)
      * per_broker  : discover analysts a firm congratulates on social
      * per_sector  : cross-firm winner posts for a sector
    """
    years     = years or YEARS
    platforms = platforms or list(SOCIAL_PLATFORMS.keys())
    sites     = [SOCIAL_PLATFORMS[p] for p in platforms if p in SOCIAL_PLATFORMS]
    queries   = []

    # ---- per-analyst (precise confirmation) ----
    if per_analyst:
        seeds = _load_seed_names()
        for name, firm in seeds.items():
            firm_q = f' "{firm}"' if firm else ""
            for site in sites:
                queries.append({
                    "platform": site, "qtype": "analyst_confirm",
                    "year": "", "broker": firm, "sector": "", "analyst": name,
                    "q": f'site:{site} "{name}"{firm_q} Extel "All-America" ranked',
                })
            # one Institutional-Investor variant (legacy brand) on LinkedIn only
            if "linkedin.com" in sites:
                queries.append({
                    "platform": "linkedin.com", "qtype": "analyst_confirm",
                    "year": "", "broker": firm, "sector": "", "analyst": name,
                    "q": f'site:linkedin.com "{name}" "Institutional Investor" '
                         f'ranked analyst',
                })

    # ---- per-broker (discover new names) ----
    if per_broker:
        for year in years:
            for broker in BROKERAGES_SEED:
                for site in sites:
                    queries.append({
                        "platform": site, "qtype": "broker_sweep",
                        "year": year, "broker": broker, "sector": "", "analyst": "",
                        "q": (f'site:{site} "{broker}" Extel "All-America Research" '
                              f'{year} "#1" OR "First Team" OR ranked analyst'),
                    })

    # ---- per-sector (cross-firm winners) ----
    if per_sector:
        for year in years:
            for sector in SECTOR_SEEDS:
                for site in sites:
                    queries.append({
                        "platform": site, "qtype": "sector_winners",
                        "year": year, "broker": "", "sector": sector, "analyst": "",
                        "q": (f'site:{site} Extel "All-America" "{sector}" {year} '
                              f'"#1" OR "Runner-up" OR ranked analyst'),
                    })

    # de-dup on the literal query string
    seen, out = set(), []
    for it in queries:
        if it["q"] not in seen:
            seen.add(it["q"])
            out.append(it)
    return out


def _keep_social(url):
    d = normalize_domain(url)
    return any(k in d for k in SOCIAL_KEEP_DOMAINS)


# ============================================================
# S1: discover
# ============================================================
def discover(limit=None, platforms=None, per_analyst=True,
             per_broker=True, per_sector=True):
    conn = init_cache()
    queries = generate_social_queries(
        platforms=platforms, per_analyst=per_analyst,
        per_broker=per_broker, per_sector=per_sector)

    print(f"\nSocial query plan:")
    print(f"  Platforms:            {platforms or list(SOCIAL_PLATFORMS)}")
    print(f"  Total social queries: {len(queries)}")
    print(f"  Global search cap:    {MAX_SEARCH_QUERIES} "
          f"(used: {call_count(conn,'anthropic_search')})")
    if limit:
        print(f"  This-run new cap:     {limit}")

    rows, seen_urls = [], set()
    if Path(SOCIAL_CANDIDATES).exists():
        try:
            prior = pd.read_csv(SOCIAL_CANDIDATES)
        except Exception:
            prior = pd.DataFrame()      # empty / malformed file from a prior run
        if "url" in prior.columns:
            seen_urls.update(prior["url"].dropna().astype(str).tolist())
            rows.extend(prior.to_dict("records"))
            print(f"  Resuming: {len(seen_urls)} prior social URLs.")

    issued = 0
    for i, item in enumerate(queries, start=1):
        if call_count(conn, "anthropic_search") >= MAX_SEARCH_QUERIES:
            print(f"\n[stop] global Anthropic search cap reached.")
            break
        if limit is not None and issued >= limit:
            print(f"\n[stop] per-run --limit {limit} reached.")
            break

        # Was this exact query already searched (cached)? Then it's free and
        # does not count against --limit.
        ck = cache_key("anth_search_v1", item["q"], 10)
        was_cached = cache_get(conn, ck) is not None

        results = anthropic_search(item["q"], conn, max_results=10)
        if not was_cached:
            issued += 1

        n_new = 0
        for r in results:
            url = r["url"]
            if not _keep_social(url):          # social pages only
                continue
            if not is_useful_domain(url):
                continue
            if is_wrong_survey(url, r.get("title", ""), r.get("snippet", "")):
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            n_new += 1

            text = fetch_article_text(url, conn)   # public page only
            rows.append({
                "platform":      item["platform"],
                "query_type":    item["qtype"],
                "search_year":   item["year"],
                "search_broker": item["broker"],
                "search_sector": item["sector"],
                "search_analyst": item["analyst"],
                "query":         item["q"],
                "url":           url,
                "title":         r.get("title", ""),
                "domain":        normalize_domain(url),
                "text":          text,
                "text_len":      len(text),
            })

        if n_new or i % 10 == 0:
            print(f"  [{i}/{len(queries)}] {item['q'][:62]}  "
                  f"new:{n_new} total:{len(rows)} issued:{issued}")
        if rows and i % 20 == 0:        # never write an empty/columnless CSV
            safe_to_csv(pd.DataFrame(rows), SOCIAL_CANDIDATES)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["url"])
        safe_to_csv(df, SOCIAL_CANDIDATES)
        print(f"\nDiscovered {len(df)} unique social URLs "
              f"({(df['text_len']>120).sum()} with usable text).")
        print(df["domain"].value_counts().head(6).to_string())
        print(f"Saved -> {SOCIAL_CANDIDATES}")
    else:
        print("\n[empty] no social candidates yet.")
    return df


# ============================================================
# S2: extract  (DeepSeek, social-tuned prompt)
# ============================================================
SOCIAL_PROMPT = """You extract Extel / Institutional Investor "All-America Research Team" sell-side analyst rankings from SOCIAL MEDIA text — LinkedIn profile headlines, LinkedIn "About" sections, LinkedIn posts, and X (Twitter) posts. The text is short and self-promotional.

GOLDEN RULE: Be conservative. Only emit an entry when the text literally states the rank for a specific sector/category. If the year is not stated, you may still emit the entry with year=null — a downstream step assigns the search year — but NEVER invent a year, sector, or rank.

How ranks are phrased on social media, and how to map them:
- "#1", "No. 1", "No.1", "top-ranked", "First Team", "Team 1", "ranked first"  -> rank "1"
- "#2", "No. 2", "Second Team"                                                  -> rank "2"
- "#3", "No. 3", "Third Team"                                                   -> rank "3"
- "#4", "Fourth Team"                                                           -> rank "4"
- "Runner-up", "Runner Up", "Runners-Up", "RU", "honorable mention"             -> rank "Runner-up"
A "double-ranked" / "ranked in N sectors" claim WITHOUT a per-sector rank is NOT specific enough -> skip those.

Return JSON only:

{
  "is_relevant": true | false,
  "entries": [
    {
      "entry_type": "analyst",
      "year":      <int> | null,
      "brokerage": "<firm name>" | null,
      "analyst":   "<full name>" | null,
      "sector_category": "<exact sector / category text>" | null,
      "rank":      "1" | "2" | "3" | "4" | "Runner-up" | null,
      "platform":  "linkedin" | "x" | null,
      "evidence_excerpt": "<verbatim phrase, < 200 chars>"
    }
  ]
}

RELEVANT means: Extel / II All-America Research Team, US sell-side equity analyst.
NOT RELEVANT (set is_relevant=false, entries=[]): All-Europe / All-Asia / All-China / All-Japan / Latin America / Global / Executive Team / Sales Team / Corporate Access surveys; generic "award-winning analyst" with no Extel/II reference.

RULES:
(a) The analyst's NAME must be present (the profile owner, or the named person in a post).
(b) The sector/category text must be copied verbatim (e.g. "Clean Energy", "Software", "Communications Infrastructure", "Banks Largecap").
(c) The rank must be explicitly tied to THAT sector.
(d) Emit one entry per (analyst, sector, rank). An analyst ranked in several sectors -> several entries.
(e) If a firm post congratulates multiple named analysts with their ranks, emit one entry per analyst.

Output VALID JSON only. No commentary."""


def _deepseek():
    return OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")


def _looks_social_relevant(blob):
    low = blob.lower()
    has_survey = ("extel" in low or "institutional investor" in low
                  or "all-america" in low or "all america" in low)
    has_rank = any(t in low for t in [
        "#1", "#2", "#3", "#4", "no. 1", "no.1", "no. 2", "no. 3",
        "first team", "second team", "third team",
        "runner-up", "runner up", "runners-up", "top-ranked", "ranked",
    ])
    return has_survey and has_rank


def call_deepseek_social(blob, conn):
    if not blob or len(blob) < 40:
        return {"is_relevant": False, "entries": []}
    ck = cache_key("ds_social_v1", blob[:8000])
    cached = cache_get(conn, ck)
    if cached is not None:
        return cached
    if call_count(conn, "deepseek") >= MAX_DEEPSEEK_CALLS:
        return {"_skipped": "budget_cap"}

    try:
        resp = _deepseek().chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "system", "content": SOCIAL_PROMPT},
                      {"role": "user", "content": blob[:18000]}],
            temperature=0.0, max_tokens=3000,
            response_format={"type": "json_object"},
        )
    except Exception as e:
        print(f"  [deepseek error] {e}")
        return {"_error": str(e)}

    import json
    raw = resp.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"is_relevant": False, "entries": [], "_parse_error": raw[:300]}
    log_cost(conn, "deepseek", "social_extract", 1, 0.003)
    cache_put(conn, ck, parsed)
    time.sleep(DEEPSEEK_SLEEP)
    return parsed


def extract():
    conn = init_cache()
    if not Path(SOCIAL_CANDIDATES).exists():
        print(f"Missing {SOCIAL_CANDIDATES}. Run --discover first.")
        return
    try:
        df = pd.read_csv(SOCIAL_CANDIDATES)
    except Exception:
        print(f"{SOCIAL_CANDIDATES} is empty/unreadable. Run --discover first.")
        return
    if df.empty or "url" not in df.columns:
        print("No social candidates to extract yet. Run --discover first.")
        return
    print(f"{len(df)} social candidate pages.")

    done = {rec.get("url") for rec in jsonl_read(SOCIAL_EXTRACTED) if rec.get("url")}
    print(f"Resuming: {len(done)} already extracted.")

    n_proc = n_rel = n_ent = 0
    for _, row in df.iterrows():
        url = str(row["url"])
        if url in done:
            continue
        # LinkedIn page TITLE usually carries the headline ("#1 Ranked ...").
        blob = clean_text(f"{row.get('title','')} . {row.get('text','')}")
        if not _looks_social_relevant(blob):
            continue
        if call_count(conn, "deepseek") >= MAX_DEEPSEEK_CALLS:
            print("[stop] DeepSeek budget cap."); break

        n_proc += 1
        parsed = call_deepseek_social(blob, conn)
        entries = parsed.get("entries", []) if isinstance(parsed, dict) else []
        # Backfill the search year onto entries that left year=null.
        sy = row.get("search_year")
        for e in entries:
            if not e.get("year") and sy not in (None, "", "nan"):
                try:
                    e["year"] = int(float(sy))
                except Exception:
                    pass
            if not e.get("brokerage"):
                e["brokerage"] = row.get("search_broker") or ""
            if not e.get("platform"):
                e["platform"] = "linkedin" if "linkedin" in url else (
                    "x" if ("x.com" in url or "twitter" in url) else "")
        if isinstance(parsed, dict) and parsed.get("is_relevant") and entries:
            n_rel += 1
            n_ent += len(entries)
        jsonl_append(SOCIAL_EXTRACTED, {
            "url": url, "platform": row.get("platform"),
            "search_year": sy, "search_broker": row.get("search_broker"),
            "search_analyst": row.get("search_analyst"),
            "domain": row.get("domain"), "title": row.get("title", ""),
            "is_relevant": bool(isinstance(parsed, dict)
                                and parsed.get("is_relevant") and entries),
            "extracted": entries,
        })
        if n_proc % 10 == 0:
            print(f"  processed:{n_proc} relevant:{n_rel} entries:{n_ent} "
                  f"cost~${call_count(conn,'deepseek')*0.003:.2f}")

    print(f"\nSocial extraction done. processed:{n_proc} "
          f"relevant:{n_rel} entries:{n_ent}")
    print(f"Raw -> {SOCIAL_EXTRACTED}")
    print(f"Next: python compare_to_master.py --candidates {SOCIAL_EXTRACTED.name}")


# ============================================================
# CLI
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discover", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap NEW (uncached) searches issued this run")
    ap.add_argument("--platforms", default="linkedin,x",
                    help="comma list: linkedin,x")
    ap.add_argument("--no-per-analyst", action="store_true")
    ap.add_argument("--no-per-broker", action="store_true")
    ap.add_argument("--no-per-sector", action="store_true")
    args = ap.parse_args()

    plats = [p.strip() for p in args.platforms.split(",") if p.strip()]
    do_both = not (args.discover or args.extract)

    if args.discover or do_both:
        discover(limit=args.limit, platforms=plats,
                 per_analyst=not args.no_per_analyst,
                 per_broker=not args.no_per_broker,
                 per_sector=not args.no_per_sector)
    if args.extract or do_both:
        extract()


if __name__ == "__main__":
    main()
