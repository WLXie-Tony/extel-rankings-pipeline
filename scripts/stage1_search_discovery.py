"""
stage2_search_discovery.py  (Anthropic web_search backend)

Use Anthropic's web_search tool to find press releases, news articles,
and PR aggregator pages about Extel All-America Research Team rankings.

We dispatch one query at a time, parse the search results, then fetch
the article text directly with requests. Anthropic handles the search
heavy-lifting (no bot detection, real Google/Brave-class results).

Output: search_candidates.csv with one row per (post_url) candidate.
"""

import time
import random
import pandas as pd
import requests
from pathlib import Path
from bs4 import BeautifulSoup
from anthropic import Anthropic

from config import (
    YEARS, BROKERAGES_SEED, ARTICLE_FETCH_SLEEP,
    MAX_SEARCH_QUERIES, SEARCH_CANDIDATES,
    ANTHROPIC_API_KEY, ANTHROPIC_SEARCH_MODEL, ANTHROPIC_SLEEP,
)
from utils import (
    init_cache, cache_key, cache_get, cache_put,
    log_cost, call_count, safe_get, clean_text,
    normalize_domain, safe_to_csv,
)


# ============================================================
# Anthropic web_search wrapper
# ============================================================
def anthropic_search(query, conn, max_results=10):
    """
    Single web search via Anthropic's web_search tool.
    Returns list of {url, title, snippet}.
    """
    ck = cache_key("anth_search_v1", query, max_results)
    cached = cache_get(conn, ck)
    if cached is not None:
        return cached

    if call_count(conn, "anthropic_search") >= MAX_SEARCH_QUERIES:
        return []

    client = Anthropic(api_key=ANTHROPIC_API_KEY)

    try:
        resp = client.messages.create(
            model=ANTHROPIC_SEARCH_MODEL,
            max_tokens=4000,
            tools=[{
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 1,
            }],
            messages=[{
                "role": "user",
                "content": (
                    f"Search the web for: {query}\n\n"
                    f"Use the web_search tool ONCE with this exact query. "
                    f"After the tool returns, do not write any prose summary. "
                    f"This is for an automated pipeline that reads the raw "
                    f"tool result, not your commentary."
                ),
            }],
        )
    except Exception as e:
        print(f"  [anthropic error] {type(e).__name__}: {str(e)[:120]}")
        return []

    # Extract search results from tool_result blocks
    results = []
    for block in resp.content or []:
        bt = getattr(block, "type", None)
        if bt == "web_search_tool_result":
            content = getattr(block, "content", None) or []
            for item in content:
                # Each item is a SearchResult or dict-like
                url = getattr(item, "url", None) or (
                    item.get("url") if isinstance(item, dict) else None)
                title = getattr(item, "title", None) or (
                    item.get("title") if isinstance(item, dict) else None) or ""
                snippet = ""
                # Sometimes encrypted_content/page_age in the dict; ignore
                if url:
                    results.append({
                        "url":     url,
                        "title":   clean_text(title),
                        "snippet": snippet,
                    })

    # Log cost: $10 per 1k searches (approx)
    log_cost(conn, "anthropic_search", "web_search", 1, 0.010)
    # Plus haiku token cost ~$0.001/call
    log_cost(conn, "anthropic_search", "haiku_tokens", 0, 0.001)
    time.sleep(ANTHROPIC_SLEEP + random.uniform(0, 0.3))

    cache_put(conn, ck, results)
    return results


# ============================================================
# Query plan
# ============================================================
SECTOR_SEEDS = [
    "Biotechnology", "Banks", "Semiconductors", "Software",
    "Healthcare", "Energy", "REITs", "Insurance", "Telecom",
    "Retail", "Media", "Chemicals", "Aerospace", "Autos",
    "Pharmaceuticals", "Fintech", "Payments", "Equity Strategy",
    "Communications Infrastructure", "Managed Care",
    "Consumer Staples", "Capital Goods", "Utilities",
    # additional sector seeds to widen recall
    "Internet", "IT Hardware", "Machinery", "Airlines",
    "Homebuilders", "Metals & Mining", "Food Producers",
    "Beverages", "Restaurants", "Gaming & Lodging",
    "Asset Managers & Brokers", "Life Insurance",
    "Medical Devices", "Oil & Gas Exploration & Production",
    "Transportation", "Apparel & Footwear", "Technical Analysis",
    "Washington Research", "Economics",
]

# The survey was published as "Institutional Investor All-America Research
# Team" through ~2023 and rebranded to "Extel" during 2024. Press releases and
# firm award pages for 2024 and earlier overwhelmingly still use the legacy
# "Institutional Investor" name, so we query BOTH brands. (For 2025 the Extel
# brand dominates; the II variants cost a little extra but also catch the many
# pages that say "Extel (previously Institutional Investor)".)
SURVEY_BRANDS = ["Extel", "Institutional Investor"]

# Year-level / leaderboard query phrasings (broker- and sector-agnostic),
# parameterized by {brand}. The "Extel" expansion reproduces the original
# query strings byte-for-byte so the search cache stays valid.
YEAR_LEVEL_TEMPLATES = [
    "{brand} All-America Research Team {year} launches rankings",
    "{brand} All-America Research Team {year} winners full list",
    "{brand} All-America Research Team {year} top firms leaderboard positions",
    "{brand} All-America Research Team {year} results announced",
    "{brand} All-America Research Team {year} First Team analysts by sector",
]


def generate_queries(brokers=None):
    """
    Build the query plan. Queries are issued for BOTH survey brand names
    (Extel + Institutional Investor) wherever the brand appears, so older
    years that predate the Extel rebrand are reachable. Per year:
        year_launch : 2 brands * len(YEAR_LEVEL_TEMPLATES)        = 10
        per broker  : broker_year(1) + broker_release(2 brands)
                      + broker_roster(2 brands + 1 pdf)           = 6
        per sector  : sector_year(1) + sector_winners(2 brands)   = 3
    i.e. roughly 10 + 6*len(brokers) + 3*len(SECTOR_SEEDS) queries
    per year (de-duplicated on the literal query string). The "Extel"
    expansions reproduce the original query strings verbatim, so the
    existing search cache is preserved and only the new Institutional
    Investor variants cost money on a re-run.
    """
    brokers = brokers if brokers is not None else BROKERAGES_SEED
    # Keep distinct spellings (e.g. "JPMorgan" vs "J.P. Morgan") on purpose:
    # different name variants surface different press releases.
    brokers = list(dict.fromkeys(brokers))
    queries = []

    for year in YEARS:
        for brand in SURVEY_BRANDS:
            for tmpl in YEAR_LEVEL_TEMPLATES:
                queries.append({
                    "year": year, "broker": "", "sector": "",
                    "qtype": "year_launch",
                    "q": tmpl.format(brand=brand, year=year),
                })

        for broker in brokers:
            # General ranking query.
            queries.append({
                "year": year, "broker": broker, "sector": "",
                "qtype": "broker_year",
                "q": f'Extel {broker} ranked {year} All-America Research',
            })
            # Press-release / PDF-targeted query (catches firms' own
            # "First Team / Second Team" announcement documents). Issued for
            # BOTH brand names: the Extel phrasing matches the original cached
            # query; the Institutional Investor phrasing reaches 2024-and-older
            # award pages that never adopted the Extel name.
            for brand in SURVEY_BRANDS:
                queries.append({
                    "year": year, "broker": broker, "sector": "",
                    "qtype": "broker_release",
                    "q": (f'"{broker}" {year} {brand} All-America Research Team '
                          f'First Team Second Team press release'),
                })
            # Roster / voter-guide queries. Many firms publish a full
            # "analysts by sector" sheet asking clients to vote for them
            # (e.g. Morgan Stanley's "Category Leads" PDF). These list every
            # fielded analyst+sector and are the single richest source of
            # NAMES (handled by Stage 3 Pass C, kept separate from rankings).
            # Generic phrasing per brand, plus one PDF/voter-guide targeted
            # query (Extel only, to limit cost) since firms title these
            # documents very differently.
            for brand in SURVEY_BRANDS:
                queries.append({
                    "year": year, "broker": broker, "sector": "",
                    "qtype": "broker_roster",
                    "q": (f'"{broker}" {year} {brand} All-America Research analysts '
                          f'by sector vote category leaders roster'),
                })
            queries.append({
                "year": year, "broker": broker, "sector": "",
                "qtype": "broker_roster",
                "q": (f'{broker} {year} Extel All-America "vote for" OR '
                      f'"5-star" OR "ballot" research analysts list filetype:pdf'),
            })

        for sector in SECTOR_SEEDS:
            queries.append({
                "year": year, "broker": "", "sector": sector,
                "qtype": "sector_year",
                "q": f'Extel All-America Research {sector} {year} ranked analyst',
            })
            # Sector-level WINNER query (firm-agnostic). Targets pages that
            # list the named First/Second/Third Team across ALL firms for a
            # sector - the only public angle that can reach analysts at big
            # firms which don't self-announce their full roster. Issued for
            # both brand names to cover legacy (II) and current (Extel) pages.
            for brand in SURVEY_BRANDS:
                queries.append({
                    "year": year, "broker": "", "sector": sector,
                    "qtype": "sector_winners",
                    "q": (f'{brand} "All-America Research Team" {year} {sector} '
                          f'First Team Second Team Third Team analyst winners'),
                })

    seen = set()
    out = []
    for it in queries:
        if it["q"] not in seen:
            seen.add(it["q"])
            out.append(it)
    return out


# ============================================================
# Domain filtering
# ============================================================
BAD_DOMAINS = (
    "bing.com", "google.com", "youtube.com", "facebook.com",
    "twitter.com", "x.com", "pinterest.com", "wikipedia.org",
)

def is_useful_domain(url):
    d = normalize_domain(url)
    if not d:
        return False
    if any(b in d for b in BAD_DOMAINS):
        return False
    return True


# Tokens that signal a NON-US Extel survey (Asia / Japan / Europe / etc.).
# We only skip a candidate when such a token appears AND there is no
# "all-america" / "north america" signal to rescue it.
WRONG_SURVEY_TOKENS = (
    "asia", "japan", "europe", "emea", "latam", "latin-america",
    "latin america", "canada", "global research", "all-europe",
    "all-asia", "all-china", "china research",
)
US_SURVEY_TOKENS = ("all-america", "all america", "north america", "americas")

def is_wrong_survey(url, title="", snippet=""):
    """True if the candidate is clearly a non-US Extel survey page.

    Conservative: a foreign-survey token only disqualifies when no US-survey
    token is present in url/title/snippet, so genuine All-America pages that
    merely mention other regions are kept."""
    blob = f"{url} {title} {snippet}".lower()
    if any(u in blob for u in US_SURVEY_TOKENS):
        return False
    return any(w in blob for w in WRONG_SURVEY_TOKENS)


# ============================================================
# Fetch article text
# ============================================================
def fetch_article_text(url, conn):
    ck = cache_key("art_text_v2", url)
    cached = cache_get(conn, ck)
    if cached is not None:
        return cached.get("text", "")

    r = safe_get(url, timeout=18)
    if r is None or r.status_code != 200 or len(r.text) < 500:
        cache_put(conn, ck, {"text": ""})
        return ""

    low = r.text.lower()
    bad = ["captcha", "access denied", "are you a robot", "forbidden",
           "please enable javascript", "cf-browser-verification"]
    if any(b in low for b in bad):
        cache_put(conn, ck, {"text": ""})
        return ""

    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer",
                     "header", "aside"]):
        tag.decompose()

    text = clean_text(soup.get_text(" "))[:25000]
    cache_put(conn, ck, {"text": text})
    time.sleep(ARTICLE_FETCH_SLEEP * 0.5)
    return text


# ============================================================
# Main
# ============================================================
def run(extra_brokers=None):
    conn = init_cache()
    brokers = BROKERAGES_SEED + (extra_brokers or [])
    brokers = list(dict.fromkeys(brokers))

    queries = generate_queries(brokers)
    print(f"\nQuery plan:")
    print(f"  Brokerages used:           {len(brokers)}")
    print(f"  Years:                     {len(YEARS)}")
    print(f"  Sectors:                   {len(SECTOR_SEEDS)}")
    print(f"  Total queries:             {len(queries)}")
    print(f"  Anthropic search cap:      {MAX_SEARCH_QUERIES}")
    print(f"  Searches done:             {call_count(conn,'anthropic_search')}")

    rows = []
    seen_urls = set()

    if Path(SEARCH_CANDIDATES).exists():
        prior = pd.read_csv(SEARCH_CANDIDATES)
        if "url" in prior.columns:
            seen_urls.update(prior["url"].dropna().astype(str).tolist())
            rows.extend(prior.to_dict("records"))
            print(f"  Resuming: {len(seen_urls)} prior URLs.")

    consec_empty = 0
    n_with_results = 0

    for i, item in enumerate(queries, start=1):
        if call_count(conn, "anthropic_search") >= MAX_SEARCH_QUERIES:
            print(f"\n[stop] Anthropic search budget cap reached at query {i}.")
            break

        # Keep max_results stable (==10): it is part of the search cache key,
        # so prior cached searches stay valid and only the NEW broker_roster
        # queries cost money on a re-run.
        results = anthropic_search(item["q"], conn, max_results=10)

        if not results:
            consec_empty += 1
            if consec_empty >= 8 and n_with_results == 0:
                print(f"\n[ABORT] 8 consecutive empties and no successes. "
                      f"Check Anthropic key + balance.")
                break
        else:
            consec_empty = 0
            n_with_results += 1

        n_new = 0
        for r in results:
            url = r["url"]
            if not is_useful_domain(url):
                continue
            if is_wrong_survey(url, r.get("title", ""), r.get("snippet", "")):
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            n_new += 1

            text = fetch_article_text(url, conn)

            rows.append({
                "search_year":   item["year"],
                "search_broker": item["broker"],
                "search_sector": item["sector"],
                "query_type":    item["qtype"],
                "query":         item["q"],
                "url":           url,
                "title":         r.get("title", ""),
                "snippet":       r.get("snippet", ""),
                "domain":        normalize_domain(url),
                "text":          text,
                "text_len":      len(text),
            })

        if i % 5 == 0 or n_new > 0:
            print(f"  [{i}/{len(queries)}] {item['q'][:60]}  "
                  f"results: {len(results):2d}, new: {n_new}, total: {len(rows)}")
        if i % 20 == 0:
            safe_to_csv(pd.DataFrame(rows), SEARCH_CANDIDATES)

    df = pd.DataFrame(rows)
    if not df.empty and "url" in df.columns:
        df = df.drop_duplicates(subset=["url"])
        safe_to_csv(df, SEARCH_CANDIDATES)
        print(f"\n{'='*60}")
        print(f"Discovered {len(df)} unique URLs.")
        with_text = (df["text_len"] > 200).sum()
        print(f"  with usable text body: {with_text}")
        print(f"  top domains:")
        for dom, n in df["domain"].value_counts().head(10).items():
            print(f"    {n:4d}  {dom}")
        print(f"Saved -> {SEARCH_CANDIDATES}")
    else:
        print(f"\n[empty] No usable results. Check Anthropic key + balance.")
    return df


def discover_extra_brokers_from_ocr(ocr_jsonl_path):
    from utils import jsonl_read, normalize_brokerage
    new_brokers = set()
    seed_lower = {b.lower() for b in BROKERAGES_SEED}
    for rec in jsonl_read(ocr_jsonl_path):
        entries = (rec.get("extracted") or [])
        for e in entries:
            broker = e.get("brokerage")
            if not broker:
                continue
            broker = normalize_brokerage(broker)
            if broker.lower() not in seed_lower:
                new_brokers.add(broker)
    return sorted(new_brokers)


if __name__ == "__main__":
    run()
