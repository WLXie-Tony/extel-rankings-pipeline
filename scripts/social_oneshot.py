"""
social_oneshot.py — one-call social search+extract for LinkedIn / X.

WHY THIS EXISTS
---------------
LinkedIn (and often X) serve a login wall to a plain HTTP fetch, so the
two-step route in social_pipeline.py ("find URL -> fetch page text ->
DeepSeek") gets empty page bodies (the "0 with usable text" you saw).
Anthropic's web_search returns ENCRYPTED result content that only the model
can read, so the reliable way to mine social results is to let the SAME
Anthropic call read its own search results and emit the rankings as JSON.

For each social query we ask claude-haiku to: web_search ONCE, then output a
JSON array of any Extel / Institutional Investor All-America (US) rankings it
can verify from the results. Output is appended to social_extracted.jsonl in
the SAME schema the two-step extractor uses, so compare_to_master.py consumes
it unchanged.

USAGE
-----
  python social_oneshot.py --limit 30
  python social_oneshot.py --limit 30 --platforms linkedin
  python social_oneshot.py --limit 50 --no-per-sector
then merge / dedupe:
  python compare_to_master.py --candidates social_extracted.jsonl

Cost: ~1 web_search + a little haiku output per NEW query (cached after the
first run). Respects --limit (new calls this run) and a global cap.
"""

import re
import json
import time
import argparse
from pathlib import Path

from anthropic import Anthropic

from config import (
    ANTHROPIC_API_KEY, ANTHROPIC_SEARCH_MODEL, ANTHROPIC_SLEEP,
    MAX_SEARCH_QUERIES,
)
from utils import (
    init_cache, cache_key, cache_get, cache_put,
    log_cost, call_count, jsonl_append, clean_text,
)
from social_pipeline import generate_social_queries, SOCIAL_EXTRACTED


EXTRACT_INSTR = """Search the web ONCE for the query below, then READ the search results (mostly LinkedIn profiles/posts and X/Twitter posts).

From those results, extract every Extel / Institutional Investor "All-America Research Team" (US sell-side equity analyst) ranking you can verify. Map the rank wording:
  #1 / No. 1 / "First Team" / top-ranked  -> "1"
  #2 / "Second Team"                        -> "2"
  #3 / "Third Team"                         -> "3"
  #4 / "Fourth Team"                        -> "4"
  Runner-up / Runners-Up / RU               -> "Runner-up"

Output ONLY a JSON array (no prose, no markdown fence). Each element:
{"analyst":"<full name>","brokerage":"<firm>","sector_category":"<exact sector text>","rank":"1|2|3|4|Runner-up","year":<int or null>,"platform":"linkedin|x","url":"<result url>","evidence_excerpt":"<verbatim phrase from the result>"}

RULES:
- US "All-America" survey ONLY. Skip All-Europe / All-Asia / All-China / All-Japan / Latin America / Global / Executive Team / Sales surveys.
- Include an item ONLY if the result text states that analyst's rank for a SPECIFIC sector. A vague "double-ranked analyst" with no per-sector rank does NOT qualify.
- One element per (analyst, sector, rank). If nothing qualifies, output exactly: []

Query: {query}"""


def _parse_json_array(raw):
    if not raw:
        return []
    s = raw.strip()
    s = re.sub(r"^```(?:json)?", "", s).strip()
    s = re.sub(r"```$", "", s).strip()
    a, b = s.find("["), s.rfind("]")
    if a == -1 or b == -1 or b < a:
        return []
    try:
        out = json.loads(s[a:b + 1])
        return out if isinstance(out, list) else []
    except Exception:
        return []


def search_extract(query, conn, cap):
    """One Anthropic call: web_search + model-side extraction. Returns
    (entries, result_urls). Cached by query string."""
    ck = cache_key("anth_social_oneshot_v1", query)
    cached = cache_get(conn, ck)
    if cached is not None:
        return cached.get("entries", []), cached.get("urls", []), True

    if call_count(conn, "anthropic_social") >= cap:
        return [], [], False

    client = Anthropic(api_key=ANTHROPIC_API_KEY)
    try:
        resp = client.messages.create(
            model=ANTHROPIC_SEARCH_MODEL,
            max_tokens=4000,
            tools=[{"type": "web_search_20250305", "name": "web_search",
                    "max_uses": 1}],
            messages=[{"role": "user",
                       "content": EXTRACT_INSTR.replace("{query}", query)}],
        )
    except Exception as e:
        print(f"  [anthropic error] {type(e).__name__}: {str(e)[:110]}")
        return [], [], False

    texts, urls = [], []
    for block in resp.content or []:
        bt = getattr(block, "type", None)
        if bt == "text":
            texts.append(getattr(block, "text", "") or "")
        elif bt == "web_search_tool_result":
            for item in getattr(block, "content", None) or []:
                u = getattr(item, "url", None) or (
                    item.get("url") if isinstance(item, dict) else None)
                if u:
                    urls.append(u)

    entries = _parse_json_array("\n".join(texts))
    log_cost(conn, "anthropic_social", "search_extract", 1, 0.012)
    cache_put(conn, ck, {"entries": entries, "urls": urls})
    time.sleep(ANTHROPIC_SLEEP)
    return entries, urls, False


def _seed_queries(seed_path):
    """Per-analyst targeted queries from a seed CSV (e.g. proven_rankers_missing.csv
    built from the 2020-2022 ranked list). Highest hit-rate: these people are
    proven rankers, so most still rank in 2023-2025."""
    import pandas as _pd
    d = _pd.read_csv(seed_path)
    qs, seen = [], set()
    for _, r in d.iterrows():
        nm = str(r.get("name") or r.get("analyst") or "").strip()
        if not nm or nm.lower() == "nan":
            continue
        firm = r.get("firm", ""); sec = r.get("sector", "")
        for q in (f'site:linkedin.com "{nm}" Extel "All-America" ranked',
                  f'site:x.com "{nm}" Extel "All-America" ranked',
                  f'"{nm}" Extel OR "Institutional Investor" "All-America Research" 2025 OR 2024 OR 2023 ranked'):
            if q in seen:
                continue
            seen.add(q)
            plat = "linkedin.com" if "linkedin" in q else ("x.com" if "x.com" in q else "web")
            qs.append({"platform": plat, "qtype": "proven_ranker", "year": "",
                       "broker": firm, "sector": sec, "analyst": nm, "q": q})
    return qs


def run(limit=None, platforms=None, per_analyst=True,
        per_broker=True, per_sector=True, cap=None, seed=None):
    conn = init_cache()
    cap = cap or MAX_SEARCH_QUERIES
    if seed:
        queries = _seed_queries(seed)
    else:
        queries = generate_social_queries(
            platforms=platforms, per_analyst=per_analyst,
            per_broker=per_broker, per_sector=per_sector)
    print(f"One-shot social search+extract")
    print(f"  queries planned : {len(queries)}")
    print(f"  global cap      : {cap} (used: {call_count(conn,'anthropic_social')})")
    if limit:
        print(f"  this-run new cap: {limit}")

    issued = n_ent = n_q_hit = 0
    for i, item in enumerate(queries, start=1):
        if call_count(conn, "anthropic_social") >= cap:
            print(f"[stop] global cap reached."); break
        if limit is not None and issued >= limit:
            print(f"[stop] per-run --limit {limit} reached."); break

        entries, urls, was_cached = search_extract(item["q"], conn, cap)
        if not was_cached:
            issued += 1

        fallback_url = urls[0] if urls else ""
        kept = 0
        for e in entries:
            if not isinstance(e, dict):
                continue
            analyst = clean_text(e.get("analyst"))
            sector = clean_text(e.get("sector_category"))
            rank = e.get("rank")
            if not (analyst and sector and rank):
                continue
            if not e.get("year") and item.get("year"):
                e["year"] = item["year"]
            e.setdefault("entry_type", "analyst")
            url = e.get("url") or fallback_url
            jsonl_append(SOCIAL_EXTRACTED, {
                "url": url,
                "platform": e.get("platform") or "",
                "search_year": item.get("year"),
                "search_broker": item.get("broker"),
                "search_analyst": item.get("analyst"),
                "is_relevant": True,
                "via": "oneshot",
                "query": item["q"],
                "extracted": [e],
            })
            kept += 1
        if kept:
            n_q_hit += 1
            n_ent += kept
            print(f"  [{i}/{len(queries)}] +{kept}  {item['q'][:58]}")

    print(f"\nDone. queries with hits: {n_q_hit}, entries written: {n_ent}")
    print(f"Raw -> {SOCIAL_EXTRACTED}")
    print(f"Next: python compare_to_master.py --candidates {Path(SOCIAL_EXTRACTED).name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--platforms", default="linkedin,x")
    ap.add_argument("--no-per-analyst", action="store_true")
    ap.add_argument("--no-per-broker", action="store_true")
    ap.add_argument("--no-per-sector", action="store_true")
    ap.add_argument("--seed", default=None, help="CSV of names to target (e.g. proven_rankers_missing.csv)")
    ap.add_argument("--cap", type=int, default=None, help="raise the global social-search budget (default 1500)")
    args = ap.parse_args()
    plats = [p.strip() for p in args.platforms.split(",") if p.strip()]
    run(limit=args.limit, platforms=plats,
        per_analyst=not args.no_per_analyst,
        per_broker=not args.no_per_broker,
        per_sector=not args.no_per_sector, seed=args.seed, cap=args.cap)


if __name__ == "__main__":
    main()
