"""
stage4_consolidate.py

Merge Stage 3 extraction results into final tables, with rank validity
guard: Extel/II All-America Research Team only has 5 ranks
(#1, #2, #3, #4, Runner-up). Anything else gets routed to manual_review.
"""

import json
import re
import pandas as pd
from pathlib import Path

from config import (
    OCR_RAW_FILE, ANALYST_LEVEL_FILE, TEAM_LEVEL_FILE,
    MANUAL_REVIEW_FILE, OUT_DIR,
)
from utils import (
    init_cache, call_count, normalize_brokerage,
    safe_to_csv, jsonl_read, clean_text,
)

FIRM_LEADERBOARD_FILE = OUT_DIR / "firm_leaderboard.csv"
ROSTER_FILE           = OUT_DIR / "roster_candidates.csv"

VALID_ANALYST_RANKS = {"1", "2", "3", "4", "runner-up", "runnerup"}


def normalize_rank(raw):
    """Return canonical rank string ('1','2','3','4','Runner-up') or None
    if the value is outside the valid set."""
    if raw is None:
        return None
    s = str(raw).strip().lower().replace("#", "").replace(" ", "")
    s = s.replace("no.", "").replace("st", "").replace("nd","").replace("rd","").replace("th","")
    if s in {"1","2","3","4"}:
        return s
    if s in {"runner-up", "runnerup", "runner"}:
        return "Runner-up"
    return None   # rejected


def numeric_position(raw):
    """For firm_leaderboard: extract integer position count."""
    if raw is None:
        return None
    s = str(raw)
    m = re.search(r"\d+", s)
    return int(m.group(0)) if m else None


def load_extracted():
    rows_a, rows_t, rows_f, rows_m, rows_r = [], [], [], [], []

    for rec in jsonl_read(OCR_RAW_FILE):
        if not rec.get("is_relevant"):
            continue
        url     = rec.get("url", "")
        domain  = rec.get("domain", "")
        title   = rec.get("title", "")
        sy      = rec.get("search_year")
        sb      = rec.get("search_broker", "")

        for ent in (rec.get("extracted") or []):
            etype   = (ent.get("entry_type") or "").lower()
            year    = ent.get("year") or sy
            broker  = normalize_brokerage(ent.get("brokerage") or sb)
            sector  = ent.get("sector_category") or ""
            rank_raw = ent.get("rank")
            analyst = ent.get("analyst") or ""
            excerpt = ent.get("evidence_excerpt") or ""

            # ---- roster entries (analyst+sector, NO confirmed rank) ----
            # These are the firm's fielded / promoted analysts (e.g. a
            # pre-poll "please vote for us" sheet). They are NOT verified
            # rankings, so they go to their own table, never analyst_level.
            if etype == "roster_analyst":
                if not (analyst and sector and broker):
                    continue
                rows_r.append({
                    "year": year, "brokerage": broker,
                    "analyst": analyst, "sector_category": sector,
                    "record_type": ent.get("doc_kind") or "results_roster",
                    "rank_status": ent.get("rank_status") or "unspecified",
                    "evidence_excerpt": excerpt,
                    "source_url": url, "source_domain": domain,
                    "source_title": title,
                })
                continue

            base = {
                "year": year, "brokerage": broker,
                "sector_category": sector,
                "rank_raw": rank_raw,
                "evidence_excerpt": excerpt,
                "source_url": url, "source_domain": domain,
                "source_title": title,
            }

            if etype == "firm_leaderboard" and broker:
                rows_f.append({
                    "year": year, "brokerage": broker,
                    "positions_count": numeric_position(rank_raw),
                    "positions_raw": rank_raw,
                    "evidence_excerpt": excerpt,
                    "source_url": url, "source_domain": domain,
                })
                continue

            rank_norm = normalize_rank(rank_raw)

            if etype == "analyst" and analyst and rank_norm and broker:
                base["rank"] = rank_norm
                base["analyst"] = analyst
                rows_a.append(base)
            elif etype == "team" and rank_norm and broker:
                base["rank"] = rank_norm
                rows_t.append(base)
            else:
                base["analyst"] = analyst
                base["entry_type_raw"] = etype
                base["rank"] = rank_norm
                if not rank_norm and rank_raw is not None:
                    base["reason"] = f"rank '{rank_raw}' not in {{1,2,3,4,Runner-up}}"
                elif not analyst and etype == "analyst":
                    base["reason"] = "analyst-type entry missing analyst name"
                elif not broker:
                    base["reason"] = "missing brokerage"
                else:
                    base["reason"] = "unclassifiable"
                rows_m.append(base)

    return (pd.DataFrame(rows_a),
            pd.DataFrame(rows_t),
            pd.DataFrame(rows_f),
            pd.DataFrame(rows_m),
            pd.DataFrame(rows_r))


def normalize_analyst_name(name):
    """Collapse name variants: 'Chris McGratty' and 'Christopher McGratty' both
    become 'mcgratty' (last name only, lowercased)."""
    if not name:
        return ""
    parts = str(name).strip().split()
    if len(parts) >= 2:
        return parts[-1].lower()
    return str(name).lower()


# Token-level synonyms so that e.g. "large-cap biotech" and
# "Biotechnology Largecap" collapse to the same normalized key.
_SECTOR_SYNONYMS = {
    "biotech": "biotechnology",
    "biotechs": "biotechnology",
    "pharma": "pharmaceuticals",
    "pharmaceutical": "pharmaceuticals",
    "semis": "semiconductors",
    "semiconductor": "semiconductors",
    "telecoms": "telecom",
    "telecommunications": "telecom",
    "mgmt": "management",
    "managers": "manager",
    "exchanges": "exchange",
    "banks": "bank",
}
# Words that carry no disambiguating meaning for sector matching.
_SECTOR_STOP = {"and", "the", "of", "amp"}


def normalize_sector(s):
    """Normalize sector spellings for dedup.

    Handles cap-size compounds ('largecap' == 'large-cap' == 'large cap'),
    common synonyms ('biotech' == 'biotechnology', 'pharma' ==
    'pharmaceuticals'), punctuation, word order, and filler words. So
    'large-cap biotech' and 'Biotechnology Largecap' both normalize to
    'biotechnology cap large'."""
    if not s:
        return ""
    s = str(s).lower().replace("&", " and ")
    # Split glued cap-size compounds into two tokens.
    for a, b in [
        ("large-cap", "large cap"), ("largecap", "large cap"),
        ("mid-cap", "mid cap"), ("midcap", "mid cap"),
        ("small-cap", "small cap"), ("smallcap", "small cap"),
        ("smid-cap", "small mid cap"), ("smid", "small mid"),
    ]:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    tokens = []
    for t in s.split():
        t = _SECTOR_SYNONYMS.get(t, t)
        if t in _SECTOR_STOP:
            continue
        tokens.append(t)
    return " ".join(sorted(set(tokens)))


def dedupe_analyst(df):
    if df.empty:
        return df
    df = df.copy()
    df["_lastname"] = df["analyst"].apply(normalize_analyst_name)
    df["_sector_norm"] = df["sector_category"].apply(normalize_sector)
    df["_key"] = df.apply(lambda r: "|".join([
        str(r["year"]),
        str(r["brokerage"]).lower(),
        r["_lastname"],
        str(r["rank"]).lower(),
        r["_sector_norm"][:30],
    ]), axis=1)
    df = df.drop_duplicates(subset=["_key"]).drop(
        columns=["_key", "_lastname", "_sector_norm"]
    )
    return df


def dedupe_team(df):
    if df.empty:
        return df
    df = df.copy()
    df["team_rank"] = df["rank"]
    df["team_sector"] = df["sector_category"]
    df = df.drop_duplicates(
        subset=["year", "brokerage", "team_sector", "team_rank"]
    )
    return df[["year","brokerage","team_sector","team_rank",
               "evidence_excerpt","source_url","source_domain","source_title"]]


def dedupe_firm(df):
    """Collapse each (year, brokerage) to a single leaderboard row.

    Different sources report different position counts for the same firm
    (e.g. Evercore ISI seen as 37 / 42 / 44, plus spurious 1 / 2 values
    that are really "ranked No. 1" misreads). We keep the MAX reported
    count (the most complete tally) and record every value seen so a
    reviewer can audit conflicts. A floor of 3 drops obvious ordinal
    misreads while keeping legitimately small firm tallies."""
    if df.empty:
        return df
    df = df.copy()
    df["positions_count"] = pd.to_numeric(df["positions_count"], errors="coerce")
    df = df.dropna(subset=["positions_count"])
    df = df[df["positions_count"] >= 3]
    if df.empty:
        return df

    out = []
    for (year, broker), g in df.groupby(["year", "brokerage"], dropna=False):
        counts = sorted({int(c) for c in g["positions_count"]})
        best = g.loc[g["positions_count"].idxmax()].to_dict()
        best["positions_count"] = int(max(counts))
        best["positions_raw"] = best["positions_count"]
        best["all_counts_seen"] = ";".join(str(c) for c in counts)
        best["count_conflict"] = len(counts) > 1
        out.append(best)
    return pd.DataFrame(out)


def dedupe_roster(df):
    """Dedupe roster (fielded / vote-solicitation) analyst+sector entries.

    Key on (year, brokerage, last-name, normalized-sector). record_type is
    kept; if the same (analyst, sector) shows up as both a solicitation and a
    results_roster, prefer the stronger 'results_roster' label."""
    if df.empty:
        return df
    df = df.copy()
    df["_lastname"]    = df["analyst"].apply(normalize_analyst_name)
    df["_sector_norm"] = df["sector_category"].apply(normalize_sector)
    # results_roster outranks vote_solicitation when both exist for a pair.
    rank_order = {"results_roster": 0, "vote_solicitation": 1}
    df["_ord"] = df["record_type"].map(rank_order).fillna(1)
    df = df.sort_values("_ord")
    df["_key"] = df.apply(lambda r: "|".join([
        str(r["year"]), str(r["brokerage"]).lower(),
        r["_lastname"], r["_sector_norm"][:30],
    ]), axis=1)
    df = df.drop_duplicates(subset=["_key"]).drop(
        columns=["_key", "_lastname", "_sector_norm", "_ord"]
    )
    df["source_note"] = df.apply(
        lambda r: (
            f"Source: {r['source_domain']} \"{r['source_title']}\" "
            f"({r['source_url']}). Lists {r['analyst']} covering "
            f"{r['sector_category']} for {r['brokerage']} in the {r['year']} "
            f"Extel All-America survey. record_type={r['record_type']} "
            f"(NOT a confirmed ranking)."),
        axis=1,
    )
    return df


def add_source_notes(analyst_df, team_df):
    if not analyst_df.empty:
        analyst_df = analyst_df.copy()
        analyst_df["source_note"] = analyst_df.apply(
            lambda r: (
                f"Source: {r['source_domain']} article \"{r['source_title']}\" "
                f"({r['source_url']}). Records analyst {r['analyst']} ranked "
                f"#{r['rank']} in {r['sector_category']} in the {r['year']} "
                f"Extel All-America Research Team survey. Evidence: "
                f"\"{r['evidence_excerpt']}\"."),
            axis=1,
        )
    if not team_df.empty:
        team_df = team_df.copy()
        team_df["source_note"] = team_df.apply(
            lambda r: (
                f"Source: {r['source_domain']} article \"{r['source_title']}\" "
                f"({r['source_url']}). Records {r['brokerage']} team awarded "
                f"#{r['team_rank']} in {r['team_sector']} in the {r['year']} "
                f"Extel All-America Research Team survey. Evidence: "
                f"\"{r['evidence_excerpt']}\"."),
            axis=1,
        )
    return analyst_df, team_df


def coverage_report(df):
    if df.empty:
        print("\n[coverage] no analyst-level records.")
        return
    print("\n=== Analyst-level coverage by year ===")
    print(df.groupby("year").size().to_string())

    print("\n=== Coverage by year x rank ===")
    pivot = df.pivot_table(
        index="year", columns="rank", values="analyst",
        aggfunc="count", fill_value=0
    )
    print(pivot.to_string())

    print("\n=== Top brokerages by entry count ===")
    print(df["brokerage"].value_counts().head(15).to_string())

    print("\n=== Source domain distribution ===")
    print(df["source_domain"].value_counts().head(10).to_string())


def run():
    conn = init_cache()
    a, t, f, m, r = load_extracted()

    print(f"Raw extracted (before dedupe):")
    print(f"  analyst-level (ranked): {len(a)}")
    print(f"  team-level:             {len(t)}")
    print(f"  firm leader:            {len(f)}")
    print(f"  roster (fielded):       {len(r)}")
    print(f"  manual review:          {len(m)}")

    a = dedupe_analyst(a)
    t = dedupe_team(t)
    f = dedupe_firm(f)
    r = dedupe_roster(r)

    a, t = add_source_notes(a, t)

    # Drop helper col
    if "rank_raw" in a.columns:
        a = a.drop(columns=["rank_raw"])
    if "rank_raw" in t.columns:
        t = t.drop(columns=["rank_raw"])

    safe_to_csv(a, ANALYST_LEVEL_FILE)
    safe_to_csv(t, TEAM_LEVEL_FILE)
    safe_to_csv(f, FIRM_LEADERBOARD_FILE)
    safe_to_csv(r, ROSTER_FILE)
    safe_to_csv(m, MANUAL_REVIEW_FILE)

    print(f"\nFinal output (after dedupe):")
    print(f"  {ANALYST_LEVEL_FILE.name}    ({len(a)} rows)  [confirmed rankings]")
    print(f"  {TEAM_LEVEL_FILE.name}       ({len(t)} rows)")
    print(f"  {FIRM_LEADERBOARD_FILE.name} ({len(f)} rows)")
    print(f"  {ROSTER_FILE.name}   ({len(r)} rows)  [fielded/solicitation, NOT confirmed]")
    print(f"  {MANUAL_REVIEW_FILE.name}    ({len(m)} rows)")

    # Combined unique-analyst tally (what 'how many analysts' really asks).
    def _uniq(df):
        if df.empty or "analyst" not in df.columns:
            return 0
        return df.apply(lambda x: (str(x["year"]),
                                   normalize_analyst_name(x["analyst"])),
                        axis=1).nunique()
    n_ranked = _uniq(a)
    n_roster = _uniq(r)
    pool = pd.concat([a[["year","analyst"]] if not a.empty else pd.DataFrame(),
                      r[["year","analyst"]] if not r.empty else pd.DataFrame()],
                     ignore_index=True)
    n_union = _uniq(pool) if not pool.empty else 0
    print(f"\nUnique analysts (year+lastname):")
    print(f"  confirmed-ranked:        {n_ranked}")
    print(f"  roster-only adds:        {max(n_union - n_ranked, 0)}")
    print(f"  combined pool:           {n_union}")

    coverage_report(a)

    total = call_count(conn,'deepseek') * 0.003
    print(f"\nTotal DeepSeek cost: ${total:.2f}")


if __name__ == "__main__":
    run()