"""
social_all.py — FULL harvest view of everything social_oneshot extracted.

Unlike compare_to_master.py (which outputs only NET-NEW and hides analysts
already in the master/confirmed sets), this lists EVERY extracted ranking with
a status so you can see all of them, verify, and not lose the well-known ones:

  status = NEW            -> not already in any reference set (extends the list)
           ALREADY_KNOWN  -> already in master_list_2025 / analyst_level_records
                             / the filled tracking cells (a confirmation, not new)

Output: extel_pipeline_output/social/social_all_extracted.csv
  one row per unique (analyst, year, sector, rank), with times_seen, AnalystID,
  evidence, source_url.

Usage:
  python social_all.py
  python social_all.py --candidates ../extel_pipeline_output/social_extracted.jsonl
"""
import argparse
from pathlib import Path
import pandas as pd

from compare_to_master import (
    load_reference, load_candidates, load_id_lookup, lookup_id,
    norm_lastname, norm_sector, norm_rank, to_year, OUT_DIR, SOCIAL_DIR,
)


def run(candidates):
    cpair, cfull, pyear, pany, tracking = load_reference()
    by_full, by_last = load_id_lookup()
    src = candidates or (OUT_DIR / "social_extracted.jsonl")
    cand = load_candidates(src)
    print(f"extracted rows (with a name): {len(cand)}")

    agg = {}
    for _, r in cand.iterrows():
        name = str(r["analyst"]).strip()
        y = to_year(r["year"]); ln = norm_lastname(name); sn = norm_sector(r["sector_category"])
        rk = norm_rank(r["rank"])
        key = (y, ln, sn, rk or "")
        known = (rk and y is not None and (y, ln, sn, rk) in cfull) or \
                (y is not None and sn and (y, ln, sn) in cpair)
        a = agg.get(key)
        if a is None:
            idrec, how = lookup_id(name, by_full, by_last)
            a = agg[key] = {
                "status": "ALREADY_KNOWN" if known else "NEW",
                "year": y, "analyst": name, "brokerage": r.get("brokerage", ""),
                "sector_category": r.get("sector_category", ""), "rank": r.get("rank", ""),
                "AnalystID": idrec["AnalystID"], "times_seen": 0,
                "evidence": str(r.get("evidence", "") or "")[:240],
                "source_url": r.get("source_url", ""),
            }
        a["times_seen"] += 1

    df = pd.DataFrame(agg.values())
    if df.empty:
        print("no extracted rows found — check the --candidates path."); return
    df = df.sort_values(["status", "year", "analyst"]).reset_index(drop=True)
    out = SOCIAL_DIR / "social_all_extracted.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"\nunique (analyst, year, sector, rank): {len(df)}")
    print("by status:", df["status"].value_counts().to_dict())
    print("by year  :", df["year"].value_counts(dropna=False).sort_index().to_dict())
    print(f"\nSaved -> {out}")
    # quick peek of who's in there
    print("\nsample (first 12):")
    print(df[["status","year","analyst","brokerage","rank","sector_category"]]
          .head(12).to_string(index=False, max_colwidth=22))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=None)
    run(ap.parse_args().candidates)


if __name__ == "__main__":
    main()
