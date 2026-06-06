"""
merge_master.py — build a single combined master across 2023-2025 that merges:
  - analyst_level_records.csv     (CONFIRMED rankings, all years)
  - master_list_2025.xlsx          (the existing 2025 master + roster)
  - social_new_candidates.csv      (social net-new, all years, NOT yet verified)

Output: master_list_2023_2025_combined.xlsx
  One row per (analyst, year). source_type makes provenance explicit:
    confirmed_ranking  (green)   - from analyst_level_records / master confirmed
    social_high        (blue)    - social find, year appears in evidence + AnalystID matched
    social_review      (orange)  - social find, year inferred or no AnalystID  -> verify
    roster             (grey)    - fielded / vote-solicitation only (not a ranking)
  Nothing here overwrites the originals; it is a read-only rollup.

Usage:
  python merge_master.py
  python merge_master.py --social ../extel_pipeline_output/social/social_new_candidates.csv
"""
import argparse
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font
from openpyxl.utils import get_column_letter

from compare_to_master import (
    norm_lastname, norm_rank, to_year,
    load_id_lookup, lookup_id, OUT_DIR, AGENDA_DIR,
)

RANK_ORD = {"1": 1, "2": 2, "3": 3, "4": 4, "Runner-up": 5}
SRC_PRIORITY = {"confirmed_ranking": 0, "social_high": 1,
                "social_review": 2, "roster": 3}
TINT = {"confirmed_ranking": "C6E0B4", "social_high": "DDEBF7",
        "social_review": "FCE4D6", "roster": "EDEDED"}
HDR = PatternFill("solid", start_color="1F4E78")
HDRF = Font(bold=True, color="FFFFFF")


def best_rank(ranks):
    rs = [r for r in ranks if r]
    return min(rs, key=lambda x: RANK_ORD.get(x, 9)) if rs else ""


def run(social_path):
    by_full, by_last = load_id_lookup()
    recs = {}   # (year, lastname) -> aggregate

    def add(year, name, firm, sector, rank, source, conf="", url="", evid="", aid=""):
        y = to_year(year)
        ln = norm_lastname(name)
        if y is None or not ln:
            return
        k = (y, ln)
        r = recs.setdefault(k, {"year": y, "names": [], "firms": set(),
                                "sectors": set(), "ranks": [], "sources": set(),
                                "AnalystID": "", "url": "", "evidence": ""})
        r["names"].append(str(name))
        if firm and str(firm) != "nan":
            r["firms"].add(str(firm))
        if sector and str(sector) != "nan":
            r["sectors"].add(str(sector))
        r["ranks"].append(rank)
        r["sources"].add(source)
        if aid and not r["AnalystID"]:
            r["AnalystID"] = aid
        if url and not r["url"]:
            r["url"] = str(url)
        if evid and not r["evidence"]:
            r["evidence"] = str(evid)[:300]

    # 1) confirmed rankings (all years)
    p = OUT_DIR / "analyst_level_records.csv"
    if p.exists():
        d = pd.read_csv(p)
        for _, r in d.iterrows():
            add(r.get("year"), r.get("analyst"), r.get("brokerage"),
                r.get("sector_category"), norm_rank(r.get("rank")),
                "confirmed_ranking", url=r.get("source_url"))

    # 2) existing master_list_2025 (confirmed + roster rows -> 2025)
    if AGENDA_DIR and (AGENDA_DIR / "master_list_2025.xlsx").exists():
        try:
            m = pd.read_excel(AGENDA_DIR / "master_list_2025.xlsx", sheet_name="Master_2025")
            for _, r in m.iterrows():
                st = ("confirmed_ranking" if r.get("source_type") == "confirmed_ranking"
                      else "roster")
                for sec in str(r.get("sectors", "")).split(";"):
                    add(2025, r.get("analyst"), r.get("firm"), sec.strip(),
                        norm_rank(r.get("best_confirmed_rank")), st,
                        url=r.get("source_url"))
        except Exception as e:
            print(f"[warn] master_list_2025: {e}")

    # 3) social net-new (all years) — tagged high/review
    sp = Path(social_path) if social_path else (OUT_DIR / "social" / "social_all_extracted.csv")
    if not sp.exists():
        print(f"[warn] social file not found: {sp} (skipping social merge)")
    else:
        s = pd.read_csv(sp)
        for _, r in s.iterrows():
            y = to_year(r.get("year"))
            if y is None:
                continue
            evid = str(r.get("evidence", "") or "")
            aid = "" if str(r.get("AnalystID")) in ("nan", "") else str(r.get("AnalystID"))
            high = (str(y) in evid) and aid != ""
            add(y, r.get("analyst"), r.get("brokerage"),
                r.get("sector_category"), norm_rank(r.get("rank")),
                "social_high" if high else "social_review",
                url=r.get("source_url"), evid=evid, aid=aid)

    # 4) article/screenshot confirmed set (II 2023 articles + Bloomberg/LinkedIn 2025)
    ap = OUT_DIR / "social" / "article_candidates.csv"
    if ap.exists():
        a = pd.read_csv(ap)
        for _, r in a.iterrows():
            aid = "" if str(r.get("AnalystID")) in ("nan", "") else str(r.get("AnalystID"))
            add(r.get("year"), r.get("analyst"), r.get("brokerage"),
                r.get("sector_category"), norm_rank(r.get("rank")),
                "confirmed_ranking", url=r.get("source_url"), aid=aid)
        print(f"  + article_candidates.csv: {len(a)} confirmed rows folded in")

    # collapse
    rows = []
    for (y, ln), r in recs.items():
        src = sorted(r["sources"], key=lambda x: SRC_PRIORITY.get(x, 9))[0]
        name = max(set(r["names"]), key=r["names"].count)
        aid = r["AnalystID"]
        if not aid:
            rec, _ = lookup_id(name, by_full, by_last)
            aid = rec["AnalystID"]
        rows.append({
            "year": y, "analyst": name, "AnalystID": aid,
            "firm": "; ".join(sorted(r["firms"])),
            "source_type": src,
            "best_rank": best_rank(r["ranks"]),
            "n_sectors": len(r["sectors"]),
            "sectors": "; ".join(sorted(r["sectors"])),
            "all_sources": "; ".join(sorted(r["sources"])),
            "source_url": r["url"], "evidence": r["evidence"],
        })
    df = pd.DataFrame(rows).sort_values(
        ["year", "source_type", "analyst"],
        key=lambda c: c.map(SRC_PRIORITY) if c.name == "source_type" else c
    ).reset_index(drop=True)

    # write workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Combined_2023_2025"
    cols = list(df.columns)
    ws.append(cols)
    for j in range(1, len(cols) + 1):
        ws.cell(1, j).fill = HDR
        ws.cell(1, j).font = HDRF
    for _, row in df.iterrows():
        ws.append([row[c] for c in cols])
        st = row["source_type"]
        if st in TINT:
            for j in range(1, len(cols) + 1):
                ws.cell(ws.max_row, j).fill = PatternFill("solid", start_color=TINT[st])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{ws.max_row}"
    for j, c in enumerate(cols, 1):
        w = min(46, max(10, int(df[c].astype(str).str.len().max() if len(df) else 10) + 2))
        ws.column_dimensions[get_column_letter(j)].width = w

    sm = wb.create_sheet("Summary")
    piv = df.pivot_table(index="year", columns="source_type",
                         values="analyst", aggfunc="count", fill_value=0)
    sm.append(["year"] + list(piv.columns) + ["TOTAL"])
    for yr, prow in piv.iterrows():
        sm.append([yr] + [int(x) for x in prow.tolist()] + [int(prow.sum())])

    out = (AGENDA_DIR or OUT_DIR) / "master_list_2023_2025_combined.xlsx"
    wb.save(out)
    print(f"rows: {len(df)}  (unique analyst-years)")
    print("by year x source:")
    print(piv.to_string())
    print(f"\nSaved -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--social", default=None)
    ap.add_argument("--out", default=None)
    run(ap.parse_args().social)


if __name__ == "__main__":
    main()
