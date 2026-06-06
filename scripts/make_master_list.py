"""
make_master_list.py

Build a combined 2025 "master list" of unique analysts from:
  - analyst_level_records.csv  (CONFIRMED rankings: #1-#4 / Runner-up)
  - roster_candidates.csv      (FIELDED / vote-solicitation rosters, NOT confirmed)
  - extel_official_2025.csv     (OPTIONAL: official Extel free-list export, if present)

Output: extel_pipeline_output/master_list_2025.xlsx with sheets
  Master_2025   - one row per unique analyst, with source_type / best rank
  Confirmed     - raw confirmed-ranking rows
  Roster        - raw roster rows
  Summary       - counts (Excel formulas)

Re-run any time after the pipeline updates the CSVs:
    python make_master_list.py
"""
import os
import re
from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# Year follows the same EXTEL_YEARS env var as the pipeline (first year);
# defaults to 2025. e.g.  set EXTEL_YEARS=2024 && python make_master_list.py
YEAR = int((os.getenv("EXTEL_YEARS", "2025").replace(" ", "").split(",") or ["2025"])[0] or 2025)
HERE = Path(__file__).resolve().parent
OUT  = HERE / "extel_pipeline_output" if (HERE / "extel_pipeline_output").exists() else HERE
XLSX = OUT / f"master_list_{YEAR}.xlsx"

FONT = "Arial"
HDR_FILL = PatternFill("solid", start_color="1F4E78")
HDR_FONT = Font(name=FONT, bold=True, color="FFFFFF")
SRC_FILL = {  # row tint by source type
    "official":           PatternFill("solid", start_color="C6E0B4"),
    "confirmed_ranking":  PatternFill("solid", start_color="DDEBF7"),
    "roster_solicitation":PatternFill("solid", start_color="FCE4D6"),
}
RANK_ORD = {"1": 1, "2": 2, "3": 3, "4": 4, "Runner-up": 5}
# Source priority: official > confirmed > roster
SRC_PRIORITY = {"official": 0, "confirmed_ranking": 1, "roster_solicitation": 2}


def norm_name(n):
    n = re.sub(r"[^a-z\s\-]", "", str(n).lower()).strip()
    return re.sub(r"\s+", " ", n)


def load(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def disp(series):
    return series.value_counts().index[0]


def collapse(df, source_type, sector_col, rank_col=None):
    """One row per unique analyst within a source bucket."""
    out = {}
    if df.empty:
        return out
    df = df.copy()
    df["name_key"] = df["analyst"].apply(norm_name)
    if rank_col:
        df["_rk"] = df[rank_col].map(RANK_ORD).fillna(9)
    for key, g in df.groupby("name_key"):
        sectors = sorted(set(str(x) for x in g[sector_col] if str(x) != "nan"))
        firms   = sorted(set(str(x) for x in g["brokerage"] if str(x) != "nan"))
        best_rank = ""
        if rank_col:
            best_rank = g.loc[g["_rk"].idxmin(), rank_col]
        out[key] = {
            "analyst":     disp(g["analyst"]),
            "firm":        "; ".join(firms),
            "source_type": source_type,
            "best_confirmed_rank": best_rank,
            "n_sectors":   len(sectors),
            "sectors":     "; ".join(sectors),
            "source_url":  g["source_url"].iloc[0] if "source_url" in g else "",
        }
    return out


def main():
    a = load("analyst_level_records.csv")
    r = load("roster_candidates.csv")
    o = load(f"extel_official_{YEAR}.csv")  # optional

    for df in (a, r, o):
        if not df.empty and "year" in df:
            df.drop(df[df["year"] != YEAR].index, inplace=True)

    conf = collapse(a, "confirmed_ranking", "sector_category", rank_col="rank")
    rost = collapse(r, "roster_solicitation", "sector_category")
    offi = collapse(o, "official", "sector_category",
                    rank_col="rank" if (not o.empty and "rank" in o) else None)

    # Merge with priority official > confirmed > roster.
    master = {}
    for bucket in (rost, conf, offi):           # later buckets win
        for k, v in bucket.items():
            if k not in master or SRC_PRIORITY[v["source_type"]] < SRC_PRIORITY[master[k]["source_type"]]:
                prev = master.get(k)
                # remember cross-source presence
                also = set(prev.get("also_seen_in", "").split("; ")) if prev else set()
                if prev:
                    also.add(prev["source_type"])
                v = dict(v)
                v["also_seen_in"] = "; ".join(sorted(a for a in also if a)) if also else ""
                master[k] = v
            else:
                also = set(master[k].get("also_seen_in", "").split("; "))
                also.add(v["source_type"])
                master[k]["also_seen_in"] = "; ".join(sorted(x for x in also if x))

    mdf = pd.DataFrame(master.values())
    if mdf.empty:
        print("No data found. Run the pipeline first.")
        return
    mdf = mdf.sort_values(
        ["source_type", "firm", "analyst"],
        key=lambda s: s.map(SRC_PRIORITY) if s.name == "source_type" else s,
    ).reset_index(drop=True)
    cols = ["analyst", "firm", "source_type", "best_confirmed_rank",
            "n_sectors", "sectors", "also_seen_in", "source_url"]
    mdf = mdf[cols]

    # ---------- write workbook ----------
    wb = Workbook()

    def write_sheet(ws, df, title, tints=False):
        ws.append(list(df.columns))
        for c in range(1, len(df.columns) + 1):
            cell = ws.cell(1, c)
            cell.font = HDR_FONT
            cell.fill = HDR_FILL
            cell.alignment = Alignment(vertical="center")
        for _, row in df.iterrows():
            ws.append(["" if pd.isna(v) else v for v in row.tolist()])
        for rr in range(2, ws.max_row + 1):
            for cc in range(1, len(df.columns) + 1):
                ws.cell(rr, cc).font = Font(name=FONT)
            if tints and "source_type" in df.columns:
                st = ws.cell(rr, list(df.columns).index("source_type") + 1).value
                if st in SRC_FILL:
                    for cc in range(1, len(df.columns) + 1):
                        ws.cell(rr, cc).fill = SRC_FILL[st]
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(df.columns))}{ws.max_row}"
        for cc, col in enumerate(df.columns, start=1):
            width = min(60, max(12, int(df[col].astype(str).str.len().max() if len(df) else 12) + 2,
                                len(str(col)) + 2))
            ws.column_dimensions[get_column_letter(cc)].width = width

    ws = wb.active
    ws.title = "Master_2025"
    write_sheet(ws, mdf, "Master_2025", tints=True)

    conf_df = a[["analyst", "brokerage", "sector_category", "rank",
                 "source_domain", "source_url"]] if not a.empty else pd.DataFrame(
        columns=["analyst", "brokerage", "sector_category", "rank",
                 "source_domain", "source_url"])
    write_sheet(wb.create_sheet("Confirmed"), conf_df.reset_index(drop=True), "Confirmed")

    rost_cols = ["analyst", "brokerage", "sector_category", "record_type",
                 "source_domain", "source_url"]
    rost_df = r[rost_cols] if not r.empty else pd.DataFrame(columns=rost_cols)
    write_sheet(wb.create_sheet("Roster"), rost_df.reset_index(drop=True), "Roster")

    # ---------- summary sheet (Excel formulas, not hardcoded) ----------
    s = wb.create_sheet("Summary")
    n = ws.max_row  # data rows + header
    rng = f"Master_2025!C2:C{n}"
    s["A1"] = f"Extel All-America {YEAR} - master list summary"
    s["A1"].font = Font(name=FONT, bold=True, size=13)
    rows = [
        ("Metric", "Value"),
        ("Unique analysts (all sources)", f"=COUNTA(Master_2025!A2:A{n})"),
        ("  official", f'=COUNTIF({rng},"official")'),
        ("  confirmed_ranking", f'=COUNTIF({rng},"confirmed_ranking")'),
        ("  roster_solicitation", f'=COUNTIF({rng},"roster_solicitation")'),
        ("Confirmed-ranking rows", f"=COUNTA(Confirmed!A2:A100000)"),
        ("Roster rows", f"=COUNTA(Roster!A2:A100000)"),
    ]
    for i, (k, v) in enumerate(rows, start=3):
        s.cell(i, 1, k); s.cell(i, 2, v)
        s.cell(i, 1).font = Font(name=FONT, bold=(i == 3))
        s.cell(i, 2).font = Font(name=FONT, bold=(i == 3))
    s.column_dimensions["A"].width = 32
    s.column_dimensions["B"].width = 16

    wb.save(XLSX)
    print(f"Wrote {XLSX}")
    print(f"Unique analysts {YEAR}: {len(mdf)}")
    print(mdf["source_type"].value_counts().to_string())


if __name__ == "__main__":
    main()
