"""
fill_from_all.py — fill the tracking workbook from the FULL social harvest
(social_all_extracted.csv), not just the net-new subset, and report conflicts.

Why: the AllStar tracking file is ~93% empty, so an analyst who is "already
known" in master_list can STILL fill an empty tracking slot. fill_tracking.py
only used net-new rows and missed those. This script uses EVERY harvested
ranking and:
  - fills empty (year x sector x rank) slots         -> tinted GREEN (high conf:
    year appears in evidence AND AnalystID matched) or ORANGE (verify)
  - when a slot is already filled by a DIFFERENT name -> logs a CONFLICT
    (e.g. social says #2 Portfolio Strategy = Michael Wilson, but the sheet
    currently has Julian Emanuel) — these often catch earlier mis-fills
  - writes a 'Proposed_Fills' and a 'Conflicts' sheet; provenance as comments
Original AllStar_Analyst_2023_2025.xlsx is never modified.

Usage:
  python fill_from_all.py
  python fill_from_all.py --candidates ../extel_pipeline_output/social/social_all_extracted.csv
"""
import argparse
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill, Font
from openpyxl.comments import Comment

import compare_to_master as C

GREEN = PatternFill("solid", start_color="C6E0B4")
ORANGE = PatternFill("solid", start_color="FCE4D6")
RED = PatternFill("solid", start_color="F8CBAD")
HDR = PatternFill("solid", start_color="1F4E78")
HDRF = Font(bold=True, color="FFFFFF")


def colmap(ws):
    m = {}
    for j in range(1, ws.max_column + 1):
        v = ws.cell(1, j).value
        if v is not None:
            m[" ".join(str(v).split()).lower()] = j
    return m


def run(candidates):
    # default: combine the full social harvest + the article/screenshot confirmed set
    if candidates:
        srcs = [Path(p.strip()) for p in str(candidates).split(",") if p.strip()]
    else:
        srcs = [C.SOCIAL_DIR / "social_all_extracted.csv",
                C.SOCIAL_DIR / "article_candidates.csv"]
    frames = []
    for s in srcs:
        if Path(s).exists():
            fr = pd.read_csv(s); frames.append(fr)
            print(f"  + {Path(s).name}: {len(fr)} rows")
    if not frames:
        raise SystemExit("no candidate files found (run social_all.py / build article_candidates.csv)")
    d = pd.concat(frames, ignore_index=True)
    print(f"harvested rankings (combined): {len(d)}")

    trk = C.load_tracking()
    trk_path = trk["path"]
    if not trk_path:
        raise SystemExit("tracking workbook not found")
    wb = load_workbook(trk_path)
    cols = {sh: colmap(wb[sh]) for sh in wb.sheetnames if sh.isdigit()}

    fills, conflicts, used = [], [], {}
    n_fill = n_hi = 0
    for _, r in d.iterrows():
        name = str(r["analyst"]).strip()
        y = C.to_year(r["year"]); sn = C.norm_sector(r["sector_category"]); rk = C.norm_rank(r["rank"])
        if y is None or not rk:
            continue
        raw, code, state, occ = C.match_slot(y, sn, rk, trk)
        evid = str(r.get("evidence", "") or "")
        aid = "" if str(r.get("AnalystID")) in ("nan", "") else str(r.get("AnalystID"))
        hi = (str(y) in evid) and aid != ""
        sheet = str(y)
        if state == "empty" and sheet in cols:
            cm = cols[sheet]
            ws = wb[sheet]
            # find the empty cell for (raw sector, code)
            row = None
            for i in range(2, ws.max_row + 1):
                if (str(ws.cell(i, cm["year sector"]).value or "").strip() == raw and
                        str(ws.cell(i, cm["rank"]).value or "").strip().upper() == code and
                        not str(ws.cell(i, cm["analystname"]).value or "").strip()):
                    row = i; break
            if row is None:
                continue
            key = (sheet, row)
            if key in used:
                conflicts.append([y, code, raw, name, used[key], "two harvested names for same slot", evid])
                continue
            used[key] = name
            ws.cell(row, cm["analystname"]).value = name
            if "analystid" in cm: ws.cell(row, cm["analystid"]).value = aid
            if "brokeragename" in cm: ws.cell(row, cm["brokeragename"]).value = str(r.get("brokerage", ""))
            tint = GREEN if hi else ORANGE
            for j in range(1, ws.max_column + 1):
                ws.cell(row, j).fill = tint
            try:
                ws.cell(row, cm["analystname"]).comment = Comment(
                    f"PROPOSED (social{' high-conf' if hi else ', VERIFY'})\n{evid[:240]}\n{r.get('source_url','')}", "fill_from_all")
            except Exception:
                pass
            fills.append([("HIGH" if hi else "REVIEW"), y, code, raw, name, aid, str(r.get("brokerage","")), evid, r.get("source_url","")])
            n_fill += 1; n_hi += int(hi)
        elif state == "occupied" and C.norm_lastname(name) != C.norm_lastname(occ):
            conflicts.append([y, code, raw, name, occ, "sheet has a different name", evid])

    # Proposed_Fills sheet
    pf = wb.create_sheet("Proposed_Fills")
    pf.append(["confidence","year","rank","sector","analyst","AnalystID","brokerage","evidence","source_url"])
    for j in range(1, 10): pf.cell(1, j).fill = HDR; pf.cell(1, j).font = HDRF
    for row in fills: pf.append(row)
    # Conflicts sheet
    cf = wb.create_sheet("Conflicts")
    cf.append(["year","rank","sector","social_says","sheet_has","note","evidence"])
    for j in range(1, 8): cf.cell(1, j).fill = HDR; cf.cell(1, j).font = HDRF
    for row in conflicts: cf.append(row)

    out = Path(trk_path).with_name(Path(trk_path).stem + "_DRAFT.xlsx")
    wb.save(out)
    print(f"\nFILLED empty slots: {n_fill}  (HIGH conf {n_hi} / REVIEW {n_fill-n_hi})")
    print(f"CONFLICTS flagged : {len(conflicts)}")
    if conflicts:
        print("  e.g.:")
        for c in conflicts[:8]:
            print(f"    {c[0]} {c[1]} {c[2]}: social={c[3]} vs sheet={c[4]}")
    print(f"\nDraft -> {out}  (sheets: year tabs + Proposed_Fills + Conflicts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default=None)
    run(ap.parse_args().candidates)


if __name__ == "__main__":
    main()
