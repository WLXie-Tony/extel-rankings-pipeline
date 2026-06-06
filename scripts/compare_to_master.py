"""
compare_to_master.py  —  dedupe candidate analyst-ranking records against the
existing master list, then surface the NET-NEW rows that can extend the list.

This is the merge step for social_pipeline.py, but it is deliberately generic:
point it at ANY candidate file (the social extractor's JSONL, a roster CSV,
a hand-built CSV) and it will tell you which rows are already known and which
are genuinely new.

--------------------------------------------------------------------------
REFERENCE ("already known") SETS  — auto-loaded if present
--------------------------------------------------------------------------
  extel_pipeline_output/analyst_level_records.csv        confirmed #1-#4 / RU
  Agenda_RA_star_analysts/master_list_2025.xlsx          the master + roster
  Agenda_RA_star_analysts/AllStar_Analyst_2023_2025.xlsx already-filled cells
  Agenda_RA_star_analysts/analyst_list_2662*.xlsx        name -> AnalystID + URL

A candidate row is a DUPLICATE when the same (year, analyst, sector) — matched
on survey year + analyst LAST NAME + normalized sector — already appears in any
reference set. Brokerage is NOT part of the key (the same analyst is often
spelled differently across sources); it is kept only as context.

--------------------------------------------------------------------------
OUTPUT  (extel_pipeline_output/social/)
--------------------------------------------------------------------------
  social_new_candidates.csv   net-new rows, each annotated with the matched
                              AnalystID + LinkedIn URL, the tracking-file slot
                              it could fill (Year Sector x Rank), and whether
                              that slot is currently empty / taken / a match.
  social_duplicates.csv       rows dropped as already-known, with the reason.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
  python compare_to_master.py --candidates social_extracted.jsonl
  python compare_to_master.py --candidates ../extel_pipeline_output/roster_candidates.csv
  python compare_to_master.py            # defaults to social_extracted.jsonl
"""

import re
import json
import argparse
from pathlib import Path

import pandas as pd


# ============================================================
# Path resolution (relative to this script; no config import,
# so the tool runs anywhere and needs no API keys)
# ============================================================
HERE = Path(__file__).resolve().parent
BASE = HERE.parent if (HERE.parent / "extel_pipeline_output").exists() else HERE
OUT_DIR = BASE / "extel_pipeline_output"
SOCIAL_DIR = OUT_DIR / "social"
SOCIAL_DIR.mkdir(parents=True, exist_ok=True)

AGENDA_DIR = None
for _cand in [BASE / "Agenda_RA_star_analysts", HERE / "Agenda_RA_star_analysts"]:
    if _cand.exists():
        AGENDA_DIR = _cand
        break


# ============================================================
# Normalizers (self-contained copies of the pipeline's logic)
# ============================================================
def norm_lastname(name):
    if not name or str(name).lower() == "nan":
        return ""
    parts = str(name).strip().split()
    return parts[-1].lower() if len(parts) >= 2 else str(name).lower()


def norm_fullname(name):
    n = re.sub(r"[^a-z\s\-]", "", str(name).lower()).strip()
    return re.sub(r"\s+", " ", n)


_SECTOR_SYNONYMS = {
    "biotech": "biotechnology", "biotechs": "biotechnology",
    "pharma": "pharmaceuticals", "pharmaceutical": "pharmaceuticals",
    "semis": "semiconductors", "semiconductor": "semiconductors",
    "telecoms": "telecom", "telecommunications": "telecom",
    "mgmt": "management", "managers": "manager",
    "exchanges": "exchange", "banks": "bank",
}
_SECTOR_STOP = {"and", "the", "of", "amp"}


def norm_sector(s):
    if not s or str(s).lower() == "nan":
        return ""
    s = str(s).lower().replace("&", " and ")
    for a, b in [("large-cap", "large cap"), ("largecap", "large cap"),
                 ("mid-cap", "mid cap"), ("midcap", "mid cap"),
                 ("small-cap", "small cap"), ("smallcap", "small cap"),
                 ("smid-cap", "small mid cap"), ("smid", "small mid")]:
        s = s.replace(a, b)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    toks = []
    for t in s.split():
        t = _SECTOR_SYNONYMS.get(t, t)
        if t in _SECTOR_STOP:
            continue
        toks.append(t)
    return " ".join(sorted(set(toks)))


def norm_rank(raw):
    """Canonical rank '1'/'2'/'3'/'4'/'Runner-up' or None."""
    if raw is None or str(raw).lower() == "nan":
        return None
    s = str(raw).strip().lower().replace("#", "").replace(" ", "")
    s = (s.replace("no.", "").replace("position", "")
           .replace("team", "").replace("st", "").replace("nd", "")
           .replace("rd", "").replace("th", ""))
    if s in {"1", "1p", "first"}:
        return "1"
    if s in {"2", "2p", "second"}:
        return "2"
    if s in {"3", "3p", "third"}:
        return "3"
    if s in {"4", "4p", "fourth"}:
        return "4"
    if s in {"ru", "runner-up", "runnerup", "runner", "honorablemention"}:
        return "Runner-up"
    return None


RANK_TO_CODE = {"1": "1P", "2": "2P", "3": "3P", "4": "4P", "Runner-up": "RU"}
CODE_TO_RANK = {"1P": "1", "2P": "2", "3P": "3", "4P": "4", "RU": "Runner-up"}


def to_year(v):
    try:
        return int(float(v))
    except Exception:
        return None


# ============================================================
# Reference loaders
# ============================================================
def _read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        print(f"  [warn] {path.name}: {e}")
        return pd.DataFrame()


def load_tracking():
    """Parse AllStar_Analyst_2023_2025.xlsx.

    Keyed on the stable SectorID (NOT the normalized sector name) so that
    distinct categories never collide and repeated Runner-up rows are all
    preserved.

      rows       : list of every slot row {year, sectorID, sector_raw,
                   category, code, name, broker}
      by_cat     : {(year, sectorID): {sector_raw, category,
                                        ranks:{code:[{name,broker}, ...]}}}
      sn_to_cat  : {year: {sector_norm: sectorID}}   (for fuzzy candidate match)
    """
    out = {"rows": [], "by_cat": {}, "sn_to_cat": {}, "path": None, "sheets": []}
    if not AGENDA_DIR:
        return out
    tp = AGENDA_DIR / "AllStar_Analyst_2023_2025.xlsx"
    if not tp.exists():
        return out
    out["path"] = tp
    xl = pd.ExcelFile(tp)
    out["sheets"] = xl.sheet_names
    for sh in xl.sheet_names:
        try:
            y = int(sh)
        except Exception:
            continue
        d = pd.read_excel(tp, sheet_name=sh)
        d.columns = [str(c).replace("\n", " ").strip() for c in d.columns]
        out["sn_to_cat"].setdefault(y, {})
        for _, r in d.iterrows():
            sector_raw = r.get("Year Sector")
            sn = norm_sector(sector_raw)
            if not sn:
                continue
            sid = r.get("Current SectorID")
            sid = "" if str(sid).lower() == "nan" else str(sid).strip()
            cat_key = (y, sid)
            code = str(r.get("Rank", "")).strip().upper()
            name = r.get("AnalystName")
            name = "" if (name is None or str(name).lower() == "nan") else str(name).strip()
            broker = ("" if str(r.get("BrokerageName")).lower() == "nan"
                      else str(r.get("BrokerageName")))
            out["rows"].append({"year": y, "sectorID": sid,
                                "sector_raw": str(sector_raw),
                                "category": str(r.get("Current Category", "")),
                                "code": code, "name": name, "broker": broker})
            cat = out["by_cat"].setdefault(cat_key, {
                "sector_raw": str(sector_raw),
                "category": str(r.get("Current Category", "")), "ranks": {}})
            cat["ranks"].setdefault(code, []).append({"name": name, "broker": broker})
            out["sn_to_cat"][y][sn] = sid
    return out


def load_reference():
    """Return:
      confirmed_pair  : set (year, lastname, sector_norm)       person+sector+year known
      confirmed_full  : set (year, lastname, sector_norm, rank)  exact known slot
      person_year     : set (year, lastname)                     person seen that year
      person_any      : set lastname                             person seen any year
      tracking        : dict from load_tracking()
    """
    confirmed_pair, confirmed_full = set(), set()
    person_year, person_any = set(), set()

    def _ingest(year, name, sector, rank):
        ln = norm_lastname(name)
        if not ln:
            return
        y = to_year(year)
        sn = norm_sector(sector)
        rk = norm_rank(rank)
        if y is not None:
            person_year.add((y, ln))
            if sn:
                confirmed_pair.add((y, ln, sn))
                if rk:
                    confirmed_full.add((y, ln, sn, rk))
        person_any.add(ln)

    # 1) confirmed analyst-level records
    p = OUT_DIR / "analyst_level_records.csv"
    if p.exists():
        d = _read_csv(p)
        for _, r in d.iterrows():
            _ingest(r.get("year"), r.get("analyst"),
                    r.get("sector_category"), r.get("rank"))

    # 2) the master list (xlsx): Master (sectors are ';'-joined) + Roster
    if AGENDA_DIR:
        mp = AGENDA_DIR / "master_list_2025.xlsx"
        if mp.exists():
            try:
                m = pd.read_excel(mp, sheet_name="Master_2025")
                for _, r in m.iterrows():
                    for sec in str(r.get("sectors", "")).split(";"):
                        _ingest(2025, r.get("analyst"), sec,
                                r.get("best_confirmed_rank"))
            except Exception as e:
                print(f"  [warn] master Master sheet: {e}")
            try:
                rs = pd.read_excel(mp, sheet_name="Roster")
                for _, r in rs.iterrows():
                    _ingest(2025, r.get("analyst"),
                            r.get("sector_category"), None)
            except Exception:
                pass

    # 3) AllStar tracking file — already-filled cells count as known
    tracking = load_tracking()
    for row in tracking["rows"]:
        if row["name"]:
            _ingest(row["year"], row["name"], row["sector_raw"],
                    CODE_TO_RANK.get(row["code"]))

    return confirmed_pair, confirmed_full, person_year, person_any, tracking


def load_id_lookup():
    """normalized full name -> {AnalystID, Brokerage, URL}; plus lastname index
    (used only when the lastname is unique in the roster)."""
    by_full, by_last, last_count = {}, {}, {}
    if not AGENDA_DIR:
        return by_full, by_last
    for fn in ["analyst_list_2662_with_standard_links.xlsx",
               "analyst_list_2662.xlsx"]:
        p = AGENDA_DIR / fn
        if not p.exists():
            continue
        d = pd.read_excel(p)
        urlcol = "StandardURL" if "StandardURL" in d.columns else "URL"
        for _, r in d.iterrows():
            nm = r.get("AnalystName") or r.get("CleanName")
            full = norm_fullname(nm)
            if not full:
                continue
            rec = {
                "AnalystID": ("" if str(r.get("AnalystID")).lower() == "nan"
                              else str(r.get("AnalystID"))),
                "Brokerage": ("" if str(r.get("Brokerage")).lower() == "nan"
                              else str(r.get("Brokerage"))),
                "URL": ("" if str(r.get(urlcol)).lower() == "nan"
                        else str(r.get(urlcol))),
            }
            by_full.setdefault(full, rec)
            ln = full.split()[-1] if full.split() else full
            last_count[ln] = last_count.get(ln, 0) + 1
            by_last.setdefault(ln, rec)
        break  # first existing file wins
    # keep lastname index only for UNIQUE lastnames (avoid wrong matches)
    by_last = {ln: rec for ln, rec in by_last.items() if last_count.get(ln, 0) == 1}
    return by_full, by_last


def lookup_id(name, by_full, by_last):
    full = norm_fullname(name)
    if full in by_full:
        return by_full[full], "full_name"
    ln = full.split()[-1] if full.split() else full
    if ln in by_last:
        return by_last[ln], "lastname_unique"
    return {"AnalystID": "", "Brokerage": "", "URL": ""}, "no_match"


# ============================================================
# Candidate loading (JSONL from social extractor, or any CSV)
# ============================================================
def load_candidates(path):
    rows = []
    p = Path(path)
    if not p.is_absolute():
        for base in [Path.cwd(), HERE, OUT_DIR, BASE]:
            if (base / path).exists():
                p = base / path
                break
    if not p.exists():
        raise SystemExit(f"Candidate file not found: {path}")

    if p.suffix.lower() == ".jsonl":
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            for e in (rec.get("extracted") or []):
                rows.append({
                    "year": e.get("year") or rec.get("search_year"),
                    "brokerage": e.get("brokerage") or rec.get("search_broker") or "",
                    "analyst": e.get("analyst") or "",
                    "sector_category": e.get("sector_category") or "",
                    "rank": e.get("rank"),
                    "platform": e.get("platform") or rec.get("platform") or "",
                    "evidence": e.get("evidence_excerpt") or "",
                    "source_url": rec.get("url") or "",
                })
    else:  # CSV — map columns case-insensitively
        d = _read_csv(p)
        cols = {c.lower().strip(): c for c in d.columns}

        def g(row, *names):
            for n in names:
                if n in cols:
                    return row.get(cols[n])
            return None

        for _, r in d.iterrows():
            rows.append({
                "year": g(r, "year", "search_year"),
                "brokerage": g(r, "brokerage", "brokeragename", "firm",
                               "search_broker") or "",
                "analyst": g(r, "analyst", "analystname", "name") or "",
                "sector_category": g(r, "sector_category", "year sector",
                                     "sector") or "",
                "rank": g(r, "rank", "magazine position", "magazineposition"),
                "platform": g(r, "platform") or "",
                "evidence": g(r, "evidence_excerpt", "evidence", "source_note") or "",
                "source_url": g(r, "source_url", "url") or "",
            })
    df = pd.DataFrame(rows)
    df = df[df["analyst"].astype(str).str.strip().str.len() > 0].reset_index(drop=True)
    return df


# ============================================================
# Slot matching
# ============================================================
def match_slot(year, sector_norm, rank, tracking):
    """Return (year_sector_raw, rank_code, slot_state, occupant)."""
    y = to_year(year)
    if y is None:
        return ("", "", "no_year", "")
    sn_map = tracking["sn_to_cat"].get(y, {})
    sid = sn_map.get(sector_norm)
    if sid is None:
        # loose token-overlap match against the year's official sectors
        best, best_ov = None, 0
        cand_tokens = set(sector_norm.split())
        for sn, this_sid in sn_map.items():
            ov = len(cand_tokens & set(sn.split()))
            if ov > best_ov:
                best, best_ov = this_sid, ov
        if best is not None and best_ov >= max(1, len(cand_tokens) // 2):
            sid = best
        else:
            return ("", "", "sector_unmatched", "")
    cat = tracking["by_cat"].get((y, sid))
    if not cat:
        return ("", "", "sector_unmatched", "")
    sector_raw = cat["sector_raw"]
    code = RANK_TO_CODE.get(rank or "", "")
    if not code:
        return (sector_raw, "", "rank_unknown", "")
    slots = cat["ranks"].get(code)
    if not slots:
        return (sector_raw, code, "no_such_slot", "")
    if any(not s["name"] for s in slots):       # at least one empty slot
        return (sector_raw, code, "empty", "")
    return (sector_raw, code, "occupied",
            "; ".join(s["name"] for s in slots if s["name"]))


# ============================================================
# Main compare
# ============================================================
def run(candidates_path):
    print("Loading reference sets…")
    confirmed_pair, confirmed_full, person_year, person_any, tracking = load_reference()
    by_full, by_last = load_id_lookup()
    _tot = len(tracking["rows"])
    _filled = sum(1 for x in tracking["rows"] if x["name"])
    print(f"  confirmed (year,name,sector) pairs : {len(confirmed_pair)}")
    print(f"  exact known slots (with rank)      : {len(confirmed_full)}")
    print(f"  known persons (year,lastname)      : {len(person_year)}")
    print(f"  AnalystID name lookup              : {len(by_full)} full names")
    print(f"  tracking slots                     : {_tot} rows "
          f"({_filled} filled, {_tot - _filled} empty) sheets {tracking.get('sheets')}")

    cand = load_candidates(candidates_path)
    print(f"\nCandidate rows (with a name): {len(cand)}")

    new_rows, dup_rows = [], []
    seen_new = set()   # dedupe candidates among themselves

    for _, r in cand.iterrows():
        name = str(r["analyst"]).strip()
        y = to_year(r["year"])
        ln = norm_lastname(name)
        sn = norm_sector(r["sector_category"])
        rk = norm_rank(r["rank"])

        # ---- duplicate tests ----
        reason = None
        if rk and y is not None and (y, ln, sn, rk) in confirmed_full:
            reason = "exact_slot_known"
        elif y is not None and sn and (y, ln, sn) in confirmed_pair:
            reason = "person+sector+year_known"
        if reason:
            dup_rows.append({**r.to_dict(), "dup_reason": reason})
            continue

        # ---- net-new ----
        dkey = (y, ln, sn, rk or "")
        if dkey in seen_new:
            continue
        seen_new.add(dkey)

        idrec, how = lookup_id(name, by_full, by_last)
        sec_raw, code, slot_state, occ = match_slot(y, sn, rk, tracking)
        novelty = ("known_person_new_sector"
                   if (y is not None and (y, ln) in person_year)
                   else ("known_person_other_year" if ln in person_any
                         else "new_person"))

        new_rows.append({
            "year": y, "analyst": name, "brokerage": r["brokerage"],
            "sector_category": r["sector_category"], "rank": r["rank"],
            "rank_norm": rk or "", "novelty": novelty,
            "AnalystID": idrec["AnalystID"], "id_match": how,
            "linkedin_url": idrec["URL"],
            "tracking_year_sector": sec_raw, "tracking_rank_code": code,
            "tracking_slot_state": slot_state, "slot_current_occupant": occ,
            "platform": r.get("platform", ""), "evidence": r.get("evidence", ""),
            "source_url": r.get("source_url", ""),
        })

    new_df = pd.DataFrame(new_rows)
    dup_df = pd.DataFrame(dup_rows)

    # priority ordering: fillable empty slots first, then the rest
    if not new_df.empty:
        state_ord = {"empty": 0, "rank_unknown": 1, "sector_unmatched": 2,
                     "occupied": 3, "no_such_slot": 4, "no_year": 5}
        new_df["_o"] = new_df["tracking_slot_state"].map(state_ord).fillna(9)
        new_df = new_df.sort_values(["_o", "year", "analyst"]).drop(columns="_o")

    new_path = SOCIAL_DIR / "social_new_candidates.csv"
    dup_path = SOCIAL_DIR / "social_duplicates.csv"
    new_df.to_csv(new_path, index=False, encoding="utf-8-sig")
    dup_df.to_csv(dup_path, index=False, encoding="utf-8-sig")

    # ---- summary ----
    print("\n" + "=" * 60 + "\nRESULT\n" + "=" * 60)
    print(f"  candidates in                : {len(cand)}")
    print(f"  dropped as duplicates        : {len(dup_df)}")
    print(f"  NET-NEW (deduped)            : {len(new_df)}")
    if not new_df.empty:
        nov = new_df["novelty"].value_counts().to_dict()
        sta = new_df["tracking_slot_state"].value_counts().to_dict()
        fillable = int((new_df["tracking_slot_state"] == "empty").sum())
        matched_id = int((new_df["AnalystID"].astype(str).str.len() > 0).sum())
        print(f"  net-new by novelty           : {nov}")
        print(f"  net-new by slot state        : {sta}")
        print(f"  -> directly-fillable (empty slot) : {fillable}")
        print(f"  -> with matched AnalystID         : {matched_id}/{len(new_df)}")
    print(f"\nWrote: {new_path}")
    print(f"Wrote: {dup_path}")
    return new_df, dup_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="social_extracted.jsonl",
                    help="JSONL (social extractor) or any CSV of candidate rows")
    args = ap.parse_args()
    run(args.candidates)


if __name__ == "__main__":
    main()
