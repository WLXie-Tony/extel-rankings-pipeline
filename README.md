# Extel All-America Research Team — Public-Source Ranking Pipeline

A reproducible pipeline that reconstructs sell-side equity-analyst rankings from the
**Extel** (formerly *Institutional Investor*) **All-America Research Team** survey using
**only public sources**, for cases where the official paid dataset is unavailable.

It runs targeted public-web searches, uses an LLM to extract `(analyst, firm, sector,
rank, year)`, de-duplicates against a master list, matches analyst IDs, and fills a
`year × sector × rank` tracking workbook — attaching evidence + source links and
flagging conflicts with previously-recorded values.

> ⚠️ **Code only — no data included.** The analyst lists, LinkedIn URLs, and compiled
> rankings are research data about real individuals and are intentionally **not**
> published here. Supply your own inputs (see *Data layout*). `.env` and all data files
> are git-ignored.

## Methods

- **Social search** (LinkedIn / X) via a hosted `web_search` tool — targeted public-web
  queries only; no authenticated scraping or login.
- **Article harvesting** — *Institutional Investor* "New Stars / Hall of Fame / sector
  Q&A" pieces and firm press releases (incl. full-roster PDFs).
- **Carryover seeding (most productive)** — uses a prior completed year's ranked list to
  target *proven multi-year rankers*; since rankings are sticky, hit-rate is highest.
- **LLM extraction** — Anthropic (search + extract) and DeepSeek (text extraction).

## Setup

```bash
pip install -r scripts/requirements.txt
cp .env.example .env          # then fill in ANTHROPIC_API_KEY + DEEPSEEK_API_KEY
```

## Typical run

```bash
python scripts/social_oneshot.py --seed <proven_rankers.csv> --limit 400   # harvest
python scripts/social_all.py        # full harvested view (tags NEW / already-known)
python scripts/fill_from_all.py     # write proposed fills + Conflicts tab to a draft
python scripts/merge_master.py      # combined per-analyst-year master (source/confidence)
```

## Scripts

| script | role |
|---|---|
| `social_oneshot.py` | search + LLM-extract rankings from public web/social (`--seed`, `--cap`) |
| `social_all.py` | aggregate everything harvested; tag `NEW` / `ALREADY_KNOWN` |
| `compare_to_master.py` | de-dup engine + shared helpers (normalize, slot-match, ID lookup) |
| `fill_from_all.py` | fill a draft tracking workbook (high-conf / verify) + `Conflicts` tab |
| `merge_master.py` | build a combined per-analyst-year master with source + confidence |
| `social_pipeline.py` | query generation + legacy two-step social harvester |
| `stage1_*`–`stage3_*`, `run_all.py`, `make_master_list.py`, `config.py`, `utils.py` | original press-release pipeline |

## Data layout (you provide; git-ignored)

```
extel_pipeline_output/        # working outputs + SQLite cache
Agenda_RA_star_analysts/      # inputs: analyst list, tracking workbook, prior-year ranked list
```

Scripts resolve paths relative to the repo root and degrade gracefully if these folders
are absent. See each script's docstring for the exact columns expected.

## Security

- `.env` holds your API keys and is git-ignored — never commit it. Use `.env.example`.
- All data formats (`*.csv`, `*.xlsx`, `*.sqlite`, …) are git-ignored to keep research
  data and PII out of the public repository.

## License

Add a license (e.g. MIT) before publishing.
