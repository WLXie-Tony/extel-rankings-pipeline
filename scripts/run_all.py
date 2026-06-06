"""
run_all.py — pipeline runner.

Stages:
  1   Anthropic web search + article fetch -> search_candidates.csv
  1b  PDF text extraction for PDFs found in stage 1
  2   DeepSeek text extraction             -> ocr_raw_results.jsonl
  3   Consolidate + dedupe                 -> analyst_level_records.csv,
                                              roster_candidates.csv, etc.

Usage:
    python run_all.py                # run 1, 1b, 2, 3
    python run_all.py --stage 1
    python run_all.py --stage 1b
    python run_all.py --stage 2
    python run_all.py --stage 3
    python run_all.py --pass2        # discover new brokers + rerun
"""

import argparse

from config import assert_keys, OCR_RAW_FILE
import stage1_search_discovery
import stage1b_pdf_extract
import stage2_extract
import stage3_consolidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="0",
                        help="0 = run all, 1|1b|2|3 = single stage")
    parser.add_argument("--pass2", action="store_true",
                        help="Re-run after harvesting new broker names")
    args = parser.parse_args()

    assert_keys()

    # Stage keys match the file names (1, 1b, 2, 3).
    stages = {
        "1":  ("Anthropic web search + fetch", stage1_search_discovery.run),
        "1b": ("PDF text extraction",          stage1b_pdf_extract.run),
        "2":  ("DeepSeek text extract",        stage2_extract.run),
        "3":  ("Consolidate + dedupe",         stage3_consolidate.run),
    }

    if args.pass2:
        extras = stage1_search_discovery.discover_extra_brokers_from_ocr(
            OCR_RAW_FILE
        )
        print(f"\nPass-2: discovered {len(extras)} new brokerages:")
        for b in extras:
            print(f"  - {b}")
        if extras:
            stage1_search_discovery.run(extra_brokers=extras)
            stage1b_pdf_extract.run()
            stage2_extract.run()
            stage3_consolidate.run()
        return

    if args.stage == "0":
        for k in ["1", "1b", "2", "3"]:
            name, fn = stages[k]
            print(f"\n{'='*60}\nSTAGE {k}: {name}\n{'='*60}")
            fn()
    else:
        if args.stage not in stages:
            raise SystemExit(f"Unknown stage: {args.stage}. "
                             f"Valid: {list(stages.keys())}")
        name, fn = stages[args.stage]
        print(f"\n{'='*60}\nSTAGE {args.stage}: {name}\n{'='*60}")
        fn()


if __name__ == "__main__":
    main()
