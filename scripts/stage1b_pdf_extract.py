"""
stage2b_pdf_extract.py

For any URL in search_candidates.csv that looks like a PDF, download
the PDF and extract real text with pypdf. Replace the `text` and
`text_len` columns. Unconditional re-fetch — safer than trusting prior
cached binary garbage.
"""

import io
import pandas as pd
from pathlib import Path

from config import SEARCH_CANDIDATES
from utils import (
    init_cache, cache_key, cache_get, cache_put,
    safe_get, clean_text, safe_to_csv,
)

try:
    import pypdf
except ImportError:
    raise SystemExit("pypdf is required. Run:  pip install pypdf")


def is_pdf_url(url):
    u = str(url).lower()
    return ".pdf" in u or "/pdf/" in u


def extract_pdf_text(url, conn, force=False):
    ck = cache_key("pdf_text_v2", url)
    if not force:
        cached = cache_get(conn, ck)
        if cached is not None and cached.get("text"):
            return cached["text"]

    r = safe_get(url, timeout=30)
    if r is None or r.status_code != 200 or len(r.content) < 1000:
        cache_put(conn, ck, {"text": ""})
        return ""

    # Hard check the bytes really start with %PDF
    if not r.content[:5].startswith(b"%PDF"):
        # Not actually a PDF (likely an HTML landing page)
        cache_put(conn, ck, {"text": ""})
        return ""

    try:
        reader = pypdf.PdfReader(io.BytesIO(r.content))
        pages = []
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")
        text = clean_text(" ".join(pages))[:40000]
    except Exception as e:
        print(f"     [pdf parse error] {e}")
        text = ""

    cache_put(conn, ck, {"text": text})
    return text


def run():
    conn = init_cache()
    if not Path(SEARCH_CANDIDATES).exists():
        print(f"Missing {SEARCH_CANDIDATES}. Run stage 2 first.")
        return

    df = pd.read_csv(SEARCH_CANDIDATES)
    print(f"Loaded {len(df)} rows.")

    pdf_mask = df["url"].apply(is_pdf_url)
    targets = df[pdf_mask]
    print(f"PDF URLs found: {len(targets)}")

    if len(targets) == 0:
        print("No PDFs to process.")
        return

    n_ok = 0
    for idx, row in targets.iterrows():
        url = row["url"]
        print(f"  -> {url[:110]}")
        text = extract_pdf_text(url, conn, force=True)
        df.at[idx, "text"] = text
        df.at[idx, "text_len"] = len(text)
        print(f"     extracted {len(text)} chars")
        if len(text) > 500:
            n_ok += 1

    safe_to_csv(df, SEARCH_CANDIDATES)
    print(f"\nUpdated {SEARCH_CANDIDATES}")
    print(f"Successful PDF extractions (>500 chars): {n_ok}/{len(targets)}")
    print(f"Total usable rows now: {(df['text_len'] > 500).sum()}/{len(df)}")


if __name__ == "__main__":
    run()