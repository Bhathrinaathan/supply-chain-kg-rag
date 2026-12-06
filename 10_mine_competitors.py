#!/usr/bin/env python3
"""
10_mine_competitors.py  —  Mine competitor_of edges from 10-K/20-F competition sections.

Source: EDGAR filing texts already on disk in data/raw/edgar/<TICKER>/*.txt
Method: Locate competition-section windows (~1500 chars) around competition headings,
        then call the Claude API to extract named competitors (strict JSON-only output).
        Resolve names to universe tickers via the same resolver as 05_parse_apple.py.
        Emit symmetric, canonicalised competitor_of edges with full provenance.

OUTPUTS:
    data/raw/derived/competitor_hits.jsonl   (one record per extracted competitor pair)

USAGE:
    export ANTHROPIC_API_KEY=sk-ant-...
    python 10_mine_competitors.py [--universe config/universe.csv] [--edgar-dir data/raw/edgar]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

try:
    import anthropic
except ImportError:
    print("[FATAL] pip install anthropic")
    raise

COMPETITION_RE = re.compile(
    r"\b(Competition|Competitors|Competitive(?:\s+(?:Landscape|Environment|Strengths|Position))?)\b",
    re.IGNORECASE,
)
WINDOW = 1500        # chars on each side of the heading hit
MODEL  = "claude-haiku-4-5-20251001"  # fast + cheap for structured extraction

EXTRACT_PROMPT = """\
Below is an excerpt from a company's 10-K or 20-F filing competition section.
Return ONLY a JSON array of the named competitor company names explicitly mentioned.
Rules:
- Include only company names (not products, technologies, markets, or descriptions).
- Do not include the filing company itself.
- If no competitor companies are named, return [].
- No commentary. No markdown. Only the raw JSON array.

Excerpt:
{window}"""

SYMMETRIC = {"competitor_of"}


def build_name_index(uni: pd.DataFrame) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for _, r in uni.iterrows():
        ticker = str(r["ticker"])
        name = str(r["name"]) if not pd.isna(r["name"]) else ""
        if len(name) >= 4:
            pairs.append((name.lower(), ticker))
        aliases_raw = r.get("name_aliases")
        aliases = "" if pd.isna(aliases_raw) else str(aliases_raw)
        for a in filter(None, (x.strip() for x in aliases.split("|"))):
            if len(a) >= 4:
                pairs.append((a.lower(), ticker))
    return pairs


def resolve_ticker(name: str, index: list[tuple[str, str]]) -> str:
    s = name.lower()
    for idx_name, ticker in index:
        if re.search(r"\b" + re.escape(idx_name), s):
            return ticker
        if re.search(r"\b" + re.escape(s), idx_name):
            return ticker
    return ""


def canonicalise(from_t: str, to_t: str) -> tuple[str, str]:
    return tuple(sorted([from_t, to_t]))  # type: ignore[return-value]


def extract_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"&[a-zA-Z]+;|&#\d+;", " ", text)
    return re.sub(r"\s+", " ", text)


def get_competition_windows(text: str) -> list[str]:
    windows = []
    for m in COMPETITION_RE.finditer(text):
        start = max(0, m.start() - 200)
        end   = min(len(text), m.end() + WINDOW)
        windows.append(text[start:end])
    return windows


def call_llm(client: anthropic.Anthropic, window: str) -> list[str]:
    try:
        msg = client.messages.create(
            model=MODEL,
            max_tokens=512,
            messages=[{"role": "user", "content": EXTRACT_PROMPT.format(window=window[:3000])}],
        )
        raw = msg.content[0].text.strip()
        # Strip markdown code fences if present
        raw = re.sub(r"^```[a-z]*\n?|\n?```$", "", raw.strip())
        names = json.loads(raw)
        if isinstance(names, list):
            return [str(n) for n in names if n]
    except (json.JSONDecodeError, IndexError, anthropic.APIError) as e:
        pass  # malformed output or API error — skip window
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe",  type=Path, default=Path("config/universe.csv"))
    ap.add_argument("--edgar-dir", type=Path, default=Path("data/raw/edgar"))
    ap.add_argument("--out",       type=Path, default=Path("data/raw/derived/competitor_hits.jsonl"))
    ap.add_argument("--max-files", type=int,  default=0,
                    help="Limit filing files processed (0 = all, for testing)")
    args = ap.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[FATAL] ANTHROPIC_API_KEY not set.")
        return 2

    client   = anthropic.Anthropic(api_key=api_key)
    uni      = pd.read_csv(args.universe)
    index    = build_name_index(uni)
    universe_tickers = set(uni["ticker"].astype(str))

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Collect all submission metadata to get source_url per filing
    sub_cache: dict[str, dict] = {}  # ticker -> {accession: source_url}
    for ticker_dir in args.edgar_dir.iterdir():
        if not ticker_dir.is_dir():
            continue
        sub_f = ticker_dir / "submissions.json"
        if sub_f.exists():
            subs = json.loads(sub_f.read_text())
            recent = subs.get("filings", {}).get("recent", {})
            cik = subs.get("cik", "")
            for acc, date, doc in zip(
                recent.get("accessionNumber", []),
                recent.get("filingDate", []),
                recent.get("primaryDocument", []),
            ):
                acc_clean = acc.replace("-", "")
                url = (f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                       f"{acc_clean}/{doc}")
                sub_cache.setdefault(ticker_dir.name, {})[acc_clean] = {
                    "url": url, "date": date}

    n_hits = n_pairs = 0
    processed_files = 0
    seen_edges: set[tuple[str, str]] = set()  # deduplicate

    with open(args.out, "w") as out_f:
        for ticker_dir in sorted(args.edgar_dir.iterdir()):
            if not ticker_dir.is_dir():
                continue
            ticker = ticker_dir.name
            txt_files = sorted(ticker_dir.glob("*.txt"))
            if not txt_files:
                continue

            for txt_f in txt_files:
                if args.max_files and processed_files >= args.max_files:
                    break
                acc = txt_f.stem
                filing_meta = (sub_cache.get(ticker) or {}).get(acc, {})
                source_url  = filing_meta.get("url", f"data/raw/edgar/{ticker}/{txt_f.name}")
                filing_date = filing_meta.get("date", "")

                raw = txt_f.read_text(errors="replace")
                text = extract_text(raw)
                windows = get_competition_windows(text)
                if not windows:
                    continue

                for window in windows:
                    names = call_llm(client, window)
                    time.sleep(0.1)  # basic rate courtesy
                    for name in names:
                        comp_ticker = resolve_ticker(name, index)
                        # Confidence: 0.7 if both in universe, 0.4 if competitor is off-universe
                        conf = 0.7 if comp_ticker and comp_ticker in universe_tickers else 0.4
                        from_t, to_t = canonicalise(ticker, comp_ticker or name)
                        edge_key = (from_t, to_t)
                        if edge_key in seen_edges:
                            continue
                        if from_t == to_t:
                            continue
                        seen_edges.add(edge_key)
                        # Find the sentence(s) containing the name for raw_quote
                        quote = ""
                        for sent in re.split(r"[.!?]", window):
                            if re.search(re.escape(name[:20]), sent, re.IGNORECASE):
                                quote = sent.strip()[:400]
                                break
                        out_f.write(json.dumps({
                            "from_ticker": from_t, "to_ticker": to_t,
                            "type": "competitor_of",
                            "discloser_ticker": ticker,
                            "competitor_name": name,
                            "competitor_ticker": comp_ticker,
                            "source_url": source_url,
                            "method": "edgar_competition",
                            "valid_from": filing_date,
                            "confidence": conf,
                            "raw_quote": quote,
                            "review_only": True,
                        }) + "\n")
                        n_pairs += 1
                n_hits += len(windows)
                processed_files += 1

            if args.max_files and processed_files >= args.max_files:
                break

        print(f"[done] Processed {processed_files} filing files, "
              f"{n_hits} competition windows, {n_pairs} unique competitor pairs.")
        print(f"       -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
