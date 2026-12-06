#!/usr/bin/env python3
"""
11_mine_partners.py  —  Mine partner_of / joint_venture_with edges from 10-K/20-F text.

Pass 1 (10-K/20-F on disk): keyword-locate JV / partnership language; call Claude to
extract named counterparties; resolve to universe tickers; emit typed, canonicalised,
provenance-bearing edges with review_only=True.

Pass 2 (8-K Item 1.01, anchor firms only): optionally fetch 8-K filings for the 10
anchor firms and run the same extraction. Skipped if --skip-8k flag is set.

OUTPUTS:
    data/raw/derived/partner_hits.jsonl

USAGE:
    export ANTHROPIC_API_KEY=sk-ant-...
    python 11_mine_partners.py [--universe config/universe.csv] [--skip-8k]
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
import requests

try:
    import anthropic
except ImportError:
    print("[FATAL] pip install anthropic")
    raise

MODEL = "claude-haiku-4-5-20251001"
WINDOW = 1500

JV_KEYWORDS = re.compile(
    r"\b(joint\s+venture|strategic\s+partnership|collaboration\s+agreement|"
    r"alliance\s+with|partnership\s+with|entered\s+into\s+a\s+(?:joint|partnership|alliance))\b",
    re.IGNORECASE,
)

JV_TRIGGER = re.compile(r"\bjoint\s+venture\b", re.IGNORECASE)

EXTRACT_PROMPT = """\
Below is an excerpt from a company's SEC filing.
Return ONLY a JSON object with two keys:
  "edge_type": either "joint_venture_with" or "partner_of"
  "companies": a list of named counterparty company names explicitly mentioned in a JV or partnership context.

Rules:
- "joint_venture_with" if the language explicitly mentions a joint venture, JV, or jointly-owned entity.
- "partner_of" for strategic partnerships, collaboration agreements, alliances, licensing partnerships.
- Include only company names (not products, technologies, or generic descriptions).
- Do not include the filing company itself.
- If no counterparty companies are named, return {{"edge_type": "partner_of", "companies": []}}.
- No commentary. No markdown. Only the raw JSON object.

Excerpt:
{window}"""

SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "TCD MSc Research muthurab@tcd.ie")
HEADERS = {"User-Agent": SEC_USER_AGENT}
RATE_PAUSE = 0.15

ANCHOR_FIRMS = ["TSLA", "FLEX", "DELL", "SNPS", "CDNS", "MGA", "HMC", "HPQ", "RACE", "FR.PA"]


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


def canonicalise(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted([a, b]))  # type: ignore[return-value]


def extract_text(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw)
    text = re.sub(r"&[a-zA-Z]+;|&#\d+;", " ", text)
    return re.sub(r"\s+", " ", text)


def get_jv_windows(text: str) -> list[str]:
    windows = []
    for m in JV_KEYWORDS.finditer(text):
        start = max(0, m.start() - 200)
        end   = min(len(text), m.end() + WINDOW)
        windows.append(text[start:end])
    return windows


def call_llm(client: anthropic.Anthropic, window: str) -> tuple[str, list[str]]:
    """Returns (edge_type, [company_names])."""
    try:
        msg = client.messages.create(
            model=MODEL,
            max_tokens=512,
            messages=[{"role": "user", "content": EXTRACT_PROMPT.format(window=window[:3000])}],
        )
        raw = msg.content[0].text.strip()
        raw = re.sub(r"^```[a-z]*\n?|\n?```$", "", raw.strip())
        result = json.loads(raw)
        if isinstance(result, dict):
            etype = result.get("edge_type", "partner_of")
            companies = [str(c) for c in result.get("companies", []) if c]
            return etype, companies
    except (json.JSONDecodeError, IndexError, anthropic.APIError):
        pass
    return "partner_of", []


def fetch_8k_text(cik: str, ticker: str) -> list[dict]:
    """Fetch recent 8-K Item 1.01 filings for an anchor firm."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    r = requests.get(url, headers=HEADERS, timeout=30)
    if r.status_code != 200:
        return []
    recent = r.json().get("filings", {}).get("recent", {})
    out = []
    for form, date, acc, doc in zip(
        recent.get("form", []), recent.get("filingDate", []),
        recent.get("accessionNumber", []), recent.get("primaryDocument", [])
    ):
        if form != "8-K":
            continue
        if date < "2020-01-01":
            continue
        acc_clean = acc.replace("-", "")
        file_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_clean}/{doc}"
        r2 = requests.get(file_url, headers=HEADERS, timeout=30)
        time.sleep(RATE_PAUSE)
        if r2.status_code != 200:
            continue
        text = extract_text(r2.text)
        # Only keep filings that mention Item 1.01 (material agreement)
        if re.search(r"item\s+1\.01", text, re.IGNORECASE):
            out.append({"text": text, "url": file_url, "date": date})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe",  type=Path, default=Path("config/universe.csv"))
    ap.add_argument("--edgar-dir", type=Path, default=Path("data/raw/edgar"))
    ap.add_argument("--out",       type=Path, default=Path("data/raw/derived/partner_hits.jsonl"))
    ap.add_argument("--skip-8k",   action="store_true", help="Skip optional 8-K pass for anchor firms")
    ap.add_argument("--max-files", type=int, default=0, help="Limit files (0=all, for testing)")
    args = ap.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[FATAL] ANTHROPIC_API_KEY not set.")
        return 2

    client  = anthropic.Anthropic(api_key=api_key)
    uni     = pd.read_csv(args.universe)
    index   = build_name_index(uni)
    cik_map = {str(r["ticker"]): str(r.get("cik","")) for _, r in uni.iterrows()}

    args.out.parent.mkdir(parents=True, exist_ok=True)

    # Load submission metadata for source URLs
    sub_cache: dict[str, dict] = {}
    for ticker_dir in args.edgar_dir.iterdir():
        if not ticker_dir.is_dir():
            continue
        sub_f = ticker_dir / "submissions.json"
        if sub_f.exists():
            subs = json.loads(sub_f.read_text())
            cik = subs.get("cik", "")
            recent = subs.get("filings", {}).get("recent", {})
            for acc, date, doc in zip(
                recent.get("accessionNumber", []),
                recent.get("filingDate", []),
                recent.get("primaryDocument", []),
            ):
                acc_clean = acc.replace("-", "")
                sub_cache.setdefault(ticker_dir.name, {})[acc_clean] = {
                    "url": f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_clean}/{doc}",
                    "date": date,
                }

    n_pairs = n_windows = 0
    processed = 0
    seen: set[tuple[str, str]] = set()

    with open(args.out, "w") as out_f:

        def emit(from_t: str, to_t: str, etype: str, name: str, ticker: str,
                 source_url: str, filing_date: str, window: str) -> None:
            nonlocal n_pairs
            f, t = canonicalise(from_t, to_t)
            if f == t or (f, t) in seen:
                return
            seen.add((f, t))
            comp_ticker = resolve_ticker(name, index)
            conf = 0.7 if comp_ticker else 0.4
            # Find raw_quote sentence
            quote = ""
            for sent in re.split(r"[.!?]", window):
                if re.search(re.escape(name[:20]), sent, re.IGNORECASE):
                    quote = sent.strip()[:400]
                    break
            out_f.write(json.dumps({
                "from_ticker": f, "to_ticker": t, "type": etype,
                "discloser_ticker": ticker, "partner_name": name,
                "partner_ticker": comp_ticker,
                "source_url": source_url, "method": "edgar_partnership",
                "valid_from": filing_date, "confidence": conf,
                "raw_quote": quote, "review_only": True,
            }) + "\n")
            n_pairs += 1

        # Pass 1: 10-K/20-F texts on disk
        for ticker_dir in sorted(args.edgar_dir.iterdir()):
            if not ticker_dir.is_dir():
                continue
            ticker = ticker_dir.name
            for txt_f in sorted(ticker_dir.glob("*.txt")):
                if args.max_files and processed >= args.max_files:
                    break
                acc = txt_f.stem
                meta = (sub_cache.get(ticker) or {}).get(acc, {})
                source_url  = meta.get("url", f"data/raw/edgar/{ticker}/{txt_f.name}")
                filing_date = meta.get("date", "")
                text = extract_text(txt_f.read_text(errors="replace"))
                windows = get_jv_windows(text)
                for window in windows:
                    etype, companies = call_llm(client, window)
                    time.sleep(0.1)
                    n_windows += 1
                    for name in companies:
                        comp_ticker = resolve_ticker(name, index) or name
                        emit(ticker, comp_ticker, etype, name, ticker,
                             source_url, filing_date, window)
                processed += 1
            if args.max_files and processed >= args.max_files:
                break

        print(f"[pass1] 10-K/20-F: {processed} files, {n_windows} JV windows, {n_pairs} pairs")

        # Pass 2: 8-K Item 1.01 for anchor firms (optional)
        if not args.skip_8k:
            print("[pass2] Fetching 8-K filings for anchor firms ...")
            for ticker in ANCHOR_FIRMS:
                cik = cik_map.get(ticker, "").lstrip("0")
                if not cik:
                    print(f"  [skip] {ticker} — no CIK")
                    continue
                filings = fetch_8k_text(cik, ticker)
                print(f"  {ticker}: {len(filings)} 8-K Item 1.01 filings")
                for filing in filings:
                    windows = get_jv_windows(filing["text"])
                    for window in windows:
                        etype, companies = call_llm(client, window)
                        time.sleep(0.1)
                        for name in companies:
                            comp_ticker = resolve_ticker(name, index) or name
                            emit(ticker, comp_ticker, etype, name, ticker,
                                 filing["url"], filing["date"], window)

    print(f"\n[done] {n_pairs} unique partner/JV pairs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
