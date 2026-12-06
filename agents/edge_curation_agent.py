#!/usr/bin/env python3
"""
edge_curation_agent.py  —  Web-based edge curation for sparse relationship types.

Targets competitor_of and joint_venture_with edges (the types that EDGAR/Wikidata
do not cover well).  For each firm pair, the agent searches the web and reads pages
to find credible evidence, then proposes edges via propose_edge().

NOTE: Scripts 10 and 11 already mine these types from local EDGAR text.
      This agent is COMPLEMENTARY — it uses web sources (press releases, news)
      to find evidence not in EDGAR filings.

HARD RULES (enforced in propose_edge):
  - source_url must be a real HTTP/HTTPS URL (regex-validated).
  - approved is always set to PENDING — the human sets it to Y or N.
  - valid_from must be a date string (YYYY-MM-DD); the leakage gate depends on it.

OUTPUTS:
    review/candidate_agent_edges.csv  (approved=PENDING; script 07 ignores until human sets Y)

USAGE:
    export NEO4J_PASSWORD=...
    export ANTHROPIC_API_KEY=sk-ant-...
    # Curate a specific pair:
    python agents/edge_curation_agent.py --src NVDA --tgt AMD --type competitor_of

    # Batch run on all pairs missing a given edge type (top 50 by KG degree):
    python agents/edge_curation_agent.py --batch --type joint_venture_with --limit 50
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import sys
import time
from datetime import date

import requests

try:
    import anthropic
except ImportError:
    print("[FATAL] pip install anthropic")
    sys.exit(1)

try:
    from bs4 import BeautifulSoup
    _BS4_AVAILABLE = True
except ImportError:
    _BS4_AVAILABLE = False
    print("[WARN] beautifulsoup4 not installed — fetch_page will return raw HTML. "
          "pip install beautifulsoup4 lxml", file=sys.stderr)

try:
    from neo4j import GraphDatabase
    _NEO4J_AVAILABLE = True
except ImportError:
    _NEO4J_AVAILABLE = False

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from agent_config import (
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
    UNIVERSE_CSV, CANDIDATE_CSV, CANDIDATE_COLS,
    EDGAR_DIR, SEC_UA, EDGE_TYPES,
    sec_sleep, ddg_sleep,
)

import pandas as pd

MODEL      = "claude-haiku-4-5"   # cheaper for batch runs
MAX_TURNS  = 10
MAX_TOKENS = 2048
TOOL_RESULT_CAP = 6_000
TARGET_TYPES = ["competitor_of", "joint_venture_with"]

_URL_RE = re.compile(r"^https?://[^\s]+\.[a-zA-Z]{2,}", re.I)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SYSTEM_PROMPT = (
    "You are a supply-chain research agent. For the firm pair given, search the web "
    "for direct evidence of a competitor_of or joint_venture_with relationship. "
    "Only call propose_edge when you have found a citable primary source (a press release, "
    "SEC filing, official announcement, or reputable news article). "
    "If you cannot find credible evidence after 3–4 searches, respond: 'No evidence found.' "
    "Never invent or guess URLs. Set valid_from to the date mentioned in the source, "
    "not today's date."
)

# ── Neo4j helper (for batch: find pairs missing edges) ────────────────────────
_driver = None

def _get_driver():
    global _driver
    if _driver is not None:
        return _driver
    if not _NEO4J_AVAILABLE or not NEO4J_PASSWORD:
        return None
    try:
        d = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        d.verify_connectivity()
        _driver = d
        return _driver
    except Exception:
        return None


def _pairs_missing_edges(edge_type: str, limit: int = 50) -> list[tuple[str, str]]:
    """Return (src, tgt) pairs from universe that have no existing edge of edge_type."""
    uni = pd.read_csv(UNIVERSE_CSV)
    tickers = uni["ticker"].dropna().astype(str).tolist()

    # Build set of existing edges from Neo4j (or skip if unavailable)
    existing: set[tuple[str, str]] = set()
    driver = _get_driver()
    if driver is not None:
        try:
            q = f"MATCH (a)-[r:{edge_type}]->(b) RETURN a.ticker AS s, b.ticker AS t"
            with driver.session() as s:
                for row in s.run(q):
                    existing.add((row["s"], row["t"]))
        except Exception:
            pass

    # Also check candidate_agent_edges.csv for already-proposed pairs
    if CANDIDATE_CSV.exists():
        try:
            df_cand = pd.read_csv(CANDIDATE_CSV)
            for _, row in df_cand.iterrows():
                if str(row.get("type", "")) == edge_type:
                    existing.add((str(row["from_ticker"]), str(row["to_ticker"])))
        except Exception:
            pass

    # Generate candidate pairs (symmetric — only add once per pair)
    pairs = []
    for i, a in enumerate(tickers):
        for b in tickers[i + 1:]:
            if (a, b) not in existing and (b, a) not in existing:
                pairs.append((a, b))
            if len(pairs) >= limit * 3:
                break
        if len(pairs) >= limit * 3:
            break

    # Prioritise pairs where both firms are high-degree (anchor firms likely to have JVs)
    degree: dict[str, int] = {}
    if driver is not None:
        try:
            with driver.session() as s:
                for row in s.run("MATCH (n:Company)-[r]-() RETURN n.ticker AS t, count(r) AS d"):
                    degree[row["t"]] = row["d"]
        except Exception:
            pass

    pairs.sort(key=lambda p: -(degree.get(p[0], 0) + degree.get(p[1], 0)))
    return pairs[:limit]


# ── Tool implementations ──────────────────────────────────────────────────────

def search_web(query: str) -> list[dict] | dict:
    """DuckDuckGo Instant Answer API — free, no key required."""
    ddg_sleep()
    try:
        r = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            headers={"User-Agent": "TCD-MSc-Research-Agent/1.0"},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        results = []
        for item in data.get("RelatedTopics", [])[:8]:
            if isinstance(item, dict) and item.get("FirstURL"):
                results.append({
                    "title":   item.get("Text", "")[:200],
                    "url":     item.get("FirstURL", ""),
                    "snippet": item.get("Text", "")[:300],
                })
        # Also include abstract if present
        if data.get("AbstractURL"):
            results.insert(0, {
                "title":   data.get("Heading", ""),
                "url":     data.get("AbstractURL", ""),
                "snippet": data.get("AbstractText", "")[:300],
            })
        return results if results else [{"info": "No results from DuckDuckGo for this query."}]
    except Exception as e:
        return {"error": str(e)}


def fetch_page(url: str, max_chars: int = 4000) -> str | dict:
    try:
        r = requests.get(
            url, timeout=15,
            headers={"User-Agent": "TCD-MSc-Research-Agent/1.0"},
        )
        r.raise_for_status()
        if _BS4_AVAILABLE:
            soup = BeautifulSoup(r.text, "lxml")
            for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
                tag.decompose()
            text = soup.get_text(" ", strip=True)
        else:
            # Rough strip without BS4
            text = re.sub(r"<[^>]+>", " ", r.text)
            text = re.sub(r"\s+", " ", text)
        return text[:max_chars]
    except Exception as e:
        return {"error": str(e)}


def query_edgar_local(ticker: str, keywords: str) -> list[dict] | dict:
    """Search local EDGAR text files already on disk (no network call)."""
    ticker_dir = EDGAR_DIR / ticker.upper()
    if not ticker_dir.exists():
        return [{"info": f"No local EDGAR filings for {ticker!r}."}]

    kw = [k.strip().lower() for k in keywords.split(",") if k.strip()]
    results = []
    for txt_file in sorted(ticker_dir.glob("*.txt"))[:20]:
        try:
            text = txt_file.read_text(errors="ignore")
            # Find windows around keyword matches
            for kw_term in kw:
                for m in re.finditer(re.escape(kw_term), text, re.I):
                    start = max(0, m.start() - 100)
                    end   = min(len(text), m.end() + 400)
                    results.append({
                        "file":    txt_file.name,
                        "ticker":  ticker,
                        "excerpt": text[start:end].replace("\n", " "),
                    })
                    if len(results) >= 10:
                        break
        except Exception:
            continue
        if len(results) >= 10:
            break
    return results if results else [{"info": f"No EDGAR text matches for {ticker!r} with {keywords!r}."}]


def propose_edge(
    from_ticker: str,
    to_ticker: str,
    type: str,
    source_url: str,
    valid_from: str,
    raw_quote: str,
    confidence: float = 0.7,
) -> str:
    # Validate edge type
    if type not in TARGET_TYPES:
        return f"ERROR: type must be one of {TARGET_TYPES} — not {type!r}"
    # Validate URL
    if not _URL_RE.match(source_url):
        return (
            "ERROR: source_url must be a real HTTP/HTTPS URL — provenance gate rejected. "
            f"Got: {source_url!r}"
        )
    # Validate date
    if not _DATE_RE.match(str(valid_from)):
        return f"ERROR: valid_from must be YYYY-MM-DD. Got: {valid_from!r}"
    # Validate tickers are in universe
    uni = pd.read_csv(UNIVERSE_CSV)
    uni_tickers = set(uni["ticker"].astype(str))
    if from_ticker not in uni_tickers:
        return f"ERROR: from_ticker {from_ticker!r} not in universe.csv"
    if to_ticker not in uni_tickers:
        return f"ERROR: to_ticker {to_ticker!r} not in universe.csv"

    # Clamp confidence
    confidence = max(0.0, min(1.0, float(confidence)))

    row = {
        "from_ticker":        from_ticker,
        "to_ticker":          to_ticker,
        "type":               type,
        "source_url":         source_url,
        "method":             "agent_web_search",
        "valid_from":         str(valid_from),
        "confidence":         round(confidence, 2),
        "raw_quote":          str(raw_quote)[:500],
        "review_only":        "True",
        "approved":           "PENDING",
        "needs_extra_review": "False",
        "counterparty_to_fill": "False",
    }

    is_new = not CANDIDATE_CSV.exists()
    with open(CANDIDATE_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CANDIDATE_COLS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)

    return (
        f"PROPOSED: {from_ticker} → {to_ticker} ({type}) | "
        f"confidence={confidence} | valid_from={valid_from} | "
        f"Awaiting human review in review/candidate_agent_edges.csv"
    )


# ── Tool schema ───────────────────────────────────────────────────────────────
TOOLS = [
    {
        "name": "search_web",
        "description": (
            "Search the web via DuckDuckGo for evidence of a relationship between two companies. "
            "Returns titles, URLs, and snippets. Use specific queries like "
            "'NVDA AMD competitor semiconductor 10-K'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": "Fetch and extract main text from a URL. Use to read a press release or article.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url":       {"type": "string"},
                "max_chars": {"type": "integer", "default": 4000},
            },
            "required": ["url"],
        },
    },
    {
        "name": "query_edgar_local",
        "description": (
            "Search local EDGAR filing text files (already on disk) for a ticker and keywords. "
            "Use for SEC filings. keywords: comma-separated."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker":   {"type": "string"},
                "keywords": {"type": "string", "description": "Comma-separated, e.g. 'joint venture,partnership'"},
            },
            "required": ["ticker", "keywords"],
        },
    },
    {
        "name": "propose_edge",
        "description": (
            "Propose a new relationship edge for human review. "
            "ONLY call this when you have a real source_url with direct evidence. "
            "Never invent URLs. The edge will be written to candidate_agent_edges.csv "
            "with approved=PENDING and will NOT be loaded into the graph until a human sets it to Y."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "from_ticker": {"type": "string"},
                "to_ticker":   {"type": "string"},
                "type": {
                    "type": "string",
                    "enum": TARGET_TYPES,
                },
                "source_url":  {"type": "string", "description": "Must be a real HTTP/HTTPS URL"},
                "valid_from":  {"type": "string", "description": "YYYY-MM-DD — date from the source, not today"},
                "raw_quote":   {"type": "string", "description": "Verbatim sentence(s) from the source that evidence the relationship"},
                "confidence":  {"type": "number", "default": 0.7, "description": "0.0–1.0"},
            },
            "required": ["from_ticker", "to_ticker", "type", "source_url", "valid_from", "raw_quote"],
        },
    },
]

TOOL_FNS: dict = {
    "search_web":         lambda i: search_web(i["query"]),
    "fetch_page":         lambda i: fetch_page(i["url"], i.get("max_chars", 4000)),
    "query_edgar_local":  lambda i: query_edgar_local(i["ticker"], i.get("keywords", "")),
    "propose_edge":       lambda i: propose_edge(**i),
}


# ── Agent loop ────────────────────────────────────────────────────────────────

def curate_pair(
    src: str, tgt: str, edge_type: str,
    client: anthropic.Anthropic,
    verbose: bool = False,
) -> str:
    prompt = (
        f"Search for evidence that {src} and {tgt} have a '{edge_type}' relationship. "
        f"Focus on the period 2020-01-01 to 2026-04-30. "
        f"If you find credible evidence, call propose_edge. "
        f"If not, say 'No evidence found.'"
    )
    messages: list[dict] = [{"role": "user", "content": prompt}]

    for turn in range(MAX_TURNS):
        resp = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
        )
        if verbose:
            print(f"  [turn {turn+1}] stop_reason={resp.stop_reason}", file=sys.stderr)

        if resp.stop_reason == "end_turn":
            for blk in resp.content:
                if hasattr(blk, "text"):
                    return blk.text
            return "(no text)"

        messages.append({"role": "assistant", "content": resp.content})
        tool_results = []
        for blk in resp.content:
            if blk.type != "tool_use":
                continue
            if verbose:
                print(f"  [tool] {blk.name}({json.dumps(blk.input)[:120]})", file=sys.stderr)
            result = TOOL_FNS[blk.name](blk.input)
            result_str = json.dumps(result, default=str)
            if len(result_str) > TOOL_RESULT_CAP:
                result_str = result_str[:TOOL_RESULT_CAP] + "... [truncated]"
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": blk.id,
                "content": result_str,
            })
        messages.append({"role": "user", "content": tool_results})

    return "(max iterations reached)"


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="Edge Curation Agent — web-based evidence for sparse edge types")
    ap.add_argument("--src",  help="Source ticker for single-pair mode")
    ap.add_argument("--tgt",  help="Target ticker for single-pair mode")
    ap.add_argument("--type", dest="edge_type", default="joint_venture_with",
                    choices=TARGET_TYPES, help="Edge type to search for")
    ap.add_argument("--batch", action="store_true",
                    help="Batch mode: auto-select pairs missing this edge type")
    ap.add_argument("--limit", type=int, default=20,
                    help="Number of pairs to try in batch mode (default: 20)")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[FATAL] ANTHROPIC_API_KEY not set.", file=sys.stderr)
        return 2

    client = anthropic.Anthropic(api_key=api_key)
    CANDIDATE_CSV.parent.mkdir(parents=True, exist_ok=True)

    if args.batch:
        pairs = _pairs_missing_edges(args.edge_type, limit=args.limit)
        if not pairs:
            print("[info] No pairs to curate.", file=sys.stderr)
            return 0
        print(f"[info] Running batch curation for {len(pairs)} pairs "
              f"(edge_type={args.edge_type})", file=sys.stderr)
        for idx, (src, tgt) in enumerate(pairs, 1):
            print(f"[{idx}/{len(pairs)}] {src} ↔ {tgt} ...", end=" ", file=sys.stderr, flush=True)
            result = curate_pair(src, tgt, args.edge_type, client, verbose=args.verbose)
            print(result[:80], file=sys.stderr)
            time.sleep(0.5)   # small courtesy pause between pairs
        print(f"\n[done] Proposals written to {CANDIDATE_CSV}", file=sys.stderr)
        return 0

    # Single-pair mode
    if not args.src or not args.tgt:
        print("[ERROR] Provide --src and --tgt, or use --batch.", file=sys.stderr)
        ap.print_help()
        return 1

    print(f"[info] Curating {args.src} ↔ {args.tgt} for {args.edge_type} ...", file=sys.stderr)
    result = curate_pair(args.src, args.tgt, args.edge_type, client, verbose=args.verbose)
    print(result)
    if CANDIDATE_CSV.exists():
        print(f"\n[info] Proposals at: {CANDIDATE_CSV}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
