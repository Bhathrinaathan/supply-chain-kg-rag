#!/usr/bin/env python3
"""
kg_query_agent.py  —  Conversational query agent over the supply-chain knowledge graph.

Accepts a natural-language question, calls Neo4j / price-parquet / filing tools, and
returns a sourced answer.  Read-only: no tool writes to the graph.

TOOLS EXPOSED TO THE LLM:
    run_cypher        — arbitrary Cypher on the Neo4j graph
    get_relationships — convenience hop traversal for a ticker
    get_price_window  — price series around an event date
    get_company_info  — company node attributes (name, sector, CIK, QID, degree)
    search_filings    — keyword search over concentration_hits.jsonl

USAGE:
    export NEO4J_PASSWORD=...
    export ANTHROPIC_API_KEY=sk-ant-...
    python agents/kg_query_agent.py "Which firms are direct suppliers of TSMC?"

    # Interactive loop:
    python agents/kg_query_agent.py --interactive

FALLBACK:
    If Neo4j is unavailable, the agent falls back to the NetworkX pickle
    (kg/networkx_export.gpickle) for graph queries and answers accordingly.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import pandas as pd

# ── Optional imports (graceful degradation) ───────────────────────────────────
try:
    import anthropic
except ImportError:
    print("[FATAL] pip install anthropic")
    sys.exit(1)

try:
    from neo4j import GraphDatabase
    _NEO4J_AVAILABLE = True
except ImportError:
    _NEO4J_AVAILABLE = False

try:
    import networkx as nx
    _NX_AVAILABLE = True
except ImportError:
    _NX_AVAILABLE = False

# ── Config ────────────────────────────────────────────────────────────────────
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from agent_config import (
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
    PRICES_DIR, FILINGS_PATH, REPO_ROOT, EDGE_TYPES,
)

MODEL      = "claude-sonnet-4-6"
MAX_TURNS  = 12
MAX_TOKENS = 4096
# Cap tool output returned to the model (avoid very large graph dumps)
TOOL_RESULT_CAP = 10_000

SYSTEM_PROMPT = f"""You are a research assistant with read-only access to a supply-chain
knowledge graph covering ~149 semiconductor, hardware and automotive firms.

Graph schema: 7 edge types — {', '.join(EDGE_TYPES)}.
Edges carry: source_url, valid_from, method, confidence, raw_quote.
Time window: 2020-01-01 to 2026-04-30.

When answering:
- Always cite source_url from retrieved edges or filings.
- State when data is sparse or absent (do not invent relationships).
- For price analysis note that returns are relative to raw close prices.
- Use run_cypher for complex traversals; use helper tools for common patterns.
"""

# ── Neo4j / NetworkX driver setup ────────────────────────────────────────────
_driver = None
_nx_graph = None

def _get_driver():
    global _driver
    if _driver is not None:
        return _driver
    if not _NEO4J_AVAILABLE:
        return None
    if not NEO4J_PASSWORD:
        return None
    try:
        d = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        d.verify_connectivity()
        _driver = d
        return _driver
    except Exception:
        return None

def _get_nx_graph():
    global _nx_graph
    if _nx_graph is not None:
        return _nx_graph
    if not _NX_AVAILABLE:
        return None
    gpickle = REPO_ROOT / "kg" / "networkx_export.gpickle"
    if not gpickle.exists():
        return None
    import pickle
    with open(gpickle, "rb") as f:
        _nx_graph = pickle.load(f)
    return _nx_graph

# ── Tool implementations ──────────────────────────────────────────────────────

def run_cypher(query: str) -> list[dict] | dict:
    driver = _get_driver()
    if driver is None:
        return {"error": "Neo4j unavailable. Use get_relationships for graph traversal (NetworkX fallback)."}
    try:
        with driver.session() as s:
            return [r.data() for r in s.run(query)]
    except Exception as e:
        return {"error": str(e)}


def get_relationships(ticker: str, edge_type: str | None = None,
                      hops: int = 1, direction: str = "both") -> list[dict] | dict:
    # Try Neo4j first
    driver = _get_driver()
    if driver is not None:
        type_filter = f":{edge_type}" if edge_type else ""
        if direction == "out":
            pattern = f"(a {{ticker:$t}})-[r{type_filter}*1..{hops}]->(b)"
        elif direction == "in":
            pattern = f"(a {{ticker:$t}})<-[r{type_filter}*1..{hops}]-(b)"
        else:
            pattern = f"(a {{ticker:$t}})-[r{type_filter}*1..{hops}]-(b)"
        q = (
            f"MATCH {pattern} "
            "RETURN a.ticker AS src, type(r[-1]) AS rel, b.ticker AS tgt, "
            "b.name AS tgt_name, r[-1].valid_from AS valid_from, "
            "r[-1].source_url AS source_url, r[-1].confidence AS confidence "
            "LIMIT 200"
        )
        try:
            with driver.session() as s:
                return [r.data() for r in s.run(q, t=ticker)]
        except Exception:
            pass  # fall through to NetworkX

    # NetworkX fallback
    G = _get_nx_graph()
    if G is None:
        return {"error": "Neither Neo4j nor NetworkX graph is available."}

    results = []
    if ticker not in G.nodes:
        return {"error": f"Ticker {ticker!r} not found in graph."}

    for src, tgt, data in G.edges(data=True):
        if edge_type and data.get("type") != edge_type:
            continue
        if src == ticker or tgt == ticker:
            results.append({
                "src": src, "rel": data.get("type"), "tgt": tgt,
                "valid_from": data.get("valid_from"),
                "source_url": data.get("source_url"),
                "confidence": data.get("confidence"),
            })
    return results[:200]


def get_company_info(ticker: str) -> dict:
    driver = _get_driver()
    if driver is not None:
        try:
            with driver.session() as s:
                rows = list(s.run(
                    "MATCH (n:Company {ticker:$t}) "
                    "OPTIONAL MATCH (n)-[r]-() "
                    "RETURN n, count(r) AS degree",
                    t=ticker,
                ))
            if rows:
                node = dict(rows[0]["n"])
                node["degree"] = rows[0]["degree"]
                return node
        except Exception:
            pass

    G = _get_nx_graph()
    if G and ticker in G.nodes:
        info = dict(G.nodes[ticker])
        info["degree"] = G.degree(ticker)
        return info
    return {"error": f"Company {ticker!r} not found."}


def get_price_window(ticker: str, event_date: str,
                     before: int = 10, after: int = 10) -> list[dict] | dict:
    # Try adjusted file first, then raw
    for suffix in ("__adjusted", "__raw"):
        path = PRICES_DIR / f"{ticker}{suffix}.parquet"
        if path.exists():
            break
    else:
        return {"error": f"No price file found for ticker {ticker!r} in {PRICES_DIR}"}

    try:
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index)
        # yfinance parquets have multi-level columns like ('Close', 'NVDA') — flatten to first level
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
        # Find the close column (handles 'Close', 'Adj Close', 'close')
        close_col = next(
            (c for c in df.columns if str(c).lower() in ("adj close", "close")),
            df.columns[0],
        )
        ed = pd.Timestamp(event_date)
        raw = df[[close_col]].loc[
            ed - pd.Timedelta(days=before * 3): ed + pd.Timedelta(days=after * 3)
        ]
        if raw.empty:
            return {"error": f"No price data for {ticker!r} around {event_date}"}
        idx = raw.index.searchsorted(ed)
        start = max(0, idx - before)
        end   = min(len(raw), idx + after + 1)
        window = raw.iloc[start:end].rename(columns={close_col: "close"}).copy()
        window["return_pct"] = window["close"].pct_change().mul(100).round(4)
        return (
            window.reset_index()
            .rename(columns={"index": "date", "Date": "date"})
            [["date", "close", "return_pct"]]
            .to_dict("records")
        )
    except Exception as e:
        return {"error": str(e)}


def search_filings(ticker: str, keywords: str) -> list[dict] | dict:
    if not FILINGS_PATH.exists():
        return {"error": f"Filings file not found: {FILINGS_PATH}"}
    kw = [k.strip().lower() for k in keywords.split(",") if k.strip()]
    results = []
    try:
        with open(FILINGS_PATH) as f:
            for line in f:
                rec = json.loads(line)
                if rec.get("discloser_ticker", "").upper() != ticker.upper():
                    continue
                quote = rec.get("raw_quote", "").lower()
                if kw and not any(k in quote for k in kw):
                    continue
                results.append({
                    "ticker":       rec.get("discloser_ticker"),
                    "form":         rec.get("form"),
                    "filing_date":  rec.get("filing_date"),
                    "source_url":   rec.get("source_url"),
                    "raw_quote":    rec.get("raw_quote", "")[:300],
                })
                if len(results) >= 20:
                    break
    except Exception as e:
        return {"error": str(e)}
    return results if results else [{"info": f"No matching filings for {ticker!r} with keywords {keywords!r}"}]


# ── Tool schema ───────────────────────────────────────────────────────────────
TOOLS = [
    {
        "name": "run_cypher",
        "description": (
            "Run an arbitrary read-only Cypher query on the Neo4j knowledge graph. "
            "Use for custom traversals not covered by other tools. "
            "Returns list of records or an error dict."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Cypher query string."}},
            "required": ["query"],
        },
    },
    {
        "name": "get_relationships",
        "description": (
            "Get relationships for a ticker. "
            f"edge_type (optional): {' | '.join(EDGE_TYPES)} — omit for all types. "
            "hops (1–3): hop depth. "
            "direction: 'out' | 'in' | 'both' (default both). "
            "Returns edges with source_url and valid_from."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker":    {"type": "string"},
                "edge_type": {"type": "string"},
                "hops":      {"type": "integer", "default": 1},
                "direction": {"type": "string", "enum": ["out", "in", "both"], "default": "both"},
            },
            "required": ["ticker"],
        },
    },
    {
        "name": "get_company_info",
        "description": "Get company metadata from the KG: name, country, CIK, QID, sector, degree (number of edges).",
        "input_schema": {
            "type": "object",
            "properties": {"ticker": {"type": "string"}},
            "required": ["ticker"],
        },
    },
    {
        "name": "get_price_window",
        "description": (
            "Get adjusted closing prices for a ticker in a window around an event date. "
            "Returns date, close, return_pct per trading day."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker":     {"type": "string"},
                "event_date": {"type": "string", "description": "YYYY-MM-DD"},
                "before":     {"type": "integer", "default": 10, "description": "Trading days before event"},
                "after":      {"type": "integer", "default": 10, "description": "Trading days after event"},
            },
            "required": ["ticker", "event_date"],
        },
    },
    {
        "name": "search_filings",
        "description": (
            "Search concentration_hits.jsonl for 8-K / 10-K sentences about a ticker. "
            "keywords: comma-separated terms to match in the raw_quote field (case-insensitive). "
            "Leave keywords empty to return all filings for the ticker."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ticker":   {"type": "string"},
                "keywords": {"type": "string", "description": "Comma-separated keywords, e.g. 'supplier,concentration'"},
            },
            "required": ["ticker", "keywords"],
        },
    },
]

TOOL_FNS: dict = {
    "run_cypher":        lambda i: run_cypher(i["query"]),
    "get_relationships": lambda i: get_relationships(**i),
    "get_company_info":  lambda i: get_company_info(i["ticker"]),
    "get_price_window":  lambda i: get_price_window(**i),
    "search_filings":    lambda i: search_filings(i["ticker"], i.get("keywords", "")),
}

# ── Agent loop ────────────────────────────────────────────────────────────────

def ask(question: str, client: anthropic.Anthropic, verbose: bool = False) -> str:
    messages: list[dict] = [{"role": "user", "content": question}]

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
            # Extract text from last message
            for blk in resp.content:
                if hasattr(blk, "text"):
                    return blk.text
            return "(no text in response)"

        # Process tool calls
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

    return "(max iterations reached — partial answer may be in earlier turns)"


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="KG Query Agent — natural-language over the supply-chain graph")
    ap.add_argument("question", nargs="*", help="Question to ask (omit for --interactive mode)")
    ap.add_argument("--interactive", "-i", action="store_true", help="Interactive REPL")
    ap.add_argument("--verbose", "-v", action="store_true", help="Show tool calls on stderr")
    args = ap.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[FATAL] ANTHROPIC_API_KEY not set.", file=sys.stderr)
        return 2

    client = anthropic.Anthropic(api_key=api_key)

    # Connectivity check
    driver = _get_driver()
    if driver is None:
        nx_g = _get_nx_graph()
        if nx_g is None:
            print("[WARN] Neo4j unavailable and no NetworkX pickle found. Graph queries will fail.",
                  file=sys.stderr)
        else:
            print(f"[info] Neo4j unavailable; using NetworkX fallback "
                  f"({nx_g.number_of_nodes()} nodes, {nx_g.number_of_edges()} edges).",
                  file=sys.stderr)
    else:
        print("[info] Neo4j connected.", file=sys.stderr)

    if args.interactive:
        print("KG Query Agent — type your question (Ctrl-D to exit)\n", file=sys.stderr)
        try:
            while True:
                try:
                    q = input("Q: ").strip()
                except EOFError:
                    break
                if not q:
                    continue
                answer = ask(q, client, verbose=args.verbose)
                print(f"\nA: {answer}\n")
        except KeyboardInterrupt:
            pass
        return 0

    question = " ".join(args.question).strip()
    if not question:
        question = "Which firms are direct suppliers of TSMC, and what do their prices look like?"

    answer = ask(question, client, verbose=args.verbose)
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
