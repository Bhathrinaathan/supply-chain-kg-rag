"""
agent_config.py  —  Shared configuration for KG Query and Edge Curation agents.
"""
from __future__ import annotations
import os
import pathlib
import time

# ── Paths (relative to repo root; agents run from there) ─────────────────────
REPO_ROOT      = pathlib.Path(__file__).parent.parent
PRICES_DIR     = REPO_ROOT / "data" / "raw" / "prices"
FILINGS_PATH   = REPO_ROOT / "data" / "raw" / "edgar" / "concentration_hits.jsonl"
EDGAR_DIR      = REPO_ROOT / "data" / "raw" / "edgar"
UNIVERSE_CSV   = REPO_ROOT / "config" / "universe.csv"
CANDIDATE_CSV  = REPO_ROOT / "review" / "candidate_agent_edges.csv"  # agent proposals only

# ── Env vars ──────────────────────────────────────────────────────────────────
NEO4J_URI      = "bolt://localhost:7687"
NEO4J_USER     = "neo4j"
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
SEC_UA         = {"User-Agent": os.environ.get("SEC_USER_AGENT", "TCD-MSc-Research-Agent/1.0")}

# ── Edge types (schema-locked) ────────────────────────────────────────────────
EDGE_TYPES = [
    "supplier_of", "customer_of", "competitor_of", "partner_of",
    "joint_venture_with", "subsidiary_of", "parent_of",
]

# ── Rate-limit helpers ────────────────────────────────────────────────────────
def sec_sleep() -> None:
    time.sleep(0.12)   # SEC: max 10 req/s

def ddg_sleep() -> None:
    time.sleep(1.2)    # DuckDuckGo: conservative

# ── CSV columns (must match review/candidate_edges.csv exactly) ───────────────
CANDIDATE_COLS = [
    "from_ticker", "to_ticker", "type", "source_url", "method",
    "valid_from", "confidence", "raw_quote", "review_only",
    "approved", "needs_extra_review", "counterparty_to_fill",
]
