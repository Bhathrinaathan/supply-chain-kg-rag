# CLAUDE.md — Data-Collection Pipeline Runbook (KT for Claude Code)

> Feed this file to the Claude Code CLI in the repo root (it is auto-loaded as `CLAUDE.md`).
> It gives you the project context and the exact, source-grounded fixes for every error these
> scripts can throw. **You assist; the human decides.** Never bypass a hard gate, never invent
> data or provenance, and never broaden scope. Per TCD AI-use policy, every artifact you
> generate (edges, triples, code) must be human-reviewed before it is used.

---

## 1. What this pipeline builds

A relationship-aware knowledge graph + price/event dataset for an M.Sc. dissertation:
*relationship-aware RAG (+RAFT) for stock-market impact analysis*. The dataset itself is a
stated contribution, so **provenance and correctness matter more than coverage or speed.**

- **Universe:** technology-hardware → semiconductor → automotive value chain, US + EU + key
  Asian ADRs, ~250–350 firms. Chosen for relationship density, NOT market-cap breadth.
- **Time window:** 2020-01-01 → 2026-04-30 (labelling cutoff). Prices start 2019-06-01 for the
  60-day rolling-volatility baseline.
- **KG schema:** strict 7 edge types only — `supplier_of`, `customer_of`, `competitor_of`,
  `partner_of`, `joint_venture_with`, `subsidiary_of`, `parent_of`. Do not invent new types;
  anything that doesn't fit is dropped or escalated to the human.
- **Storage:** Neo4j Community Edition (local) + a NetworkX mirror as fallback.
- **Language:** English-only sources.

## 2. Pipeline order (run sequentially; each feeds the next)

| Script | Does | Key output | Needs network to |
|---|---|---|---|
| `01_resolve_entities.py` | ticker → CIK + Wikidata QID; flag ambiguous | `config/universe.csv`, `review/entity_resolution_review.csv` | SEC, Wikidata |
| `02_pull_prices.py` | daily prices, yfinance + Stooq fallback | `data/raw/prices/*.parquet` | Yahoo, Stooq |
| `03_pull_edgar.py` | 10-K/20-F + customer-concentration sentences | `data/raw/edgar/concentration_hits.jsonl` | SEC |
| `04_pull_wikidata.py` | hierarchy edges ONLY | `data/raw/wikidata/edges.jsonl` | Wikidata |
| `05_parse_apple.py` | Apple supplier list → supplier_of→AAPL | `data/raw/apple/apple_edges.csv` | (local PDFs) |
| `06_build_edges.py` | merge sources, enforce provenance, emit review file | `data/edges/*.parquet`, `review/candidate_edges.csv` | none |
| `07_load_neo4j.py` | load nodes + Wikidata + APPROVED edges | Neo4j + `kg/networkx_export.gpickle` | Neo4j (local) |
| `08_verify_kg.py` | audit + HARD GATES | `data/snapshots/audit_<date>.md` | none |
| `09_export_snapshot.py` | versioned JSON snapshot | `data/snapshots/kg_<date>.json` | Neo4j (local) |

**Human-review gates between scripts (do not skip):** confirm `review/entity_resolution_review.csv`
after 01; set `approved=Y/N` on every row of `review/candidate_edges.csv` after 06; read the
audit after 08. The agent pre-fills sources so the human *reviews, not researches*.

## 3. Environment

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export SEC_USER_AGENT="TCD MSc Research your.real.email@tcd.ie"   # MANDATORY for SEC + Wikidata
export NEO4J_PASSWORD="..."                                       # from Neo4j Desktop
```
Neo4j Desktop must be running with a local DB on `bolt://localhost:7687` before 07/09.

## 4. HARD RULES — never bypass, never auto-resolve without the human

1. **Provenance gate (GATE 1 in 08):** every edge must carry `source_url` + `verified_at`. If
   it fails, **fix the missing provenance — do NOT fabricate a URL** to make the gate pass.
2. **Leakage gate (GATE 2 in 08):** the traversal must exclude edges with `valid_from` after the
   event date. If it fails, **halt** — re-timestamp edges; do not proceed to labelling/training.
3. **Wikidata supplies hierarchy ONLY.** If asked why there are no supplier/customer edges from
   Wikidata: that is correct and expected. Those come from EDGAR + Apple + manual curation.
4. **Do not broaden the universe** to market-cap-ranked firms. Relationship density is the asset.
5. **Do not change the affected-company threshold** (1.5× rolling vol; 2× sensitivity) or the
   temporal split (T1=2024-07-01, T2=2025-07-01) without a `decisions_log.md` entry. These are
   locked decisions.
6. **Circuit-breaker:** if Neo4j or any single source blocks progress for >4 hours, fall back
   (NetworkX mirror / skip-and-document the sparse firm) and tell the human — never stall.
7. **TCD AI policy:** flag everything you generate for human review. Nothing goes in verbatim.

## 5. Error → diagnosis → fix

### SEC EDGAR (`01`, `03`)
- **`HTTP 403` / blocked / "Undeclared automated tool":** `SEC_USER_AGENT` is missing or still
  the placeholder. Set it to a real `name email`. SEC requires it on every request.
- **`HTTP 403` after working fine:** you exceeded 10 req/s. The scripts sleep 0.12s and back off,
  but if you parallelised, stop — serialise and wait ~10 min for the block to lift.
- **Empty `concentration_hits.jsonl`:** most disclosures state a % but don't NAME the customer
  (ASC 280 / IFRS 8). This is expected and bounds edge recall — record `to_ticker` during human
  review where the filing text names the counterparty; otherwise leave as a node attribute.
- **No CIK for a firm:** it's a non-US filer not in `company_tickers.json`. Expected for many EU
  firms — those get hierarchy from Wikidata and edges from manual curation, not EDGAR.

### Prices (`02`)
- **`0 rows` / `403 Host not in allowlist`:** you're on a network that blocks Yahoo (e.g. a
  sandbox). Run on an open network. If Yahoo itself changed, `pip install -U yfinance` then re-pin.
- **Split-sanity flags > 0:** yfinance may have mis-applied a split (issue #1531). Spot-check the
  flagged ticker/date against the company's filings before trusting its returns. Do not auto-fix.
- **Stooq `"Exceeded the daily hits limit"` / HTML/CAPTCHA returned:** Stooq's free quota is low
  and bulk-zip needs CAPTCHA since 2020-12-10. It's a *fallback* — pause, cache, retry later, or
  rely on the yfinance pull. Don't hammer it.
- **Stooq wrong/empty symbol:** check the suffix (`.us/.de/.nl/.jp/.uk`) and verify on Stooq's
  symbol search; non-US coverage is uneven. Pass `stooq_symbol` in `universe.csv` to override.

### Wikidata (`04`)
- **`HTTP 429`:** rate-limited. The script honours `Retry-After`; if you added parallelism, drop
  to ≤5 concurrent and add `sleep`. A descriptive User-Agent is required or you'll be blocked.
- **No bindings for a firm:** its QID is wrong or it has no hierarchy statements. Re-check the QID
  from `01` (ambiguous matches were flagged for review); don't force-match.

### Apple (`05`)
- **`no apple_suppliers_FY*.pdf`:** download the yearly PDFs from apple.com into `data/raw/apple/`
  named `apple_suppliers_FY2022.pdf` etc.
- **Garbled / empty table extraction:** pdfplumber `extract_tables()` can miss borderless tables.
  Try `page.extract_text()` line-parsing, or rasterise the page to inspect layout. Collapse
  facility rows to the parent and resolve to a ticker; unmatched suppliers become price-less nodes.

### Edge build (`06`)
- **`dropped N edges failing the provenance gate`:** those edges lacked `source_url`/`method`.
  That's the gate working. Find why the source extract didn't carry provenance; don't suppress it.
- **`no valid edges built`:** 03/04/05 produced nothing — run them first and check their outputs.

### Neo4j (`07`, `09`)
- **`ServiceUnavailable` / `Couldn't connect to bolt://localhost:7687`:** Neo4j Desktop DB isn't
  running, or wrong port/password. Start it; check `NEO4J_PASSWORD`. The script already falls back
  to the NetworkX mirror so the build still completes — but fix Neo4j for the live demo.
- **`Constraint ... is only available in Neo4j Enterprise Edition`:** you tried to create a
  relationship-existence / node-key / rel-uniqueness constraint. Those are Enterprise-only. We
  enforce provenance in the loader and in 08 instead — do not attempt the DB constraint.
- **Duplicate nodes/edges after a re-run:** a MERGE ran without both endpoints bound first. The
  loader binds with `MATCH` before `MERGE`; if you edit it, keep that pattern.
- **`AuthError`:** wrong `NEO4J_PASSWORD`.

### Audit (`08`)
- **GATE 1 FAIL:** see HARD RULE 1 — restore real provenance, never fake it.
- **GATE 2 FAIL:** see HARD RULE 2 — re-timestamp edges; halt downstream work.
- **A relation type shows ⚠️ sparse:** expected for `competitor_of` / `joint_venture_with`
  (no Wikidata source). Escalate to the human for a targeted manual-curation pass; document the
  sparsity in `risk_register.md` rather than papering over it.
- **Many firms with < 2 edges:** prioritise high-degree anchor firms (NVDA, TSM, AAPL, big OEMs);
  accept and document peripheral sparsity. If > 20% of firms have < 2 edges, tell the human to
  check TCD library access to FactSet Revere / Refinitiv (would densify the graph).

## 6. Tools you may use freely vs. must ask first

- **Freely:** read any repo file; run any of `01`–`09`; install from `requirements.txt`; write
  to `data/raw/` (immutable pulls), `data/interim/`, `data/edges/`, `data/snapshots/`; fix code
  bugs; add tests; improve logging.
- **Ask the human first:** approving/rejecting `candidate_edges.csv` rows; filling a counterparty
  ticker on an EDGAR hit; changing any locked decision (scope, threshold, split); deleting raw
  pulls; anything that would make a hard gate pass without fixing the underlying data.

## 7. Definition of done for Stage 1–4

- Prices: ≥95% of non-Bosch tickers have a clean, gap-checked 2019–2026 series.
- Edges: every firm resolved to a CIK and/or QID; ≥1 edge for ≥90% of firms.
- Load + audit: 08 reports **GATE 1 PASS and GATE 2 PASS**; snapshot committed via 09.
- Then move to events + affected-company labelling (separate scripts, not in this set).
