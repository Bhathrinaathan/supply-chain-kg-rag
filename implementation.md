# Implementation Reference — Supply-Chain Knowledge Graph + RAG/RAFT

> Interview-preparation reference for STAR questions.
> Every number here is sourced from the dissertation (August 2026) unless noted.

---

## 1. The Problem: Why This Exists

### Situation

An SEC 8-K filing names one company. The event it describes rarely stays contained to that company: a foundry halting production matters to its wafer customers; a vehicle maker cutting plans matters to its tier-1 suppliers. Within five trading days, other firms in the same value chain often show unusually large price moves.

**The two existing approaches both fail:**

| Approach | Weakness |
|---|---|
| Analyst manual tracing | Accurate but not scalable or reproducible |
| Sector heuristic | Scalable but blunt — flags every same-sector firm regardless of documented relationship |

Neither uses the one piece of structure that is publicly documented and machine-readable: the network of supplier, customer, competitor, partnership, joint-venture and ownership relationships disclosed in regulatory filings and corporate publications.

### Research Question

> Given an SEC 8-K filing by a firm in the semiconductor, technology-hardware and automotive value chain, can a knowledge-graph-augmented language model, fine-tuned with retrieval-augmented fine-tuning, **identify** which other firms in the network show abnormal price movement above a pre-registered volatility-scaled threshold within five trading days, more accurately than a sector heuristic and than plain language-model baselines?

### The Answer (stated upfront in the dissertation)

The relationship signal **is real at the label layer** (Gate L4 passes, p=0.016 under Fama-French) but **does not transfer to end-to-end identification**. Graph-aware retrieval adds +0.001 F1. The RAFT adapter is neutral (p=0.386). Recall, not precision, is the binding constraint: the sector heuristic names ~22 firms per event and recalls 22.4%; every language-model system names ~10 and recalls only 1.8%–5.4%.

---

## 2. Scope and Non-Goals

**In scope:**
- 149 firms in the semiconductor → technology-hardware → automotive value chain
- Events: SEC 8-K filings, 2020-01-01 to 2026-04-30
- Price window: 2019-06-01 to 2026-04-30 (60-day baseline precedes events)
- Identification of *which* firms show abnormal co-movement (not direction, not magnitude)
- English-language sources only

**Out of scope:** intra-day movement; macroeconomic events; portfolio construction; backtesting; any trading claim; production deployment.

**Universe selection rationale:** Relationship density over market-cap breadth. A market-cap-ranked universe would be diverse but sparse in inter-firm links, so the hop-1 vs unconnected comparison would be dominated by firms unconnected for want of data, not want of a relationship. The semiconductor-to-automotive chain was chosen because: its relationships are documented in public sources; the same firms recur in each other's customer-concentration disclosures and supplier lists; it spans several geographies; it contains high-degree anchor firms (Apple, TSMC, NVDA, big OEMs). The 2020–2022 semiconductor shortage also means the window contains a period of widely reported supply-chain disruption.

---

## 3. Three Hypotheses and Outcomes

| Hypothesis | Claim | Outcome | Key number |
|---|---|---|---|
| **H1** | Graph proximity is associated with post-event abnormal movement | **Supported** | Hop-1 rate 1.44 pp higher than unconnected; p=0.016 (FF benchmark, event-clustered bootstrap) |
| **H2** | Graph-aware retrieval improves end-to-end F1 over text-only retrieval | **Not supported** (near-null, mechanism is saturation) | ΔF1=+0.001; graph mode changes retrieved set in 88% of events but model ignores the difference |
| **H3** | RAFT adapter improves end-to-end F1 over same context without adapter | **Not supported** (adapter is neutral) | ΔF1=−0.003; p=0.386 (not significant) |

**What the dissertation contributes:**
1. A labelled dataset and provenance-bearing knowledge graph (no public dataset combines these elements)
2. A methodological finding about benchmark self-reference — LOO sector benchmark absorbs the signal it is meant to measure in a relationship-dense universe
3. A pre-registered validation of the relationship signal (Gate L4)
4. A located near-null result — the transfer failure is placed at a specific point in the pipeline, not left as "the model didn't work"

---

## 4. Five Design Requirements

These governed every decision in the project:

| ID | Requirement | Why it mattered |
|---|---|---|
| **R1** | **Auditability** — every edge carries its source URL and validity date | Relationship data quality is uneven; a relationship whose provenance cannot be verified is not used |
| **R2** | **Temporal correctness** — no component may use information that did not exist at the event date | Applies to graph traversal, to the split, and to the labels; prevents leakage |
| **R3** | **Comparability** — all LM systems share the same base model, ground truth and test split | A measured difference is then attributable to the component under test |
| **R4** | **Separability** — the three hypotheses must be testable independently | A failure at one stage can be located rather than inferred from end-to-end performance |
| **R5** | **Zero-cost compute** — no commercial model interfaces, no paid GPU time | Constrains base model (Llama 3.1 8B), training scale (Kaggle free tier), and evaluation runs |

---

## 5. Architecture: Five Stages

```
Stage 1: Knowledge Graph Construction
  → 149 firms, 2,610 typed edges, every edge provenance-bearing

Stage 2: Event Corpus and Affected-Firm Labels
  → 6,608 8-K filings pulled; 5,873 labelled under FF; 1,677 pass primary-mover gate

Stage 3: Retrieval
  → One text profile per firm; BM25 + BGE dense + KG hop list; fused by RRF

Stage 4: RAFT Fine-Tuning
  → 1,104 training examples; QLoRA 4-bit on Llama 3.1 8B; 276 steps, 80 MB adapter

Stage 5: Evaluation
  → 292 held-out test events; six systems compared; paired bootstrap significance
```

---

## 6. Stage 1: Knowledge Graph

### What
A typed property graph of 149 firms and their inter-company relationships, stored in Neo4j Community Edition with a NetworkX in-memory mirror.

### Schema
Seven edge types only — no others accepted:
`supplier_of`, `customer_of`, `competitor_of`, `partner_of`, `joint_venture_with`, `subsidiary_of`, `parent_of`

Every edge must carry four mandatory properties:
- `source_url` — the public document it came from
- `verified_at` — timestamp of human review
- `valid_from` — date from which the relationship holds (enables time-correct traversal)
- `method` — how the candidate was obtained

### Why a closed schema
An open schema makes per-relation-type analysis impossible to interpret and gives the human reviewer an undecidable question. Seven types was the smallest set that covers the finance literature's established relationship families.

### Edge sources (four families)

| Source | Relationship types | Automation level |
|---|---|---|
| Wikidata SPARQL | `subsidiary_of`, `parent_of` | Automatic extraction |
| Apple annual supplier PDFs (FY2020–2024) | `supplier_of` → AAPL | PDF parse + fuzzy match |
| SEC EDGAR 10-K/20-F customer-concentration disclosures | `customer_of`, `supplier_of` | Regex extraction + human review |
| LM extraction pass over filings and press releases | `competitor_of`, `partner_of`, `joint_venture_with` | Candidates only; all require human approval |

### Human review gate
16,880 candidate edges were written to a review file. **1,444 were approved and 15,436 were rejected** — an approval rate below one in ten, which is expected from a recall-tuned extraction pass. No candidate enters the graph without an explicit approval mark.

### Graph statistics
- **Neo4j store:** 149 nodes, 1,107 universe-to-universe edges
- **NetworkX mirror:** 1,496 nodes, 2,610 edges (includes Wikidata hierarchy chains that extend outside the universe)
- Every analysis reads the NetworkX mirror (the 2,610-edge figure is the operative one)

### Two hard gates (enforced at build time and re-verified in `08_verify_kg.py`)
- **Gate 1 (Provenance):** any edge missing `source_url` or `verified_at` is dropped, not patched
- **Gate 2 (Temporal leakage):** traversal at an event date excludes edges whose `valid_from` is later than that date; verified with a synthetic future-dated edge test

### Why Neo4j + NetworkX
Neo4j Community Edition does not support relationship-existence constraints, so provenance is enforced in the loader and re-checked by the audit script. The NetworkX mirror serves as a portable fallback that no downstream component depends on the database being available; it also retains Wikidata hierarchy chains that Neo4j drops because they terminate on out-of-universe nodes.

---

## 7. Stage 2: Labelling

### Event trigger
SEC 8-K filings by universe firms. 8-K was chosen over curated news lists because it is dated, machine-readable, legally mandated — removing selection discretion.

### Affected-firm label (two conditions must both hold)
1. **Primary-mover gate:** the filing firm itself shows |SCAR| > 1.5 in the five trading days after filing. SCAR = standardised cumulative abnormal return (CAR divided by the 60-day rolling standard deviation of daily returns, estimated pre-event). Without this gate, the base rate of firms crossing the threshold is ~45% (noise), and no hop-distance gradient appears.
2. **Candidate condition:** the candidate firm shows the same SCAR > 1.5 in the same window.

### Why volatility-scaled
A fixed-percentage threshold treats firms with very different volatility regimes alike. A 3% move is routine for a high-vol semiconductor name but significant for a stable industrial supplier. SCAR normalises by each firm's own pre-event rolling volatility.

### Benchmark design
Three benchmarks were computed to avoid benchmark self-reference:

| Benchmark | Method | Self-reference | Primary? |
|---|---|---|---|
| **Fama-French (FF)** | Factor series from Kenneth French Data Library; estimated *outside* the universe | None — factors are external | **Yes** |
| Principal components (PCA) | First three PCs of universe covariance matrix | Partial — components from the same firms | No (robustness) |
| Leave-one-out (LOO) sector | Mean return of same-sector universe peers | Severe — peers overlap hop-1 neighbours | No (robustness) |

**Why FF is primary:** the LOO benchmark subtracts the co-movement it is meant to measure when the universe is selected for relationship density. Its sector peers and hop-1 graph neighbours overlap substantially. Ahern (2014) and Daniel et al. (2020) give the general form of this concern: a benchmark constructed from characteristically similar firms absorbs the effect under study. This is not a flaw in LOO generally — it is a known limitation in this specific setting, and it is why the H1 conclusion reverses between FF and LOO.

### Corpus statistics
- 6,608 8-K filings pulled (2020-01-01 to 2026-04-30)
- 5,873 carry a complete label set under the FF benchmark
- 1,677 pass the primary-mover gate (the conditional corpus)
- Split: 1,104 train (2020-01-01 to 2024-06-30), 292 test (2024-07-01 to 2025-06-30), 281 holdout (2025-07-01 to 2026-04-30)
- Mean affected firms per event: 21.6 out of 147 scoreable candidates

---

## 8. Stage 3: Retrieval

### Profile design
One structured text profile per firm: name, ticker, sector, supply-chain relationships stated in natural language, named customer-concentration data where disclosed, basic financial descriptors. A profile per firm (rather than a chunked document collection) was chosen because the retrieval unit that matters for this task is a firm, and because it makes retrieved evidence directly inspectable.

### Three retrieval modes (differ in exactly one component each)

| Mode | Lists contributing | Tests |
|---|---|---|
| `focal_only` | None (degenerate baseline) | Floor — always scores zero on ranking metrics |
| `hybrid_text` | BM25 lexical + BGE dense embedding | Text retrieval contribution |
| `hybrid_graph` | BM25 + BGE dense + KG hop list | Graph expansion contribution over text |

**The design insight:** `hybrid_graph` adds the time-filtered graph neighbour list as a third ranked list, merged by the same reciprocal rank fusion function. The single-component difference is what makes the S2 vs S3 comparison a clean test of H2 — nothing else changes.

### Retrieval mechanics
- **BM25:** custom tokeniser (universe tickers contain dots that the default word-boundary splitter breaks)
- **Dense:** BGE sentence embedding model; cosine similarity; profile lengths checked against 512-token limit (longest profile: 60 tokens)
- **Graph hop list:** time-filtered BFS from the filing firm; `valid_from ≤ event_date`; hop-1 neighbours ordered by hop distance, with relation-type labels collected
- **Fusion:** reciprocal rank sum with offset k=60; rank-based because lexical and cosine scores are not on a comparable scale
- **Output:** top 20 candidate firm profiles

### Key retrieval finding
Graph expansion changes the retrieved candidate set composition in **88% of test events** (257 of 292). It is not inert. But it does not change end-to-end F1, because firm profiles already state relationships in natural language — the text retriever already surfaces the same firms. This saturation finding is the mechanistic explanation for why H2 is not supported.

---

## 9. Stage 4: RAFT Fine-Tuning

### Training data format
Each training example has three parts:
- **System prompt:** analyst task description
- **User turn:** event description + selected firm profiles + question
- **Assistant turn:** three-step chain of thought citing specific relationships, ending with an explicit answer line listing tickers

### Key parameters
- Oracle probability: 0.6 (60% of examples include at least one profile of a firm that was actually affected; 40% contain distractors only — this trains the model to know when evidence is absent)
- Distractors drawn preferentially from firms that were *not* affected (hard negatives, not random noise)
- 1,104 training examples (1,677 gated events × train fraction)
- Realised oracle fraction: 0.603 (confirmed against specified 0.6)

### Model and adapter
- **Base model:** Llama 3.1 8B Instruct — largest freely available instruction-tuned model that fits 4-bit quantisation on the available hardware
- **Method:** QLoRA (LoRA + 4-bit quantisation) — LoRA leaves pre-trained weights untouched and trains a small pair of matrices; QLoRA stores frozen weights at 4-bit precision, bringing an 8B model inside free-tier accelerator memory
- **Adapter config:** rank 8, scaling factor 16, seven target modules (attention + feed-forward projections)
- **Trainable parameters:** 20,971,520 — 0.26% of the 8.05 billion base parameters
- **Adapter size on disk:** 80 MB

### Training run (Kaggle free tier)
- Hardware: 2× NVIDIA T4 GPUs, 14.56 GiB each
- Batch: per-device size 1, 4 gradient-accumulation steps, effective batch 8
- Learning rate: 2×10⁻⁵ on a cosine schedule with 5% warmup
- Epochs: 1 (prototype showed overfitting past step 1,000)
- Steps: 276 optimiser steps
- Final training loss: 0.221
- Wall-clock time: ~2 hours

### The context-construction confound (critical)
The RAFT pipeline's own stored context is oracle-selected: the training labels are used to pick the context documents. That context holds 5–9 profiles. The retrieval baselines use genuine retrieval (no ground-truth involvement), which returns up to 20 profiles. Comparing S4 (adapter + oracle context) against S3 (no adapter + genuine retrieval) varies **two** things at once — adapter and context-construction method — so any difference cannot be attributed to either.

**Resolution:** S4′ was added, running the same adapter through S3's retrieval path (genuine retrieval, 20 candidates). S3 vs S4′ is then a clean adapter comparison.

---

## 10. Six Systems Evaluated

All systems share the same base model (Llama 3.1 8B Instruct), ground truth and 292-event test split.

| System | Composition | What it isolates |
|---|---|---|
| **S0** | Sector heuristic — predict every same-sector universe firm | Heuristic floor |
| **S1** | Base model, bare question, no candidates | Parametric knowledge only |
| **S2** | S1 + `hybrid_text` retrieval (20 candidates) | Text retrieval contribution |
| **S3** | S1 + `hybrid_graph` retrieval (20 candidates) | Graph expansion at fixed candidate-set size |
| **S4** | Fine-tuned adapter on fine-tuning pipeline's stored oracle context | Originally proposed system (confounded) |
| **S4′** | Fine-tuned adapter on S3's genuine retrieval context | Adapter alone, context held fixed |

### Results (Table 6.4, Fama-French benchmark, 292 test events)

| System | Precision | Recall | F1 |
|---|---|---|---|
| S0: sector heuristic | 0.191 | **0.224** | **0.184** |
| S1: language model only | 0.150 | 0.031 | 0.048 |
| S2: with text retrieval | 0.162 | 0.052 | 0.073 |
| S3: with graph-expanded retrieval | **0.176** | 0.054 | 0.074 |
| S4: adapter, oracle context | 0.130 | 0.018 | 0.030 |
| S4′: adapter, genuine retrieval context | 0.166 | 0.050 | 0.071 |

### Significance tests (Table 6.5, paired bootstrap, B=2,000)

| Comparison | ΔF1 | p-value | Conclusion |
|---|---|---|---|
| S2 vs S3 (H2: graph vs text retrieval) | +0.001 | — | Near-null; retrieval set changes in 88% of events but model ignores difference |
| S3 vs S4′ (H3: adapter on/off, same context) | −0.003 | **0.386** | Not significant; adapter is neutral |
| S4 vs S3/S4′ (confound illustration) | −0.044 / −0.041 | <0.001 | Highly significant — but driven by context width, not adapter quality |

---

## 11. Gate L4: Why H1 Is the Strongest Finding

Gate L4 was a pre-registered go/no-go test run before any retrieval or fine-tuning code was written. If graph proximity carries no association with abnormal movement, no downstream system can recover one.

**Result under Fama-French (primary benchmark):**
- Hop-1 firms: affected rate 1.44 percentage points higher than unconnected firms
- 95% CI: [+0.10, +2.88]
- One-sided p-value: **0.016** (event-clustered bootstrap, 1,000 resamples, 1,677 events, 245,579 firm-event pairs)
- Gate passed → retrieval and fine-tuning stages were authorised to proceed

**Benchmark sensitivity:**
- PCA benchmark: +0.67 pp, p=0.146 (CI contains zero)
- LOO sector benchmark: +0.34 pp, p=0.287 (CI contains zero)

The conclusion reverses between FF (primary, externally estimated) and LOO (sector peers overlap hop-1 neighbours in this universe). This is a reported finding, not a data selection — all three benchmarks were fixed in advance, and the divergence is itself the methodological contribution about benchmark self-reference.

---

## 12. Engineering Problems and Solutions

### Problem 1: Memory exhaustion during quantised training
Reached a working run after 11 notebook revisions. Two silent failures:
- Passing an explicit compute dtype alongside the quantisation config causes the library to load the model at full half precision instead of 4-bit — fix: remove the argument
- Disabling gradient checkpointing for speed produces an activation chain that does not fit — fix: re-enable with the non-reentrant implementation
- A fine-tuning wrapper library mismatches tensors across two devices — fix: use the base trainer class directly

**Cost:** several days.

### Problem 2: Accelerator deadlock during local inference (Apple Silicon)
The graphics command buffer accumulates across successive generation calls; after 25–75 examples the next call deadlocks. Clearing the cache between calls reduced but did not remove the problem.

**Solution:** run each batch of 28 examples in a fresh subprocess with clean accelerator state; write each completed result to a resumable line-delimited file immediately so a crash loses at most the in-flight item.

**Cost:** throughput fell from ~2 seconds per example to ~26 seconds (each batch reloads the model from disk). The run completed without further stalls, survived a deliberate mid-run pause and resume.

### Problem 3: Evaluation script that overwrote rather than merged
Re-running the evaluation for a subset of systems silently replaced the entire output file, discarding results for systems not re-run.

**Solution:** load-merge-write pattern, matching the pattern single-system scripts already used.

**Cost:** one set of results had to be reconstructed from the per-example generation file; confirmed it reproduced the original figures to within rounding before writing back.

### Problem 4: Four evaluation-harness bugs found in audit
Before results were finalised, every evaluation script was read against its own output. Four bugs found:
1. S1's prompt-stripping function searched for a marker string absent from the stored records → S1 was running with full stored context while reported as context-free
2. S2 and S3 both called the retriever but then never used the result, falling through to stored context → S1/S2/S3 were producing byte-identical prompts; the "model ignores retrieved context" interpretation was wrong
3. Per-example prediction file flag declared but not implemented → statistical-test script had no input
4. Accelerator stall in the multi-system runner (same accumulation bug as in inference, not yet ported from the per-example batch workaround)

**Lesson:** a result with a ready explanation should be tested against the implementation before it is believed.

---

## 13. Agentic Layer (Post-Dissertation, December 2026)

Two Python agents were built on the Anthropic Tool Use API as a live demonstration of the KG:

### Agent 1: `kg_query_agent.py`
- **Model:** Claude Sonnet 4.6, MAX_TURNS=12
- **Tools:** `run_cypher`, `get_relationships`, `get_company_info`, `get_price_window`, `search_filings`
- **Fallback:** NetworkX mirror loaded automatically when Neo4j is unavailable
- **Live run (December 2026):** query "Which firms are direct suppliers of TSMC, and what did their prices do around October 2024?" — 5 turns, 13 tool calls, full sourced answer. The agent identified the ASML October 15 guidance revision as the driver of the October sell-off among TSMC's optical lithography suppliers, using only the graph edges and filing provenance — no hard-coded market knowledge.

### Agent 2: `edge_curation_agent.py`
- **Model:** Claude Haiku 4.5, MAX_TURNS=10
- **Tools:** `search_web`, `fetch_page`, `query_edgar_local`, `propose_edge`
- **Provenance gate in `propose_edge`:** rejects any proposed edge without a valid `https://` source URL; proposals written to `review/candidate_agent_edges.csv` with `approved=PENDING`; script 07 ignores until human sets Y
- **Live run (December 2026):** `--src NVDA --tgt AMD --type competitor_of --verbose` — 8 turns, 7 tool calls (DuckDuckGo searches, local EDGAR query, page fetch, propose_edge). Proposed `competitor_of` edge sourced from NVIDIA FY2021 10-K (SEC EDGAR accession 0001045810-21-000010, filed 2021-01-24), confidence 0.95. AMD named verbatim in the Competition section. Human review set `approved=Y`.

---

## 14. Technology Stack

| Layer | Technology | Why chosen |
|---|---|---|
| Graph store | Neo4j Community Edition | Native Cypher queries; bolt protocol; local; no licensing cost |
| Graph fallback | NetworkX (pickle) | Portable; no server dependency; retains full Wikidata hierarchy |
| Entity resolution | SEC EDGAR API + Wikidata SPARQL | CIK gives filing access; QID gives hierarchy |
| Prices | yfinance (primary), Stooq (fallback) | Free; covers both US and non-US tickers |
| Text retrieval | BM25 (rank-bm25) + BGE embeddings (Chroma) | Lexical + semantic; RRF fusion |
| Base LLM | Llama 3.1 8B Instruct | Largest free instruction-tuned model fitting 4-bit on T4 |
| Fine-tuning | QLoRA via Hugging Face PEFT + TRL | Parameter-efficient; fits Kaggle free tier |
| Training hardware | Kaggle 2× T4 (free tier) | Zero-cost constraint (R5) |
| Agent API | Anthropic Messages API (Tool Use) | Native agentic loop; structured tool calls |
| Agent model (query) | Claude Sonnet 4.6 | Strong reasoning for multi-hop graph queries |
| Agent model (curation) | Claude Haiku 4.5 | Cost-efficient for web search loops |
| Statistical tests | Event-clustered bootstrap (custom) + McNemar | Accounts for cross-sectional correlation across events |
| Pipeline orchestration | Numbered Python scripts (01–09), file I/O between stages | Every stage re-runnable in isolation; every reported number traces to a file on disk |

---

## 15. Decisions That Were Locked (and Why)

These cannot be changed without a `decisions_log.md` entry:

| Decision | Value | Reason locked |
|---|---|---|
| Affected-company threshold | SCAR > 1.5 (primary mover); SCAR > 1.5 (candidate) | Pre-registered before conditional analysis was run |
| Event window | 5 trading days post-filing | Pre-registered; finance literature supports short post-event window |
| Temporal split | T1=2024-07-01 (train/test), T2=2025-07-01 (test/holdout) | Pre-registered; a random split would place later events in training (leakage against R2) |
| Primary benchmark | Fama-French | Pre-registered; externally estimated factors avoid self-reference |
| Base model | Llama 3.1 8B Instruct | Fixed for R3 (comparability); changing it breaks all system comparisons |
| Universe scope | 149 firms, semiconductor–hardware–automotive | Fixed 6 June 2026 before data collection; broadening to market-cap ranking ruled out as hard rule (R4) |

---

## 16. Rejected Alternatives

| Alternative | Why rejected |
|---|---|
| Raw returns as label basis | Records market-wide noise; base rate ~45% with no hop-distance gradient; replaced by SCAR with primary-mover gate |
| Sector-index subtraction as primary benchmark | Self-referential in a relationship-dense universe — subtracts co-movement it is meant to measure |
| Market-capitalisation-ranked universe | Dilutes relationship density; leaves hop-1 comparison dominated by missing data |
| Commercial relationship dataset (FactSet Revere) | Access not confirmed; built from public sources with human review instead; sparsity documented as limitation |
| Neo4j as sole graph store | Community Edition lacks relationship-existence constraints; provenance enforcement moved to loader + audit script; NetworkX mirror added |
| ARIMA baseline | Univariate price forecast does not produce an affected-firm set and cannot be scored on this task's metrics; replaced by sector heuristic S0 |
| Score multiplier for graph awareness | Changes ranking of a fixed candidate set; cannot introduce a firm that lexical and dense retrieval both missed; rejected in favour of a third ranked list via RRF |

---

## 17. STAR Talking Points

### S — Situation
Post-event supply-chain contagion is well-documented in the finance literature (Hertzel et al. 2008; Barrot & Sauvagnat 2016) but the existing tools — analyst manual tracing and sector heuristics — are either unscalable or relationship-blind. Regulatory filings and public disclosures create a machine-readable relationship graph that neither approach uses.

### T — Task
Build an end-to-end system that (a) constructs a provenance-bearing, temporally correct knowledge graph of the semiconductor–hardware–automotive value chain, (b) uses it in a retrieval-augmented generation pipeline to identify which firms show abnormal co-movement after a disclosed event, and (c) evaluates whether graph structure and domain-adapted fine-tuning each contribute measurable lift.

### A — Actions (key decisions with rationale)
1. **Closed-schema KG with four mandatory edge properties** — provenance and temporal correctness ahead of coverage; every drop is a gate working, not an error to route around
2. **Primary-mover gate on labels** — without it the base rate of affected firms is ~45% and the hop-distance gradient disappears entirely; the gate was pre-registered before the conditional analysis was run
3. **Fama-French as primary benchmark** — the LOO sector benchmark absorbs the signal it is meant to measure in a relationship-dense universe; identifying this was a methodological contribution
4. **Retrieval modes that differ in exactly one component** — S2 vs S3 is a clean test of the graph list; designed so the saturation hypothesis was explicitly testable
5. **Added S4′ after diagnosing the context-construction confound** — when S4 appeared to show a large loss, the design response was to add a system that varies the adapter alone rather than to accept or reject the confounded comparison
6. **16,880 edge candidates reviewed by hand** — approval rate <1 in 10; every entry in the graph is a deliberate decision, not a threshold artefact
7. **Subprocess-per-batch workaround for Apple Silicon deadlock** — an order-of-magnitude throughput cost accepted to get a run that completes rather than a run that hangs silently

### R — Results
- Gate L4 passes: hop-1 proximity is associated with post-event abnormal movement, p=0.016 (pre-registered, event-clustered bootstrap)
- Best LM system F1=0.074 (S3), well below sector heuristic F1=0.184 — the relationship signal present at the label layer does not transfer to end-to-end identification
- RAFT adapter is neutral once the context-construction confound is removed: ΔF1=−0.003, p=0.386
- The located near-null result places the failure at recall, not precision: LM systems name ~10 firms per event; the average event has 21.6 affected firms
- Live agent runs (December 2026): kg_query_agent — 5 turns, 13 tool calls, TSMC/October 2024 question, identified the ASML guidance revision as driver from graph provenance alone; edge_curation_agent — 8 turns, NVDA↔AMD `competitor_of`, sourced from NVIDIA FY2021 10-K, confidence 0.95, human-approved

---

## 18. Limitations and Future Work

**Known gaps documented in the dissertation:**
- Direction prediction was never implemented (D1) — the system identifies *which* firms, not whether their prices went up or down
- Explanation-quality rubric with inter-annotator agreement was not delivered (D3) — the most significant gap between what was promised and what was done
- Firm profiles are not time-filtered at retrieval (D10) — an open leakage concern; remediation would require retraining
- Full ablation set (random-graph rewire, per-relation-type edge removal) was not run (D5) — would have established whether real structure matters against matched random structure
- Single deterministic run per system; no multi-seed variance estimate

**Natural next steps:**
- Re-score predictions against the hop-k-restricted affected set (hop-1 neighbourhood only as recall denominator) — results available without new inference
- ~~Run edge_curation_agent end-to-end~~ — **done** (December 2026, NVDA↔AMD, approved=Y)
- Direction prediction layer on top of identification
- Holdout evaluation (281 events, reserved untouched)
