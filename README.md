# Knowledge-Graph-Augmented Retrieval for Supply-Chain Event Impact Identification

**Bhathrinaathan Muthuramalingam · bhathrinaathan@gmail.com**  
M.Sc. Computer Science Dissertation · Trinity College Dublin

---

This project builds a knowledge-graph-augmented retrieval system that identifies which companies
experience significant abnormal stock-price movement after a supply-chain event (SEC 8-K filing).
The pipeline goes from raw ticker symbols all the way through to a fine-tuned language model
and a six-system evaluation with statistical significance tests.

There are four stages: building the knowledge graph, labelling affected companies,
setting up hybrid retrieval, and fine-tuning + evaluating the RAFT model. Each stage feeds
the next, so run them in order the first time. Later you can re-run individual stages
without starting from scratch.

---

## Before You Start

**Hardware you'll need**

- A Mac with Apple Silicon (M1 or later) for local MLX inference and the evaluation runs.
  The evaluation scripts use the MLX framework and will not run on Intel Mac or Linux without
  modifications.
- Access to Kaggle free tier (for the QLoRA fine-tuning run). Two T4 GPUs are used; the free
  weekly GPU quota is 30 hours which is enough for one full training run.
- Neo4j Desktop installed and a local database running on `bolt://localhost:7687`.
  Download it from neo4j.com/download — the Community Edition is fine.

**Accounts and credentials you'll need**

- An SEC EDGAR user agent string (your real name + email). SEC requires this on every API
  request. Set it once and forget it:
  ```bash
  export SEC_USER_AGENT="Your Name your.name@example.com"
  ```
- A Hugging Face account with access to `meta-llama/Meta-Llama-3.1-8B-Instruct`.
  You need to accept the Llama licence on the model page before you can download weights.
- A Kaggle account with GPU enabled (Settings → Phone verification → enable GPU accelerator).

**Two virtual environments**

The pipeline uses two separate Python environments because the main data pipeline and
the MLX inference stack have conflicting dependencies.

```bash
# Main pipeline (Stage 1–2 and parts of Stage 3)
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# MLX inference stack (Stage 3 evaluation, Stage 4 inference and evaluation)
# Use 3.11 or 3.12 — mlx-lm has issues with 3.13
python3.11 -m venv .venv_mlx
source .venv_mlx/bin/activate
pip install "mlx-lm>=0.19" "transformers>=4.43,<4.46" chromadb sentence-transformers rank_bm25 scipy numpy pandas pyarrow
```

When the instructions below say "main venv" use `.venv`. When they say "MLX venv" use
`.venv_mlx`. You can tell them apart by checking which python is active:
`which python`.

---

## Stage 1 — Knowledge Graph

This stage builds the Neo4j graph of ~149 supply-chain firms (semiconductor, tech hardware,
automotive) with seven edge types: `supplier_of`, `customer_of`, `competitor_of`,
`partner_of`, `joint_venture_with`, `subsidiary_of`, `parent_of`.

Scripts 01 through 09 run in sequence. Each one reads from the output of the previous.
Run them one at a time rather than chaining them — there are human-review steps in between
that you actually need to do.

### Step 1 — Resolve tickers to CIK and Wikidata QID

```bash
source .venv/bin/activate
export SEC_USER_AGENT="Your Name your.name@example.com"
python 01_resolve_entities.py
```

This maps each ticker to an SEC CIK number and a Wikidata QID. Firms that cannot be
resolved unambiguously are flagged to `review/entity_resolution_review.csv`.

**After this runs:** open `review/entity_resolution_review.csv` and check the flagged rows.
Most are EU or Asian firms that aren't in EDGAR — they get their edges from Wikidata instead,
which is fine. If a firm looks wrong (wrong company matched to the ticker), fix it in
`config/universe.csv` before continuing.

### Step 2 — Pull daily prices

```bash
python 02_pull_prices.py
```

Downloads daily adjusted close prices via yfinance (with a Stooq fallback) for all 149 firms
from 2019-06-01 to 2026-04-30. The extra history before the 2020 event window is needed for
the 60-day rolling volatility baseline.

This takes a while. If you hit a `403` from Yahoo, you're probably on a restricted network —
run it from home or hotspot. If a ticker gives zero rows, check `config/universe.csv` for the
correct symbol suffix (EU tickers use `.de`, `.nl`, etc.).

### Step 3 — Pull EDGAR customer-concentration filings

```bash
export SEC_USER_AGENT="Your Name your.name@example.com"
python 03_pull_edgar.py
```

Pulls 10-K and 20-F filings and extracts sentences where a company discloses that one
customer accounts for more than 10% of revenue (ASC 280 / IFRS 8). These become candidate
`customer_of` edges.

Don't be surprised if `data/raw/edgar/concentration_hits.jsonl` is sparse — most filings
state a percentage without naming the customer. That's expected. Named counterparties are
filled in manually during the edge review step.

### Step 4 — Pull Wikidata hierarchy edges

```bash
python 04_pull_wikidata.py
```

Queries Wikidata's SPARQL endpoint for parent/subsidiary relationships. Wikidata supplies
**hierarchy only** — it does not have supplier or customer data. If you see no
`supplier_of` or `customer_of` edges from this script, that is correct.

If you hit HTTP 429, the script will wait and retry automatically. Don't run anything else
against Wikidata in parallel while this is going.

### Step 5 — Parse Apple supplier PDFs

```bash
python 05_parse_apple.py
```

Extracts `supplier_of → AAPL` edges from Apple's annual supplier responsibility PDFs.
The PDFs should already be in `data/raw/apple/` named `apple_suppliers_FY20XX.pdf`.
If you're setting this up fresh, download them from apple.com/supplier-responsibility
and rename them to match that pattern.

### Step 6 — Build and review the edge candidates

```bash
python 06_build_edges.py
```

Merges all sources (EDGAR, Wikidata, Apple, manual curation from `review/`), enforces
provenance (every edge needs a `source_url` and a `method`), and writes
`review/candidate_edges.csv`.

**After this runs — required human review:** open `review/candidate_edges.csv` and set
`approved=Y` or `approved=N` on every row. Do not skip this. The next script only loads
approved edges into the graph. If an edge lacks a source URL, that is the provenance
gate doing its job — find where the data came from rather than inventing a URL.

If the script reports "no valid edges built", it means scripts 03, 04, and 05 produced
nothing — go back and check their outputs before continuing.

### Step 7 — Load into Neo4j

Start Neo4j Desktop and make sure the `rag-kg` database is running, then:

```bash
export NEO4J_PASSWORD="your_password_here"
python 07_load_neo4j.py
```

This loads company nodes and all `approved=Y` edges using MERGE (so re-running it is safe —
it won't create duplicates). If Neo4j isn't running, the script falls back to the NetworkX
mirror and the KG will still be usable — but fix Neo4j before the demo.

Common problems: `ServiceUnavailable` means Neo4j Desktop isn't running or the database
isn't started. `AuthError` means the wrong password. Check Neo4j Desktop for the correct
port and password.

### Step 8 — Audit the graph

```bash
python 08_verify_kg.py
```

Runs two hard checks before you're allowed to proceed:

- **GATE 1 (Provenance):** every edge must have a `source_url` and `verified_at` timestamp.
  If this fails, the fix is to restore the real provenance — not to add a placeholder URL.
- **GATE 2 (Leakage):** every edge must have `valid_from ≤ event_date`. If this fails,
  stop everything, re-timestamp the offending edges, re-run 07, and re-run this audit.
  Proceeding with future-dated edges would leak data into the labels.

The audit also reports sparsity warnings (e.g. `competitor_of` will be sparse — that is
expected since there is no structured public source for it). Document those in
`docs/risk_register.md` rather than papering over them.

**Read the audit report** at `data/snapshots/audit_<date>.md` before going to step 9.

### Step 9 — Export a snapshot

```bash
python 09_export_snapshot.py
```

Writes a versioned JSON snapshot of the graph to `data/snapshots/kg_<date>.json`.
Only run this after both gates pass in step 8.

---

## Between Stage 1 and Stage 2 — Manual edge curation

Scripts 10 and 11 use LLM-assisted extraction from EDGAR filings to find additional
`competitor_of` and `partner_of` edge candidates. These are supplementary — run them if
you want denser coverage, but they produce candidates that still need human review.

```bash
python 10_mine_competitors.py
python 11_mine_partners.py
```

Their output goes into `review/` as additional candidate rows. Approve or reject them in
`review/candidate_research_edges.csv`, then re-run 06 → 07 → 08 → 09 to incorporate them.

---

## Agent Layer — Interactive KG Query and Web-Based Edge Curation

Two Anthropic Tool Use agents sit on top of the finished KG (run after Stage 1 is complete).
They are independent of the main pipeline — they read from the existing outputs without
modifying them (except the edge curation agent, which writes proposals to `review/`).

### Prerequisites

```bash
source .venv/bin/activate
pip install anthropic>=0.49.0 beautifulsoup4>=4.12 lxml>=5.0
export ANTHROPIC_API_KEY="sk-ant-..."      # from console.anthropic.com
export NEO4J_PASSWORD="..."                # only needed if Neo4j is running
```

If Neo4j is not running, both agents automatically fall back to the NetworkX pickle at
`kg/networkx_export.gpickle` (1,496 nodes, 2,610 edges in the current snapshot).

### Agent 1 — KG Query Agent (`agents/kg_query_agent.py`)

Conversational natural-language interface over the finished graph and price dataset.
Uses `claude-sonnet-4-6` with 5 tools: `run_cypher`, `get_relationships`,
`get_company_info`, `get_price_window`, `search_filings`.

**Single question:**
```bash
python agents/kg_query_agent.py "Which firms are direct suppliers of TSMC?"
```

**With verbose tool-call log (shows each tool the model calls):**
```bash
python agents/kg_query_agent.py --verbose "Show NVDA's 2-hop supplier network"
```

**Interactive REPL (ask multiple questions in one session):**
```bash
python agents/kg_query_agent.py --interactive
```

Example questions the agent can answer:
- "Which firms are direct suppliers of TSMC, and what did their prices do around October 2024?"
- "Show me NVIDIA's two-hop customer network."
- "List all joint-venture edges in the graph."
- "What do AAPL's supplier-concentration filings say about component risk?"

**Live run (December 2026):** Asked the TSMC/October 2024 question above. The agent took
5 turns and 13 tool calls — graph traversal to find 12 connected firms, company metadata
lookups, then 13 price windows around 2024-10-15. It returned a sourced table of month
returns and identified, without being prompted, that the sharp single-day drops on October
15 (KLAC −14.7 %, AMAT −10.7 %, ENTG −7.9 %) were caused by ASML accidentally releasing
early guidance that morning, while TSMC's fabless customers (AMD, AVGO, NXPI, AMBA) ended
the month up 4–14 % on the back of TSMC's own earnings beat on October 17. The agent
correctly separated upstream equipment vendors from downstream fabless customers using only
the graph edges and filing provenance — no hard-coded market knowledge.

The agent never writes to the graph. It is safe to run at any time after Step 7.

### Agent 2 — Edge Curation Agent (`agents/edge_curation_agent.py`)

Addresses sparsity in `competitor_of` and `joint_venture_with` edges (which EDGAR and
Wikidata do not cover) by autonomously searching for web evidence and proposing edges.
Uses `claude-haiku-4-5` (cheaper for batch runs) with 4 tools: `search_web` (DuckDuckGo),
`fetch_page` (BeautifulSoup), `query_edgar_local` (local JSONL), `propose_edge`.

**Single pair:**
```bash
python agents/edge_curation_agent.py --src NVDA --tgt AMD --type competitor_of
```

**Single pair with verbose tool-call log:**
```bash
python agents/edge_curation_agent.py --src NVDA --tgt AMD --type competitor_of --verbose
```

**Batch mode (top N sparse pairs from universe.csv):**
```bash
python agents/edge_curation_agent.py --batch --type competitor_of --limit 50
```

**Human review gate (unchanged):** all proposals go to `review/candidate_agent_edges.csv`
with `approved=PENDING`. Script 07 ignores them until you set `approved=Y`.

```bash
# After reviewing candidate_agent_edges.csv, reload into Neo4j:
python 07_load_neo4j.py
python 08_verify_kg.py
python 09_export_snapshot.py
```

**Provenance gate (enforced in code):** `propose_edge` rejects any call without a valid
`https://...` source URL — the agent cannot fabricate provenance to pass the gate.

**Live run (December 2026):** Ran `--src NVDA --tgt AMD --type competitor_of --verbose`.
The agent took 8 turns — DuckDuckGo searches, a local EDGAR query, and a page fetch —
before proposing the edge with confidence 0.95. Source: NVIDIA FY2021 10-K (SEC EDGAR
accession 0001045810-21-000010, filed 2021-01-24). Raw quote from the Competition section:
*"Our current competitors include … such as Advanced Micro Devices, or AMD, Intel
Corporation, and Xilinx, Inc."* Human review set `approved=Y`; edge queued for the next
script 07 load.

### Project structure (agents)

```
agents/
├── __init__.py
├── agent_config.py          # shared paths, env vars, rate-limit helpers
├── kg_query_agent.py        # Agent 1: conversational KG query (read-only)
└── edge_curation_agent.py   # Agent 2: web-based edge curation (proposes only)
```

---

## Stage 2 — Events and Labelling

This stage pulls 8-K filings for all 149 firms and labels which other firms experienced
significant abnormal stock-price movement in the five days following each filing.

### Step 10 — Pull 8-K events

```bash
export SEC_USER_AGENT="Your Name your.name@example.com"
python 12_pull_events.py
```

Fetches all 8-K filings for the 149 universe firms over 2020-01-01 → 2026-04-30.
Writes to `data/labeled/events.parquet`. Expect around 6,600 events.

### Step 11 — Label affected companies

```bash
python 13_label_affected.py
```

For each event, computes which other firms exceeded 1.5× their 60-day rolling volatility
in the five-day post-event window. The label also requires that the filing firm itself moved
significantly (the primary-mover gate) — without this condition, about 45% of the universe
looks "affected" at any given time just by chance.

This is the slowest computation in Stage 2. It reads from the price parquets and the events
file. If it crashes partway through, re-running it will resume from where it left off.

### Step 12 — Compute Fama-French benchmarks and relabel

```bash
python 17_build_benchmarks.py
python 18_relabel_abnormal.py
python 18b_conditional_gradient.py
```

Script 17 downloads Fama-French factor data and computes expected returns for each
firm-event pair under three benchmarks: FF (primary), PCA, and LOO. Script 18 relabels
using abnormal returns instead of raw returns — these are kept for robustness analysis
but not used for training (see `decisions_log.md` for why).
Script 18b computes the hop-distance gradient that validates the KG signal (Gate L4).

You can also run the significance test script directly:

```bash
python kp_significance.py --method ff --conditional
```

This produces `data/labeled/kp_results_ff_cond.json` — the Kolari-Pynnönen bootstrap
test confirming that hop-1 firms are significantly more likely to be affected than
unconnected firms (p=0.016 under FF). This is what we call Gate L4.

---

## Stage 3 — Hybrid Retrieval

This stage builds text documents for each firm, indexes them in a vector database, and
evaluates different retrieval strategies (BM25 + dense, with and without KG expansion).

Switch to the MLX venv for this stage:

```bash
source .venv_mlx/bin/activate
```

### Step 13 — Build firm profiles

```bash
python 14_build_retrieval_docs.py
```

Writes one structured text document per firm to `data/retrieval/firm_profiles.jsonl`.
Each document encodes the firm's sector, known relationships (from the KG), and any
customer-concentration data from EDGAR. This is what BM25 and dense retrieval search over.

### Step 14 — Run hybrid retrieval evaluation

```bash
python 19_hybrid_retrieval.py   # builds and persists the Chroma vector index
python 20_eval_hybrid.py        # evaluates hybrid_text vs hybrid_graph modes
```

Script 19 creates the Chroma embedding index at `data/retrieval/chroma_db/`. This takes
a few minutes on first run; subsequent runs reuse the persisted index.

Script 20 compares two retrieval modes:
- `hybrid_text` — BM25 + dense retrieval only
- `hybrid_graph` — same, plus KG hop-1/hop-2 neighbour boosting

Results go to `data/eval/hybrid_results_ff.json` (and `_loo`, `_pca`). The KG gives
a small MRR improvement under FF (+0.73pp) — the KG signal is real, but modest at
the retrieval stage because firm profiles already encode relationship text in words.

---

## Stage 4 — RAFT Fine-tuning and Evaluation

This stage builds the RAFT training dataset, fine-tunes the model, and runs the
full six-system evaluation.

### Step 15 — Build the RAFT dataset

```bash
source .venv_mlx/bin/activate
python 15_build_raft_dataset.py
python 21_prep_finetune_data.py
```

Script 15 creates `data/raft/train.jsonl`, `test.jsonl`, and `holdout.jsonl`. Each
example is a RAFT-format instance: an 8-K event description, retrieved context documents
(a mix of oracle docs and distractors), and a gold answer listing which firms are affected
with supply-chain reasoning.

Script 21 converts the RAFT dataset into two formats: `data/finetune/hf/` (HuggingFace
format for Kaggle) and `data/finetune/mlx/` (for local MLX fine-tuning).

### Step 16 — Fine-tune on Kaggle (QLoRA, T4×2)

The full fine-tuning run uses Kaggle's free T4×2 GPU tier. You do not need to re-run this
if you already have the adapter in `models/raft_qlora_kaggle/` — skip straight to step 17.

If you need to re-train:

1. Upload `data/finetune/hf/` as a Kaggle dataset.
2. Open `kaggle_notebook.ipynb` and update the dataset path at the top.
3. Run the notebook on T4×2 accelerator. A full epoch takes around 2 hours.
4. Download the adapter from the Kaggle outputs tab when it finishes.
5. Place the adapter files in `models/raft_qlora_kaggle/`.

The adapter is already trained and committed. Don't re-run this unless you change the
training data or hyperparameters.

If you want to run a quick local prototype first (to validate the training loop):

```bash
source .venv_mlx/bin/activate
mlx_lm.lora \
  --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
  --train \
  --data data/finetune/mlx \
  --batch-size 1 \
  --num-layers 4 \
  --lora-rank 8 \
  --iters 500 \
  --learning-rate 2e-5 \
  --adapter-path models/raft_lora_mlx \
  --grad-checkpoint
```

The local run uses only 4 LoRA layers to fit in 16 GB of unified memory. It's a smoke
test, not the dissertation-quality adapter.

### Step 17 — Run the full evaluation suite

All evaluation scripts run in the MLX venv. They take several hours because each of the
292 test events requires an LLM forward pass. They are fully resumable — if interrupted,
re-running them picks up where they left off.

```bash
source .venv_mlx/bin/activate

# S4 (proposed system: RAFT adapter + hybrid_graph retrieval)
caffeinate -i .venv_mlx/bin/python3 run_s4_final.py

# A1 ablation (base model, no adapter, same prompts as S4)
caffeinate -i .venv_mlx/bin/python3 run_a1_ablation.py
```

The `caffeinate -i` wrapper prevents macOS from sleeping during the GPU-intensive runs.
Without it, a multi-hour evaluation will stall when the display sleeps.

To run the S0–S3 baselines (sector co-movement and plain LLM systems):

```bash
python 23_eval_baseline_suite.py \
  --backend mlx \
  --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
  --adapter models/raft_qlora_kaggle \
  --label ff --split test \
  --save-predictions
```

### Step 18 — Statistical significance tests

```bash
python 25_statistical_tests.py --label ff
```

Runs paired bootstrap (B=2,000 resamples) and McNemar tests comparing S4 vs S0 and
S4 vs A1. Results go to `data/eval/stat_tests_ff.json` and `data/eval/stat_tests_summary.md`.

---

## Current Results (as of July 2026)

These are the final evaluation numbers on 292 test events, FF benchmark (Table 6.4 of the
dissertation):

| System | Precision | Recall | F1 |
|--------|-----------|--------|----|
| S0: Sector heuristic | 0.191 | 0.224 | 0.184 |
| S1: Language model only | 0.150 | 0.031 | 0.048 |
| S2: LLM + text retrieval | 0.162 | 0.052 | 0.073 |
| S3: LLM + graph-expanded retrieval | 0.176 | 0.054 | 0.074 |
| S4: RAFT adapter, stored oracle context | 0.130 | 0.018 | 0.030 |
| **S4′: RAFT adapter, genuine retrieval context** | **0.166** | **0.050** | **0.071** |

No language-model configuration approaches the sector heuristic (best LLM F1 = 0.074 vs
heuristic F1 = 0.184); recall, driven by predicted-set size, is the binding constraint.

With inference-time context held fixed at genuine retrieval, the RAFT adapter is
indistinguishable from the base model (ΔF1=−0.003, p=0.386). An apparently large loss in
the original S4 result (F1=0.030) is a context-construction confound: S4 was evaluated on
the fine-tuning pipeline's stored oracle context while the baselines used genuine retrieval.
Once context is held fixed (S4′ vs S3), the adapter's effect is −0.003 and not statistically
distinguishable from zero. The KG signal is statistically real at the labelling level
(Gate L4, p=0.016), but does not transfer into end-to-end identification at this training
scale.

**Where the graph signal does show up:** the KG query agent (read-only, no fine-tuning)
uses the graph edges to separate upstream equipment vendors from downstream fabless customers
in a single traversal — a distinction the sector heuristic cannot make because both groups
share the same GICS code. In the October 2024 ASML guidance-leak event, equipment suppliers
(AMAT, KLAC, ENTG) fell 8–15 % on the day while TSMC's fabless customers (AMD, AVGO,
NXPI) ended the month up 4–14 %. The graph encodes that distinction; a sector label does
not. This is the gap the RAFT approach was designed to close — and what future work at
higher training scale should target.

---

## Project Structure

```
.
├── 01_resolve_entities.py     # Stage 1 — KG construction
├── 02_pull_prices.py
├── 03_pull_edgar.py
├── 04_pull_wikidata.py
├── 05_parse_apple.py
├── 06_build_edges.py
├── 07_load_neo4j.py
├── 08_verify_kg.py
├── 09_export_snapshot.py
├── 10_mine_competitors.py     # Optional: LLM-assisted edge extraction
├── 11_mine_partners.py
├── agents/                    # Agent layer (after Stage 1)
│   ├── agent_config.py        #   shared config, paths, rate-limit helpers
│   ├── kg_query_agent.py      #   Agent 1: conversational KG query (read-only)
│   └── edge_curation_agent.py #   Agent 2: web-based edge curation (proposes only)
├── 12_pull_events.py          # Stage 2 — Events and labelling
├── 13_label_affected.py
├── 14_build_retrieval_docs.py # Stage 3 — Retrieval
├── 15_build_raft_dataset.py   # Stage 4 — RAFT
├── 17_build_benchmarks.py
├── 18_relabel_abnormal.py
├── 18b_conditional_gradient.py
├── 19_hybrid_retrieval.py
├── 20_eval_hybrid.py
├── 21_prep_finetune_data.py
├── 22_eval_raft.py
├── 23_eval_baseline_suite.py
├── 24_eval_ablations.py
├── 25_statistical_tests.py
├── kp_significance.py         # Gate L4 bootstrap significance test
├── run_s4_final.py            # Subprocess-per-batch S4 evaluator
├── run_a1_ablation.py         # A1 ablation runner
├── kaggle_notebook.ipynb      # QLoRA training notebook
├── train_kaggle.py            # Script version of Kaggle training code
├── config/
│   ├── universe.csv           # 149 tickers with CIK, QID, sector
│   ├── sector_map.csv
│   ├── mlx_lora_config.yaml   # Local MLX training config
│   └── mlx_lora_config_resume.yaml
├── data/
│   ├── raw/                   # Immutable source pulls (prices, EDGAR, Wikidata, Apple)
│   ├── edges/                 # Parquet files per edge type (output of 06)
│   ├── labeled/               # Event-ticker pairs with is_affected labels
│   ├── raft/                  # RAFT dataset splits (train/test/holdout)
│   ├── finetune/              # Training data in HF and MLX formats
│   ├── retrieval/             # Firm profiles and Chroma vector index
│   ├── eval/                  # All evaluation outputs
│   └── snapshots/             # Versioned KG JSON exports and audit reports
├── models/
│   ├── raft_qlora_kaggle/     # Kaggle-trained adapter (the one used in evaluation)
│   └── raft_lora_mlx/        # Local MLX prototype (step-1000 is the best checkpoint)
├── review/                    # Human-review CSVs (entity resolution, edge approval)
├── docs/                      # Architecture notes, plans, research prompts
├── kg/                        # NetworkX graph export (networkx_export.gpickle)
├── decisions_log.md           # All locked design decisions with rationale
└── CLAUDE.md                  # Project runbook for the AI assistant
```

---

## Common Problems

**`HTTP 403` from SEC EDGAR**  
The `SEC_USER_AGENT` environment variable is not set, or it still has a placeholder value.
SEC requires a real name and email on every request. Set it and re-run.

**`HTTP 429` from Wikidata**  
You hit the rate limit. The script will wait and retry. If it keeps happening, you may have
parallelism somewhere — script 04 should run single-threaded.

**`ServiceUnavailable` when connecting to Neo4j**  
Neo4j Desktop is not running, or the `rag-kg` database is not started. Open Neo4j Desktop,
start the database, then re-run.

**Metal GPU stall during evaluation (Mac)**  
If inference hangs after around 25 examples, this is a known MLX buffer accumulation issue.
The `run_s4_final.py` and `run_a1_ablation.py` scripts already work around it using
subprocess-per-batch (fresh Python process every 28 examples). If you're running inference
directly, call `mx.eval(mx.array([0])); mx.clear_cache()` after every generation call.

**Mac sleeps during a long evaluation run**  
Prefix your command with `caffeinate -i` to prevent idle sleep. For example:
```bash
caffeinate -i .venv_mlx/bin/python3 run_s4_final.py
```

**`P=0.73` precision — looks suspiciously high**  
If you compute precision using all rows of `event_ticker_pairs_ff.parquet` as ground truth,
you will get inflated precision because most rows are `is_affected=False`. Filter to
`pairs[pairs['is_affected'] == True]` before computing metrics. The evaluation scripts
already do this correctly.

**RAFT adapter missing `num_layers` in config**  
MLX requires `num_layers: 32` in `adapter_config.json` but PEFT-format adapters don't
include it. The config in `models/raft_qlora_kaggle/adapter_config.json` already has
this field added. If you download a fresh adapter from Kaggle and it fails to load,
add `"num_layers": 32` to the adapter config manually.

---

## Locked Design Decisions

Some numbers and choices in this project were pre-registered before results were seen and
cannot be changed without a `decisions_log.md` entry explaining why. The main ones to know:

- **Affected threshold:** 1.5× rolling 60-day volatility (sensitivity confirmed at 2×)
- **Event window:** 5 trading days post-filing
- **Primary benchmark:** Fama-French (FF) — not LOO, which is self-referential for
  this supply-chain-dense universe
- **Training / test split:** T1 = 2024-07-01, T2 = 2025-07-01
- **Base model:** Llama 3.1 8B Instruct (€0 budget constraint; locked to prevent
  swapping models post-hoc after seeing results)

If you need to change any of these, add an entry to `decisions_log.md` with the date,
what changed, and why, before touching the code.

---

## Reproducing from Scratch vs. Incremental Runs

If you are cloning this repository and want to reproduce everything from scratch,
run all scripts in the order listed above. The full pipeline from raw tickers to final
evaluation takes roughly:

- Stage 1 (KG): 2–4 hours (mostly network time from EDGAR and Wikidata)
- Stage 2 (labelling): 1–2 hours
- Stage 3 (retrieval): 30 minutes
- Stage 4 training (Kaggle): ~2 hours
- Stage 4 evaluation (Mac): ~5 hours for 292 examples per system

If you just want to re-run the evaluation on the existing dataset and adapter:

```bash
source .venv_mlx/bin/activate
caffeinate -i .venv_mlx/bin/python3 run_s4_final.py
caffeinate -i .venv_mlx/bin/python3 run_a1_ablation.py
python 25_statistical_tests.py --label ff
```

If you only want to try the model interactively:

```bash
source .venv_mlx/bin/activate
mlx_lm.generate \
  --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
  --adapter-path models/raft_qlora_kaggle \
  --max-tokens 256 \
  --prompt "TSMC filed an 8-K disclosing a supply disruption at its N3 fab. Which semiconductor and automotive firms are most likely to be affected, and why?"
```
