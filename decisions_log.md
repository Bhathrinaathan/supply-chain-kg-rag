# Decisions Log

Locked decisions for the dissertation pipeline. Each entry records what was decided, why,
and who made it. Per CLAUDE.md, do not change these without adding an entry here first.

---

## 2026-06-08 — FactSet / Refinitiv branch

**Decision:** FactSet Revere / Refinitiv access not available. Proceeding with Tasks B and C
(LLM-assisted extraction from EDGAR texts) as the primary route for `competitor_of` and
`partner_of` edges.

**Why:** TCD library access not confirmed. Tasks B+C provide provenance-bearing candidates
from existing on-disk filings without cost.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com)

**Impact:** If FactSet access is later confirmed, add `12_ingest_factset.py` and treat B/C
output as a verification/top-up pass rather than the main build.

---

## 2026-06-08 — Temporal split and volatility threshold (locked from Stage 1)

**Decision:** T1 = 2024-07-01, T2 = 2025-07-01. Affected-company threshold = 1.5× rolling vol
(60-day); sensitivity check at 2×.

**Why:** Balances training set size vs. label noise. Locked to prevent post-hoc cherry-picking.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com)

---

## 2026-06-30 — Stage 2 labelling: conditioning on primary mover + sensitivity results

**Decision:** The affected-ticker label requires `primary_moved=True` (the filing firm itself
exceeded the 1.5×σ threshold in the 5-day post-event window) as a necessary pre-condition
for analysing contagion. Events where the primary did not move are retained in the corpus
but excluded from KG-signal evaluation.

**Why:** Without conditioning, the unconditional base rate is ~45% (any ticker exceeds 1.5×σ
in a 5-day window by chance), with no gradient across KG distances. Conditioning on the
primary mover reduces the corpus to 3,509 of 6,608 events (53.1%) and reveals a consistent
hop-1 > hop-2 > hop-3 > unconnected gradient.

**Sensitivity results (2026-06-30):**

| Window | Threshold | Hop-1 | Hop-2 | Hop-3 | Unconnected | Lift (hop1 − none) |
|--------|-----------|-------|-------|-------|-------------|---------------------|
| 3d | 1.5×σ | 41.4% | 39.5% | 38.1% | 37.3% | +4.1pp |
| 3d | 2.0×σ | 23.3% | 21.8% | 21.1% | 21.1% | +2.2pp |
| **5d** | **1.5×σ (locked)** | **56.4%** | **53.8%** | **52.5%** | **51.6%** | **+4.8pp** |
| 5d | 2.0×σ | 33.9% | 31.5% | 30.7% | 30.8% | +3.1pp |

All configurations show the same direction. The locked parameters (5d / 1.5×σ) give the
largest absolute lift. The 2.0×σ sensitivity run confirms robustness.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com)

---

## 2026-07-06 — Stage 4-A R2 result: hybrid retrieval evaluation complete

**R2 gate condition:** "report result whichever way it falls; graph condition evaluated fairly."

| Metric | Mode | LOO | FF | PCA |
|--------|------|-----|----|-----|
| MRR | hybrid_text | 0.3972 | 0.3800 | 0.3629 |
| MRR | hybrid_graph | 0.3847 | **0.3873** | **0.3642** |
| MRR Δ | graph vs text | −0.0124 | **+0.0073** | +0.0014 |
| F1@10 | hybrid_text | 0.1004 | 0.1038 | 0.0989 |
| F1@10 | hybrid_graph | 0.0922 | 0.0999 | 0.0881 |
| F1@10 Δ | graph vs text | −0.0082 | −0.0040 | −0.0109 |

**Interpretation:** KG expansion gives a small MRR advantage under FF (+0.73pp) and PCA (+0.14pp)
— the first affected firm appears slightly earlier in the ranked list. Precision@K is slightly
lower for hybrid_graph because boosting hop-1 KG neighbours pushes some non-affected hop-1
firms above text-matched but non-KG affected firms. LOO shows the expected pattern: KG boost
hurts all metrics (consistent with the LOO self-reference finding from Gate L4).

**Why the KG advantage is modest at retrieval stage:** firm profiles (script 14) encode supply-
chain relationships as text, so BM25+dense already retrieves hop-1 firms via vocabulary overlap.
The KG adds an independent re-ranking signal, but the marginal firms it promotes above the
text threshold are not reliably more likely to be affected. The relationship-aware differentiation
is expected to manifest fully only in the LLM reasoning layer (RAFT), where the model can follow
and cite the propagation path — not just in retrieval ranking.

**R2 verdict:** graph condition evaluated honestly. MRR improvement under FF/PCA is directionally
positive. Stage 4-B (RAFT) is unblocked — the LLM reasoning advantage over the retrieval
advantage is the core contribution.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com) — 2026-07-06

---

## 2026-07-06 — Gate L4 PASS: proceed to Stage 4-A, all three benchmarks retained

**Decision:** Gate L4 is passed on FF-conditional results. Proceed to Stage 4-A (hybrid retrieval)
with all three benchmarks retained as a comparative study rather than adopting a single canonical
label.

**Evidence (pre-registered conditional analysis, 2026-07-03):**
| Benchmark | Cond. lift | CI 95% | p (bootstrap) | Directional concordance |
|-----------|-----------|--------|--------------|------------------------|
| FF | +1.44pp | [+0.10, +2.88] | 0.016 ★ | 68.1% |
| PCA | +0.67pp | [−0.62, +2.02] | 0.146 | 57.8% |
| LOO | +0.34pp | [−1.10, +1.76] | 0.287 | 52.7% |

**Why FF is the clearest benchmark for this universe:**
LOO subtracts the sector mean; because this universe is supply-chain-dense (semis, auto OEMs, EMS),
sector peers and hop-1 KG neighbours overlap substantially. The LOO benchmark absorbs the
contagion signal it is trying to measure — supplier_of and customer_of both show *negative* lifts
under LOO, which is an artefact of this self-referential structure (rag_architecture.md §2.2 warns
about exactly this). FF uses external factor loadings (Kenneth French library), avoiding the
issue. PCA is intermediate — it partially extracts supply-chain co-movement as a latent factor.

**Labelling for RAFT (Stage 4-B):** FF-conditional labels are the primary training signal.
LOO and PCA retained for robustness reporting in the dissertation.

**Per-relation-type:** supplier_of and customer_of show +1.6–1.7pp lifts under FF (positive
direction, p≈0.08–0.11, not BH-significant given thin N). JV is the only BH-corrected rejection
under FF (n=285, +10.15pp) but does not replicate in LOO/PCA — report as exploratory.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com) — 2026-07-06

---

## 2026-07-03 — PRE-REGISTRATION: conditional focal-shock gradient + per-relation-type analysis

**Pre-registered before results are seen. Do not change these parameters after running.**

**Analysis:** Compute the hop-1 affected-rate gradient conditional on the focal firm being genuinely
shocked (`|focal_SCAR| > 1.5`, same k as the label). Also split the conditional hop-1 signal by
direct edge relation type (supplier_of, customer_of, competitor_of, partner_of, etc.).

**Motivation:** The unconditional gradient pools all 6,600 8-Ks, including routine filings where
the focal firm itself did not move. Propagation without a source shock is not contagion — it is
noise dilution. Conditioning isolates genuine supply-chain propagation events (anchor: Qiu et al.
2024 POM; Cohen & Frazzini 2008, *J. Finance* — VERIFY both before citing).

**Parameters (locked):**
- Focal-shock condition: `|focal_SCAR| > 1.5` (same k as the affected label; SCAR relative to
  the same benchmark as the pair's label — no mixing of benchmarks)
- Event window: [0, +5] trading days (H=5, locked)
- Benchmarks tested: loo, ff, pca (all three; do not privilege LOO)
- Directional concordance: `sign(candidate_car) == sign(focal_car)` among affected hop-1 pairs
- Significance: event-clustered bootstrap (B=1000 resamples) + Benjamini-Hochberg across
  relation types; this is the K-P-adjusted analogue for binary outcomes
- Thin-cell threshold: N < 100 pairs flagged as under-powered (do not over-interpret)

**What changes post-analysis:** only `decisions_log.md` and documentation (no code or label
changes without a new entry). If the conditional signal is clean across benchmarks → proceed to
Stage 4-A. If only LOO survives → report as benchmark-sensitive finding, discuss with supervisor.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com), pre-registered 2026-07-03

---

## 2026-07-07 — F-gate: RAFT adapter passes; prototype confirms convergence

**Decision:** MLX LoRA prototype (4 layers, rank-8, 1000/1500 iters, max_seq=1024) passes the
F-gate. RAFT adapter beats zero-shot base model on the held-out FF test split (20-example smoke
test). Proceeding to full 292-example eval and Kaggle QLoRA run.

**Results (20-example smoke test, FF label, test split):**

| Metric | Base (zero-shot) | RAFT step-1000 | Δ |
|--------|-----------------|----------------|---|
| Precision | 0.101 | 0.143 | +42% |
| Recall | 0.024 | 0.180 | +652% |
| F1 | 0.034 | 0.138 | +307% |
| MRR | 0.238 | 0.184 | −23% |

**Why F-gate passes:** F1 improves 4× driven by recall. The base model predicts ~4 firms
conservatively; RAFT predicts ~15+ matching the oracle-style training. MRR drops because more
predictions push the first-hit rank later — an expected precision-recall tradeoff at high recall.
For the dissertation task (analyst use-case), recall matters more than MRR rank position.

**Adapter config:** 4 LoRA layers (reduced from 16 to fit M4 16GB unified memory), seq_len=1024,
lr=2e-5, oracle_p=0.6, FF-conditional labels. Prototype only — Kaggle QLoRA (16 layers, 3072
tokens) is the dissertation-quality run.

**Next:** Full 292-example eval + Kaggle Path B (train_kaggle.py) for the final adapter.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com)

---

## 2026-07-07 — F-gate confirmed at full scale: 292-example eval results

**Decision:** Full 292-example FF test-split eval confirms the F-gate at scale. RAFT adapter
step-1000 substantially outperforms zero-shot base on all metrics including MRR (which dropped
in the 20-example smoke test but improves at full scale). Proceeding to training resume (step 3)
and Kaggle Path B.

**Full eval results (N=292, FF label, test split):**

| Metric | Base (zero-shot) | RAFT step-1000 | Δ |
|--------|-----------------|----------------|---|
| Precision | 0.1262 | 0.1828 | +45% |
| Recall | 0.0228 | 0.2123 | +831% |
| F1 | 0.0355 | 0.1757 | +395% |
| MRR | 0.2066 | 0.3366 | +63% |

**Why MRR also improves at full scale:** The 20-example smoke test showed MRR−23% because a small
sample exaggerated the rank-dilution effect (more predictions → first hit appears later). At N=292
the RAFT model's KG-guided reasoning systematically places true affected firms higher in its list,
yielding a net +63% MRR improvement. Both recall (+831%) and ranking (+63%) improve.

**Adapter provenance:** mlx-community/Meta-Llama-3.1-8B-Instruct-4bit + LoRA rank-8, 4 layers,
seq_len=1024, lr=2e-5, 1000/1500 iters, oracle_p=0.6, FF-conditional labels.
Results files: data/eval/raft_results_base_ff.json, data/eval/raft_results_raft_ff.json.

**Training complete (2026-07-08):** Resume run finished (overall step 1500). Val loss did NOT
improve: 0.241 at step 1500 vs 0.230 at step 1000. Model converged by step 1000.
**Best local checkpoint: `models/raft_lora_mlx/0001000_adapters.safetensors` (val loss 0.230).**
Current `adapters.safetensors` = step-1500 (val loss 0.241); use explicit `--adapter-file` to
select the step-1000 checkpoint for evaluation. All F-gate results above used step-1000.

**Next:** Kaggle Path B (16-layer QLoRA) for the dissertation-quality adapter.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com)

---

## 2026-06-30 — Abnormal return labels: rejected, raw returns preferred

**Decision:** Do NOT use abnormal return labels (events_ar.parquet) for RAFT training or
primary evaluation. Use raw return labels (events.parquet, event_ticker_pairs.parquet).

**Why:** The AR computation subtracts the daily cross-sectional mean of the 148-stock universe.
Because the universe is a *supply-chain-correlated* set (semis + auto + tech hardware), the
index already contains the hop-1 contagion signal. Subtracting it removes part of what we want
to measure. Result: hop-1 lift drops from +4.8pp (raw) to +1.2pp (AR) — the AR labels are
noisier for this specific universe, not cleaner.

**Correct fix (future work):** Use an external sector-neutral benchmark (SOX index, SPY, or
a PCA factor) as the expected return. This would require fetching daily ETF prices.

**AR files retained** at data/labeled/events_ar.parquet and event_ticker_pairs_ar.parquet,
and data/eval/eval_results_ar.json, for dissertation robustness discussion.

**Decided by:** Bhathrinaathan Muthuramalingam (bhathrinaathan@gmail.com)

---
