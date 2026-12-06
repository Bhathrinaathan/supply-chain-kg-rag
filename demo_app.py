#!/usr/bin/env python3
"""
demo_app.py — Interactive demo for the Supply-Chain RAG + RAFT dissertation.

Usage (activate .venv first):
    source .venv/bin/activate
    streamlit run demo_app.py

Live inference requires .venv_mlx and the MLX model downloaded.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ── page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Supply-Chain RAG Demo",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).parent

# ── data loading ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading evaluation data…")
def load_data():
    test_path = ROOT / "data/raft/test.jsonl"
    preds_path = ROOT / "data/eval/baseline_suite_ff_predictions.json"
    s4_path    = ROOT / "data/eval/s4_per_example.jsonl"
    a1_path    = ROOT / "data/eval/a1_per_example.jsonl"
    metrics_path = ROOT / "data/eval/baseline_suite_ff.json"
    stat_path    = ROOT / "data/eval/stat_tests_ff.json"

    test_events = [json.loads(l) for l in test_path.read_text().strip().split("\n")]
    preds       = json.loads(preds_path.read_text())
    metrics     = json.loads(metrics_path.read_text())

    gt_all  = preds["ground_truth"]
    s0_all  = preds["predictions"]["S0"]
    s4_all  = preds["predictions"]["S4"]
    a1_all  = preds["predictions"].get("A1", s4_all)  # A1 ≈ base model, same prompts

    s4_map = {int(json.loads(l)["idx"]): json.loads(l)["out"]
              for l in s4_path.read_text().strip().split("\n")}
    a1_map = {int(json.loads(l)["idx"]): json.loads(l)["out"]
              for l in a1_path.read_text().strip().split("\n")}

    stat = json.loads(stat_path.read_text()) if stat_path.exists() else {}

    return test_events, gt_all, s0_all, s4_all, a1_all, s4_map, a1_map, metrics, stat

def prf(pred: list, gt: list):
    ps, gs = set(pred), set(gt)
    if not gs: return 0.0, 0.0, 0.0
    tp = len(ps & gs)
    p  = tp / len(ps) if ps else 0.0
    r  = tp / len(gs)
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1

def label_tickers(pred: list, gt: list):
    gs = set(gt)
    return [(t, t in gs) for t in pred]

# ── aggregate metrics table ──────────────────────────────────────────────────
def render_metrics_table(metrics: dict):
    rows = []
    order = ["S0", "S1", "S2", "S3", "S4", "S4P"]
    labels = {
        "S0": "S0 — Sector co-movement",
        "S1": "S1 — LLM-only (no retrieval)",
        "S2": "S2 — LLM + RAG text",
        "S3": "S3 — LLM + RAG + KG",
        "S4": "S4 — RAFT, stored oracle context",
        "S4P": "S4′ — RAFT, genuine retrieval (proposed ★)",
    }
    for sid in order:
        m = metrics["systems"].get(sid)
        if not m:
            continue
        rows.append({
            "System": labels.get(sid, sid),
            "Precision": f'{m.get("precision", 0):.3f}',
            "Recall":    f'{m.get("recall",    0):.3f}',
            "F1":        f'{m.get("f1",        0):.3f}',
            "MRR":       f'{m.get("mrr",       0):.3f}',
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

# ── sidebar ──────────────────────────────────────────────────────────────────
def build_sidebar(test_events):
    st.sidebar.markdown("## 🔗 Supply-Chain RAG Demo")
    st.sidebar.caption("Bhathrinaathan Muthuramalingam · TCD M.Sc. 2026")
    st.sidebar.divider()

    tickers = sorted({e["primary_ticker"] for e in test_events})
    chosen  = st.sidebar.multiselect("Filter by focal firm", tickers,
                                     placeholder="All firms")
    hop1_only = st.sidebar.checkbox("Only events with ≥1 hop-1 affected", value=False)

    filtered = [
        (i, e) for i, e in enumerate(test_events)
        if (not chosen or e["primary_ticker"] in chosen)
        and (not hop1_only or len(e.get("hop1_affected", [])) > 0)
    ]

    if not filtered:
        st.sidebar.warning("No events match filter.")
        return None

    options = {
        f'{e["primary_ticker"]} | {e["filing_date"]} | affected={e["affected_count"]}': i
        for i, e in filtered
    }
    sel_label = st.sidebar.selectbox("Select event", list(options.keys()), index=0)
    sel_idx   = options[sel_label]

    st.sidebar.divider()
    st.sidebar.markdown(f"**Total test events:** {len(test_events)}")
    st.sidebar.markdown(f"**Filtered:** {len(filtered)}")

    return sel_idx

# ── ticker badge ─────────────────────────────────────────────────────────────
def badge(ticker: str, correct: bool) -> str:
    colour = "#1a7a3c" if correct else "#8b0000"
    bg     = "#d6f0e0" if correct else "#fde8e8"
    mark   = "✓" if correct else "✗"
    return (
        f'<span style="background:{bg};color:{colour};border:1px solid {colour};'
        f'border-radius:4px;padding:2px 6px;margin:2px;display:inline-block;'
        f'font-family:monospace;font-size:0.82rem;">'
        f'{mark} {ticker}</span>'
    )

# ── event overview ────────────────────────────────────────────────────────────
def render_event_overview(ev, gt, s0_pred, s4_pred, a1_pred, s4_out, a1_out):
    hop1 = ev.get("hop1_affected", [])

    # Event card
    user_msg = ev["messages"][1]["content"] if len(ev["messages"]) > 1 else ""
    first_line = next(
        (l for l in user_msg.split("\n") if l.startswith("On ")), user_msg[:120]
    )

    st.markdown(
        f"""
        <div style="background:#f0f4ff;border-left:4px solid #2a5caa;
                    border-radius:6px;padding:1rem 1.2rem;margin-bottom:1rem;">
        <b style="font-size:1.1rem;">{ev['primary_ticker']} — {ev['filing_date']}</b><br/>
        <span style="color:#444;font-size:0.9rem;">{first_line[:200]}</span><br/>
        <span style="color:#666;font-size:0.82rem;">
            Ground truth: <b>{len(gt)}</b> firms affected &nbsp;|&nbsp;
            Hop-1 hits: <b>{len(hop1)}</b>
            {(' (' + ', '.join(hop1[:4]) + ')') if hop1 else ''}
        </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Per-system columns
    col_labels = [
        ("S0", "Sector baseline", s0_pred),
        ("S1–S3", "Base LLM (A1 proxy)", a1_pred),
        ("S4 ★", "RAFT (proposed)", s4_pred),
        ("GT", "Ground truth", gt),
    ]

    cols = st.columns(4)
    for col, (sid, title, pred) in zip(cols, col_labels):
        with col:
            is_gt = sid == "GT"
            if is_gt:
                p, r, f1 = 1.0, 1.0, 1.0
            else:
                p, r, f1 = prf(pred, gt)

            st.markdown(f"**{sid}** — {title}")
            st.caption(
                f"P={p:.2f}  R={r:.2f}  F1={f1:.2f}  ({len(pred)} firms)"
                if not is_gt else f"{len(gt)} affected firms"
            )

            badges = "".join(
                badge(t, t in set(gt)) for t in pred
            ) if not is_gt else "".join(
                f'<span style="background:#e8f5e9;color:#1a7a3c;border:1px solid #1a7a3c;'
                f'border-radius:4px;padding:2px 6px;margin:2px;display:inline-block;'
                f'font-family:monospace;font-size:0.82rem;">{t}</span>'
                for t in sorted(pred)[:30]
            )
            if len(pred) > 30 and not is_gt:
                badges += f'<span style="color:#888;font-size:0.8rem;"> +{len(pred)-30} more</span>'
            st.markdown(
                f'<div style="min-height:120px;max-height:320px;overflow-y:auto;'
                f'padding:4px;border:1px solid #ddd;border-radius:6px;">{badges}</div>',
                unsafe_allow_html=True,
            )

    st.divider()

    # Model reasoning
    st.markdown("#### S4 — RAFT Model Reasoning")
    if s4_out:
        st.text_area("S4 output (RAFT, QLoRA Kaggle adapter)", value=s4_out,
                     height=200, disabled=True)
    else:
        st.info("S4 model output not available for this event.")

    if a1_out:
        with st.expander("A1 — Base model output (for comparison)"):
            st.text_area("A1 output (no RAFT adapter)", value=a1_out,
                         height=160, disabled=True)


# ── aggregate metrics tab ─────────────────────────────────────────────────────
def render_aggregate(metrics, stat):
    st.subheader("System comparison (n=292 test events, FF benchmark)")
    render_metrics_table(metrics)

    st.divider()
    st.markdown("#### Statistical tests")

    tests = {
        "S4 vs S0 (bootstrap ΔF1)": stat.get("S4_vs_S0", {}),
        "S4 vs A1 (bootstrap ΔF1)": stat.get("S4_vs_A1", {}),
    }
    for label, t in tests.items():
        if t:
            delta = t.get("delta_f1", t.get("delta", 0))
            p     = t.get("p_two_sided", t.get("p", 1))
            sig   = "★ significant" if p < 0.05 else "not significant"
            colour = "#d32f2f" if p < 0.05 else "#555"
            st.markdown(
                f"**{label}**: ΔF1 = {delta:+.4f} &nbsp; p = {p:.4f} "
                f'<span style="color:{colour}">({sig})</span>',
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("#### Gate L4 — KG hop-1 contagion signal (FF, conditional)")
    st.markdown("""
| Metric | Value |
|--------|-------|
| Events in conditional corpus | 1,677 |
| Firm-event pairs | 245,579 |
| Hop-1 lift vs unconnected | **+1.44 pp** |
| 95% CI | [+0.10, +2.88] |
| p (event-clustered bootstrap) | **0.016** ★ |

The knowledge graph hop-1 signal is statistically significant (α=0.05).
`joint_venture_with`: +10.15 pp (BH-corrected significant, n=285 pairs).
""")

    st.divider()
    st.markdown("#### RAFT training summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Training steps", "276")
    col2.metric("Final loss", "0.221")
    col3.metric("Adapter size", "80 MB")
    col4.metric("Hardware", "Kaggle T4×2")


# ── live inference tab ────────────────────────────────────────────────────────
def render_live_inference(ev, s4_out):
    st.markdown("""
**Live inference** runs the RAFT adapter on one event via the `.venv_mlx` environment.
It takes approximately **20–30 seconds** per example on an M4 Mac.
""")

    user_msg = ev["messages"][1]["content"] if len(ev["messages"]) > 1 else ""
    st.text_area("Prompt (user turn)", user_msg[:600] + "…", height=160, disabled=True)

    if st.button("▶ Run RAFT adapter (live)"):
        with st.spinner("Running MLX inference… (~25 seconds)"):
            try:
                script = textwrap.dedent(f"""
import json, sys
sys.path.insert(0, '{ROOT!s}')
import mlx.core as mx
from mlx_lm import load, generate
model, tok = load('mlx-community/Meta-Llama-3.1-8B-Instruct-4bit',
                  adapter_path='{ROOT!s}/models/raft_qlora_kaggle')
msgs = {json.dumps(ev['messages'][:2])}
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
out = generate(model, tok, prompt=prompt, max_tokens=300, verbose=False)
mx.eval(mx.array([0])); mx.clear_cache()
print(out)
""")
                result = subprocess.run(
                    [str(ROOT / ".venv_mlx/bin/python3"), "-c", script],
                    capture_output=True, text=True, timeout=120
                )
                live_out = result.stdout.strip() if result.returncode == 0 else result.stderr
                st.markdown("**Live RAFT output:**")
                st.code(live_out, language=None)

                if s4_out:
                    st.divider()
                    st.markdown("**Pre-computed S4 output (for comparison):**")
                    st.code(s4_out[:500], language=None)
            except subprocess.TimeoutExpired:
                st.error("Inference timed out after 120s.")
            except Exception as ex:
                st.error(f"Error: {ex}")

    if st.button("▶ Run BASE model (no adapter)"):
        with st.spinner("Running base model… (~20 seconds)"):
            try:
                script = textwrap.dedent(f"""
import json, sys
sys.path.insert(0, '{ROOT!s}')
import mlx.core as mx
from mlx_lm import load, generate
model, tok = load('mlx-community/Meta-Llama-3.1-8B-Instruct-4bit')
msgs = {json.dumps(ev['messages'][:2])}
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
out = generate(model, tok, prompt=prompt, max_tokens=200, verbose=False)
mx.eval(mx.array([0])); mx.clear_cache()
print(out)
""")
                result = subprocess.run(
                    [str(ROOT / ".venv_mlx/bin/python3"), "-c", script],
                    capture_output=True, text=True, timeout=120
                )
                live_out = result.stdout.strip() if result.returncode == 0 else result.stderr
                st.markdown("**Live BASE model output (no RAFT):**")
                st.code(live_out, language=None)
            except Exception as ex:
                st.error(f"Error: {ex}")


# ── KG context tab ───────────────────────────────────────────────────────────
def render_kg_context(ev):
    hop1 = ev.get("hop1_affected", [])
    st.markdown("#### Knowledge graph context")
    st.markdown(f"""
**Focal firm:** `{ev['primary_ticker']}` on {ev['filing_date']}

**Hop-1 firms in the KG** that were also materially affected (|SCAR| > 1.5σ, [0,+5]d):
""")
    if hop1:
        for t in hop1:
            st.markdown(f"- `{t}` — direct KG neighbour, affected ✓")
    else:
        st.markdown("_No hop-1 KG neighbours were affected in this event._")

    st.markdown("---")
    st.markdown("""
The **7 KG edge types** used for hop-expansion:

| Edge type | Count | Source |
|---|---|---|
| `supplier_of` | 633 | Apple PDFs, EDGAR |
| `customer_of` | 634 | EDGAR ASC 280 |
| `competitor_of` | 191 | EDGAR 10-K, manual |
| `partner_of` | 53 | Press releases, manual |
| `joint_venture_with` | 33 | EDGAR, manual |
| `subsidiary_of` | 867 | Wikidata |
| `parent_of` | 199 | Wikidata |
| **Total** | **2,610** | — |

**Audit:** GATE 1 PASS (0 edges missing source_url) · GATE 2 PASS (time-filtered)
""")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    test_events, gt_all, s0_all, s4_all, a1_all, s4_map, a1_map, metrics, stat = load_data()

    sel_idx = build_sidebar(test_events)
    if sel_idx is None:
        st.stop()

    ev     = test_events[sel_idx]
    gt     = gt_all[sel_idx]
    s0_pred = s0_all[sel_idx]
    s4_pred = s4_all[sel_idx]
    a1_pred = a1_all[sel_idx]
    s4_out  = s4_map.get(sel_idx, "")
    a1_out  = a1_map.get(sel_idx, "")

    st.title("Supply-Chain RAG + RAFT — Demo")
    st.caption("Bhathrinaathan Muthuramalingam · TCD M.Sc. Dissertation 2026")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Event Comparison",
        "📈 Aggregate Results",
        "▶ Live Inference",
        "🔗 KG Context",
    ])

    with tab1:
        render_event_overview(ev, gt, s0_pred, s4_pred, a1_pred, s4_out, a1_out)

    with tab2:
        render_aggregate(metrics, stat)

    with tab3:
        render_live_inference(ev, s4_out)

    with tab4:
        render_kg_context(ev)


if __name__ == "__main__":
    main()
