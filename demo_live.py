#!/usr/bin/env python3
"""
demo_live.py — Live inference + six-system comparison demo
Supply-Chain RAG + RAFT · Bhathrinaathan Muthuramalingam · TCD M.Sc. 2026

Usage (must activate .venv_mlx first):
    source .venv_mlx/bin/activate
    streamlit run demo_live.py
"""
from __future__ import annotations

import json
import queue
import re
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import streamlit as st

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Supply-Chain RAG · Live Demo",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT      = Path(__file__).parent
VENV_PY   = str(ROOT / ".venv_mlx/bin/python3")
MODEL_ID  = "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
ADAPTER   = str(ROOT / "models/raft_qlora_kaggle")
MAX_TOK   = 350

SYSTEM_PROMPT = (
    "You are a financial analyst specialising in supply chain risk and equity impact "
    "assessment for the technology hardware, semiconductor, and automotive sectors. "
    "Use the provided company profiles and supply chain relationship context to identify "
    "which companies are likely to experience significant abnormal stock price movement "
    "following the described event. Cite the specific supply chain relationships."
)

# ── featured events (ticker, date → test_idx) ────────────────────────────────
FEATURED = [
    {
        "label":   "NVDA — Earnings (2024-11-20)",
        "ticker":  "NVDA",
        "date":    "2024-11-20",
        "test_idx": 193,
        "filing":  "quarterly earnings report",
        "detail": (
            "NVIDIA reported record Q3 FY2025 revenue of $35.1 billion, up 94% year-over-year, "
            "driven by Data Center revenue of $30.8 billion. Blackwell GPU production ramp ahead "
            "of schedule; full-year guidance raised significantly above consensus."
        ),
    },
    {
        "label":   "AAPL — iPhone 16 Launch (2024-09-10)",
        "ticker":  "AAPL",
        "date":    "2024-09-10",
        "test_idx": 0,
        "filing":  "Regulation FD disclosure",
        "detail": (
            "Apple discloses iPhone 16 specifications, A18 Pro chip design-win confirmations "
            "with audio and RF supplier partnerships. Camera module supply agreements finalised "
            "for Cirrus Logic, Qorvo, Skyworks, and Texas Instruments as component suppliers."
        ),
    },
    {
        "label":   "NVDA — March outlook (2025-03-07)",
        "ticker":  "NVDA",
        "date":    "2025-03-07",
        "test_idx": 194,
        "filing":  "8-K — material event disclosure",
        "detail": (
            "NVIDIA disclosed updated Blackwell architecture shipment timeline and announced "
            "expanded HBM3E memory partnerships for AI training cluster deployments. "
            "AMD, Broadcom, and Marvell named as ecosystem partners in the filing."
        ),
    },
    {
        "label":   "MU — HBM outlook (2024-09-25)",
        "ticker":  "MU",
        "date":    "2024-09-25",
        "test_idx": 181,
        "filing":  "quarterly earnings — DRAM / NAND pricing",
        "detail": (
            "Micron reported fiscal Q4 results with $1.1B HBM3E memory revenue. Management "
            "guided for continued AI-driven DRAM demand and tight HBM supply through 2025. "
            "NVIDIA named as the primary HBM3E customer for H100 and H200 GPU modules."
        ),
    },
    {
        "label":   "TSLA — Q3 earnings (2024-10-23)",
        "ticker":  "TSLA",
        "date":    "2024-10-23",
        "test_idx": 274,
        "filing":  "8-K — Q3 2024 earnings",
        "detail": (
            "Tesla reported Q3 2024 earnings with automotive revenue of $20.0 billion and "
            "record energy storage deployments of 6.9 GWh. Vehicle deliveries of 462,890. "
            "Management guided for 20-30% volume growth in 2025 on new model launches."
        ),
    },
]

# ── "S3 shines" cases: LLM beats sector baseline ─────────────────────────────
# Selected where A1 (=S3) TPs ≥ S0 TPs and the supply-chain reasoning is the cause.
# S0 fails on these because affected firms are OUTSIDE the focal firm's sector.
BEST_S3 = [
    {
        "label":    "AMKR — Earnings (2025-02-10)  ★ S3 beats S0",
        "ticker":   "AMKR",
        "date":     "2025-02-10",
        "test_idx": 34,
        "filing":   "quarterly earnings — semiconductor packaging",
        "detail": (
            "Amkor Technology reported Q4 2024 earnings. Amkor packages chips for Apple's "
            "iPhone and Mac product lines (listed on Apple Supplier Responsibility FY2023). "
            "GlobalFoundries is a foundry partner. S0 sector baseline predicts only EMS peers "
            "(Celestica, Jabil, etc.) and misses AAPL and GFS entirely."
        ),
        "why_s3_wins": (
            "S0 sectors: EMS/semiconductor packaging — no Apple, no GlobalFoundries. "
            "S3 crosses the sector boundary via the KG supplier_of edge AMKR→AAPL "
            "and correctly identifies Apple as a downstream customer that will react."
        ),
    },
    {
        "label":    "IBM — Earnings (2024-10-23)  ★ S3 beats S0",
        "ticker":   "IBM",
        "date":     "2024-10-23",
        "test_idx": 121,
        "filing":   "quarterly earnings — technology services & consulting",
        "detail": (
            "IBM reported Q3 2024 results. IBM holds a joint venture with STMicroelectronics "
            "(Albany Nanotech R&D hub) documented in STM's SEC filings. S0 sector baseline "
            "predicts only IT services peers (MSFT, CSCO, HPE, etc.) — none of which were "
            "affected. The model identifies ON and STM via cross-sector supply chain reasoning."
        ),
        "why_s3_wins": (
            "S0 sectors: IT services — 18 tech services peers, 0 TPs. "
            "S3 identifies STMicroelectronics via the IBM–STM joint_venture_with edge "
            "and ON Semiconductor as a related semiconductor play, getting 2 TPs "
            "from just 7 predictions (29% precision vs S0's 0/18)."
        ),
    },
    {
        "label":    "INTC — CEO departure (2024-12-03)  ★ S3 precision wins",
        "ticker":   "INTC",
        "date":     "2024-12-03",
        "test_idx": 134,
        "filing":   "8-K item 5.02 — departure of principal officers",
        "detail": (
            "Intel filed an 8-K disclosing a change in principal officers (Pat Gelsinger's "
            "departure as CEO, announced December 2024). AMD, Broadcom, and Marvell — all "
            "hop-1 KG neighbours — moved significantly. S0 gets 7 TPs from 44 predictions; "
            "S3/S4 match with 3 TPs from just 5 predictions."
        ),
        "why_s3_wins": (
            "Same TP count as S0 (3 each), but S3 precision is 3/5 = 60% vs S0's 7/44 = 16%. "
            "The LLM correctly focuses on Intel's direct competitors (AMD, AVGO, MRVL) "
            "while S0 floods the output with all 44 semiconductor sector peers."
        ),
    },
    {
        "label":    "AMBA — Earnings (2025-05-29)  ★ S3 precision wins",
        "ticker":   "AMBA",
        "date":     "2025-05-29",
        "test_idx": 29,
        "filing":   "quarterly earnings — AI camera SoC",
        "detail": (
            "Ambarella reported Q1 FY2026 results. Only 4 firms were affected (small event). "
            "S0 predicts 44 semiconductor peers (2 TPs: ARM, ON). S3 predicts 7 firms "
            "with 2 TPs (ON, STM) — same hit count but far higher precision. "
            "ON Semiconductor and STM are direct KG neighbours of AMBA."
        ),
        "why_s3_wins": (
            "Both S0 and S3 get 2 TPs, but S3 precision is 2/7 = 29% vs S0's 2/44 = 4.5%. "
            "In a real analyst workflow, 7 names to check beats 44 — the LLM system "
            "is actionable where the sector baseline is not."
        ),
    },
]

# ── load pre-computed predictions ─────────────────────────────────────────────
@st.cache_data(show_spinner="Loading pre-computed predictions…")
def load_predictions():
    preds_path = ROOT / "data/eval/baseline_suite_ff_predictions.json"
    test_path  = ROOT / "data/raft/test.jsonl"
    s4_path    = ROOT / "data/eval/s4_per_example.jsonl"
    a1_path    = ROOT / "data/eval/a1_per_example.jsonl"

    with open(preds_path) as f:
        preds_data = json.load(f)

    with open(test_path) as f:
        test_examples = [json.loads(l) for l in f]

    # keyed by test index → text output
    s4_text, a1_text = {}, {}
    if s4_path.exists():
        with open(s4_path) as f:
            for line in f:
                row = json.loads(line)
                s4_text[row["idx"]] = row.get("out", "")
    if a1_path.exists():
        with open(a1_path) as f:
            for line in f:
                row = json.loads(line)
                a1_text[row["idx"]] = row.get("out", "")

    return preds_data, test_examples, s4_text, a1_text


preds_data, test_examples, s4_text_store, a1_text_store = load_predictions()

# ── helpers ───────────────────────────────────────────────────────────────────
def _prf(pred, gt):
    ps, gs = set(pred), set(gt)
    if not gs or not ps:
        return 0.0, 0.0, 0.0
    tp = len(ps & gs)
    p = tp / len(ps)
    r = tp / len(gs)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _tp(pred, gt):
    return len(set(pred) & set(gt))


def _badge_html(ticker, in_gt: bool) -> str:
    if in_gt:
        bg, fg, brd = "#14532d", "#4ade80", "#16a34a"
        mk = "✓"
    else:
        bg, fg, brd = "#431407", "#fb923c", "#c2410c"
        mk = "✗"
    return (
        f'<span style="background:{bg};color:{fg};border:1px solid {brd};'
        f'border-radius:3px;padding:2px 8px;margin:2px;display:inline-block;'
        f'font-family:monospace;font-size:12px">{mk} {ticker}</span>'
    )


def _render_system_col(title: str, subtitle: str, color: str,
                       preds: list, gt: list, text_out: str = "") -> None:
    gt_set = set(gt)
    tp = _tp(preds, gt_set)
    p, r, f1 = _prf(preds, gt_set)
    n_correct = tp
    n_pred = len(preds)
    n_gt = len(gt_set)

    # header card
    st.markdown(
        f'<div style="background:#111827;border:2px solid {color};border-radius:8px;'
        f'padding:10px 14px;margin-bottom:8px">'
        f'<div style="color:{color};font-weight:700;font-size:14px">{title}</div>'
        f'<div style="color:#64748b;font-size:11px">{subtitle}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # per-event score
    c1, c2, c3 = st.columns(3)
    c1.metric("P", f"{p:.2f}")
    c2.metric("R", f"{r:.2f}")
    c3.metric("F1", f"{f1:.2f}")

    # hit summary
    st.markdown(
        f'<div style="font-size:13px;margin:6px 0 6px 0">'
        f'<b style="color:#22c55e">{n_correct} hit{"s" if n_correct!=1 else ""}</b>'
        f' / {n_pred} predicted &nbsp;·&nbsp; '
        f'GT has {n_gt} firms</div>',
        unsafe_allow_html=True,
    )

    # ticker badges
    badge_html = "".join(_badge_html(t, t in gt_set) for t in preds)
    if not badge_html:
        badge_html = '<span style="color:#475569;font-size:12px">— no predictions —</span>'
    st.markdown(
        f'<div style="line-height:2.0">{badge_html}</div>',
        unsafe_allow_html=True,
    )

    # optional text output
    if text_out:
        with st.expander("Model reasoning ▸"):
            st.markdown(
                f'<div style="font-family:monospace;font-size:12px;color:#000000;'
                f'white-space:pre-wrap;line-height:1.5">{text_out[:1200]}'
                + ("…" if len(text_out) > 1200 else "") + "</div>",
                unsafe_allow_html=True,
            )


def _parse_tickers(text: str) -> list:
    universe = {
        "AAPL","ACLS","ACMR","ADI","ADNT","AEHR","ALGM","ALSN","AMBA","AMD","AMKR",
        "AMZN","ANET","APD","APTV","AVGO","AZTA","BWA","CDNS","CEVA","CLS","COHU",
        "CON.DE","CRDO","CRUS","CSCO","DAN","DELL","DIOD","ENPH","ENTG","F","FLEX",
        "FORM","GM","GNTX","GOOGL","GT","HPE","HPQ","IBM","ICHR","IDCC","INTC","IPGP",
        "JBL","KLAC","KLIC","LEA","LIN","LITE","LKQ","LRCX","LSCC","MBLY","MCHP",
        "META","MKSI","MPWR","MRVL","MSFT","MSI","MTSI","MU","MX","NTAP","NVDA",
        "NVTS","NXPI","ONTO","ORCL","OUST","PI","PLAB","PLXS","POWI","PSTG","QCOM",
        "QRVO","RMBS","SANM","SITM","SLAB","SMCI","SMP","SMTC","SNPS","STX","SWKS",
        "TER","THRM","TSLA","TTMI","TXN","UCTT","VC","VIAV","VRT","WDC",
        "2409.TW","ARM","GFS","SHECY","STM","FR.PA",
    }
    upper = text.upper()
    found, seen = [], set()
    m = re.search(r"(?:answer|affected tickers?)\s*:\s*([^\n]+)", upper, re.IGNORECASE)
    if m:
        for c in re.split(r"[,;\s]+", m.group(1)):
            c = c.strip().rstrip(".")
            if c in universe and c not in seen:
                found.append(c); seen.add(c)
        if found:
            return found
    for t in sorted(universe, key=len, reverse=True):
        if re.search(r"\b" + re.escape(t) + r"\b", upper) and t not in seen:
            found.append(t); seen.add(t)
    return found


# ── inference subprocess ──────────────────────────────────────────────────────
_WORKER_TMPL = textwrap.dedent(r"""
import sys, os
os.chdir({root!r})
from mlx_lm import load, stream_generate
import mlx.core as mx

model, tok = load({model_id!r}{adapter_arg})
msgs = {msgs!r}
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
for resp in stream_generate(model, tok, prompt, max_tokens={max_tok}):
    sys.stdout.write(resp.text)
    sys.stdout.flush()
mx.eval(mx.array([0]))
mx.clear_cache()
""")


def _stream_subprocess(model_id: str, adapter: str | None,
                       msgs: list, max_tok: int,
                       placeholder) -> str:
    adapter_arg = f", adapter_path={adapter!r}" if adapter else ""
    script = _WORKER_TMPL.format(
        root=str(ROOT),
        model_id=model_id,
        adapter_arg=adapter_arg,
        msgs=msgs,
        max_tok=max_tok,
    )

    proc = subprocess.Popen(
        [VENV_PY, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=0,
    )

    tok_q: queue.Queue = queue.Queue()

    def _reader():
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                break
            tok_q.put(ch)
        tok_q.put(None)

    threading.Thread(target=_reader, daemon=True).start()

    full = ""
    buf  = ""
    last_update = time.time()

    while True:
        try:
            ch = tok_q.get(timeout=0.15)
        except queue.Empty:
            if buf:
                full += buf; buf = ""
                placeholder.markdown(
                    f'<div style="font-family:monospace;font-size:12px;color:#000000;'
                    f'white-space:pre-wrap">{full}</div>',
                    unsafe_allow_html=True,
                )
            if proc.poll() is not None:
                break
            continue

        if ch is None:
            break

        buf += ch
        if len(buf) >= 8 or ch in " \n.,!?":
            full += buf; buf = ""
            now = time.time()
            if now - last_update > 0.05:
                placeholder.markdown(
                    f'<div style="font-family:monospace;font-size:12px;color:#000000;'
                    f'white-space:pre-wrap">{full}</div>',
                    unsafe_allow_html=True,
                )
                last_update = now

    if buf:
        full += buf

    placeholder.markdown(
        f'<div style="font-family:monospace;font-size:12px;color:#000000;'
        f'white-space:pre-wrap">{full}</div>',
        unsafe_allow_html=True,
    )

    proc.wait(timeout=10)
    return full


def _build_msgs(ticker, date, filing, detail):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"On {date}, {ticker} filed an 8-K with the SEC reporting {filing}. "
            f"The filing states: \"{detail}\"\n\n"
            "Based on this company's position in the semiconductor/automotive/technology "
            "value chain, which companies in the universe are likely to experience significant "
            "abnormal stock price impact (|SCAR| > 1.5σ within 5 trading days)? "
            "Explain your reasoning using specific supply chain relationships, then list "
            "the affected tickers."
        )},
    ]


# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
section[data-testid="stSidebar"]{display:none}
.block-container{max-width:1600px;padding:1.5rem 2rem}
</style>
""", unsafe_allow_html=True)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background:#111827;border:1px solid #1e3358;border-radius:10px;
            padding:16px 22px;margin-bottom:20px">
  <div style="font-size:21px;font-weight:800;color:#38bdf8">
    ⚡ Supply-Chain RAG — Live Demo
  </div>
  <div style="color:#94a3b8;font-size:13px;margin-top:3px">
    Bhathrinaathan Muthuramalingam · TCD M.Sc. 2026 &nbsp;·&nbsp;
    Llama 3.1 8B Instruct (4-bit NF4) · RAFT QLoRA adapter 80 MB ·
    n=292 test events · FF benchmark
  </div>
</div>
""", unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────────────────────────
tab_compare, tab_live, tab_agg = st.tabs([
    "📊 Six-System Comparison (pre-computed)",
    "⚡ Live Inference",
    "📈 Aggregate Results",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SIX-SYSTEM COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def _render_comparison(ev: dict, source_list: list) -> None:
    """Render the 5-column comparison grid for a given event dict."""
    idx       = ev["test_idx"]
    test_ex   = test_examples[idx]
    gt        = test_ex["affected_tickers"]
    gt_set    = set(gt)
    hop1      = test_ex.get("hop1_affected", [])
    s0_preds  = preds_data["predictions"]["S0"][idx]
    a1_preds  = preds_data["predictions"]["A1"][idx]
    s4_preds  = preds_data["predictions"]["S4"][idx]
    a1_out    = a1_text_store.get(idx, "")
    s4_out    = s4_text_store.get(idx, "")

    s0_tp = len(set(s0_preds) & gt_set)
    a1_tp = len(set(a1_preds) & gt_set)

    # event summary banner
    hop1_html = " ".join(
        f'<span style="background:#064e3b;color:#34d399;border:1px solid #16a34a;'
        f'border-radius:3px;padding:2px 7px;font-family:monospace;font-size:12px">{t}</span>'
        for t in hop1
    ) or '<span style="color:#64748b;font-size:12px">none in KG</span>'

    # S3-wins headline (only shown for BEST_S3 events)
    why = ev.get("why_s3_wins", "")
    if why:
        adv_color = "#4ade80" if a1_tp >= s0_tp else "#f59e0b"
        adv_text  = (f"S3 hits {a1_tp}  ·  S0 hits {s0_tp}"
                     if a1_tp >= s0_tp
                     else f"S3 precision wins: {a1_tp}/{len(a1_preds)} vs S0 {s0_tp}/{len(s0_preds)}")
        st.markdown(
            f'<div style="background:#0a1f35;border:2px solid {adv_color};border-radius:8px;'
            f'padding:10px 16px;margin:10px 0">'
            f'<div style="color:{adv_color};font-weight:700;font-size:15px">'
            f'⚡ {adv_text}</div>'
            f'<div style="color:#94a3b8;font-size:12px;margin-top:4px">{why}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div style="background:#0d1526;border-left:4px solid #38bdf8;border-radius:6px;'
        f'padding:12px 16px;margin:8px 0">'
        f'<b style="color:#38bdf8">{ev["ticker"]} · {ev["date"]}</b> — {ev["filing"]}<br/>'
        f'<span style="color:#94a3b8;font-size:12px">{ev["detail"][:220]}</span><br/>'
        f'<div style="margin-top:6px;font-size:12px;color:#64748b">'
        f'Hop-1 KG: {hop1_html} &nbsp;·&nbsp; '
        f'<b style="color:#22c55e">{len(gt)} firms actually affected</b></div></div>',
        unsafe_allow_html=True,
    )

    gt_badges = "".join(
        f'<span style="background:#0a2e1a;color:#22c55e;border:1px solid #16a34a;'
        f'border-radius:3px;padding:2px 7px;margin:2px;display:inline-block;'
        f'font-family:monospace;font-size:11px">{t}</span>'
        for t in sorted(gt)
    )
    st.markdown(
        f'<div style="background:#0a1f14;border:1px solid #166534;border-radius:8px;'
        f'padding:10px 14px;margin-bottom:14px">'
        f'<b style="color:#4ade80">Ground Truth — {len(gt)} firms with |SCAR| &gt; 1.5σ '
        f'(FF benchmark, 5-day window)</b>'
        f'<div style="margin-top:8px;line-height:2.0">{gt_badges}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    col_s0, col_s1, col_s2, col_s3, col_s4 = st.columns(5)

    with col_s0:
        _render_system_col("S0 — Sector Baseline", "Same-SIC co-movement · no LLM",
                           "#64748b", s0_preds, gt)
    s1_preds = preds_data["predictions"].get("S1", [[]] * len(test_examples))[idx]
    s2_preds = preds_data["predictions"].get("S2", [[]] * len(test_examples))[idx]
    s3_preds = preds_data["predictions"].get("S3", a1_preds)[idx] if "S3" in preds_data["predictions"] else a1_preds

    with col_s1:
        _render_system_col("S1 — LLM Only", "No retrieval · base model",
                           "#94a3b8", s1_preds, gt)
    with col_s2:
        _render_system_col("S2 — LLM + RAG Text", "BM25 + BGE-base dense · base model",
                           "#94a3b8", s2_preds, gt)
    with col_s3:
        _render_system_col("S3 — LLM + RAG + KG", "Hybrid + KG hop-expand · base model",
                           "#c084fc", s3_preds, gt)
    with col_s4:
        _render_system_col("S4 — RAFT ★", "QLoRA rank-8 · 276 steps · 80 MB",
                           "#38bdf8", s4_preds, gt, text_out=s4_out)

    st.markdown(
        '<div style="color:#475569;font-size:11px;margin-top:6px">'
        'S1/S2/S3 each receive genuinely different, mode-specific retrieved context '
        '(bare question / BM25+BGE / +KG hop-expansion respectively) — see the '
        'Knowledge Transfer doc §16.5 for the exact prompt-construction code.'
        '</div>',
        unsafe_allow_html=True,
    )


with tab_compare:
    st.markdown(
        '<div style="color:#94a3b8;font-size:13px;margin-bottom:10px">'
        'Pre-computed predictions for all 5 systems on every test event. '
        '<b style="color:#4ade80">Green ✓</b> = firm is in ground truth (actually affected). '
        '<b style="color:#fb923c">Orange ✗</b> = false positive.'
        '</div>',
        unsafe_allow_html=True,
    )

    all_events = FEATURED + BEST_S3
    labels = [f["label"] for f in all_events]
    chosen_label = st.radio("Select event", labels, horizontal=False,
                            label_visibility="collapsed")
    ev = next(f for f in all_events if f["label"] == chosen_label)
    _render_comparison(ev, all_events)

    with st.expander("Browse all 292 test events"):
        search = st.text_input("Filter by ticker", placeholder="e.g. NVDA")
        rows = []
        for i, ex in enumerate(test_examples):
            if search and search.upper() not in ex["primary_ticker"].upper():
                continue
            gt_i   = set(ex["affected_tickers"])
            preds  = preds_data["predictions"]
            s0_i   = preds["S0"][i]
            s1_i   = preds.get("S1", preds.get("A1", [[]] * len(test_examples)))[i]
            s2_i   = preds.get("S2", preds.get("A1", [[]] * len(test_examples)))[i]
            s3_i   = preds.get("S3", preds.get("A1", [[]] * len(test_examples)))[i]
            s4_i   = preds["S4"][i]
            rows.append({
                "idx":    i,
                "Ticker": ex["primary_ticker"],
                "Date":   ex["filing_date"],
                "GT (n)": len(gt_i),
                "S0 TP":  f'{_tp(s0_i, gt_i)}/{len(s0_i)}',
                "S1 TP":  f'{_tp(s1_i, gt_i)}/{len(s1_i)}',
                "S2 TP":  f'{_tp(s2_i, gt_i)}/{len(s2_i)}',
                "S3 TP":  f'{_tp(s3_i, gt_i)}/{len(s3_i)}',
                "S4 TP":  f'{_tp(s4_i, gt_i)}/{len(s4_i)}',
            })
        if rows:
            import pandas as pd
            st.dataframe(pd.DataFrame(rows).set_index("idx"), use_container_width=True)
        else:
            st.info("No events match that ticker.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — LIVE INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_live:
    st.markdown(
        '<div style="color:#94a3b8;font-size:13px;margin-bottom:12px">'
        'Generate new responses live on the M4 GPU (Metal). '
        'Each model takes ~25 s. Compare against pre-computed ground truth.'
        '</div>',
        unsafe_allow_html=True,
    )

    tab_feat2, tab_custom = st.tabs(["📌 Featured Events", "✏️ Custom Query"])

    live_event = None
    with tab_feat2:
        chosen2 = st.radio("", [f["label"] for f in FEATURED], horizontal=False,
                           label_visibility="collapsed")
        live_event = next(f for f in FEATURED if f["label"] == chosen2)
        idx2 = live_event["test_idx"]
        gt2  = test_examples[idx2]["affected_tickers"]

        hop1_2 = test_examples[idx2].get("hop1_affected", [])
        hop1_html2 = " ".join(
            f'<span style="background:#064e3b;color:#34d399;border:1px solid #16a34a;'
            f'border-radius:3px;padding:2px 7px;font-family:monospace;font-size:12px">{t}</span>'
            for t in hop1_2
        ) or '<span style="color:#64748b">none</span>'

        st.markdown(
            f'<div style="background:#0d1526;border-left:4px solid #38bdf8;border-radius:6px;'
            f'padding:12px 16px;margin-top:10px">'
            f'<b style="color:#38bdf8">{live_event["ticker"]} · {live_event["date"]}</b><br/>'
            f'<span style="color:#94a3b8;font-size:12px">{live_event["detail"][:180]}</span><br/>'
            f'<div style="margin-top:6px;font-size:12px;color:#64748b">'
            f'Hop-1 KG: {hop1_html2} &nbsp;·&nbsp; '
            f'<b style="color:#22c55e">{len(gt2)} firms actually affected</b></div></div>',
            unsafe_allow_html=True,
        )

    with tab_custom:
        cc1, cc2 = st.columns([1, 3])
        with cc1:
            ct = st.text_input("Ticker", placeholder="e.g. TSMC")
            cd = st.text_input("Date",   placeholder="e.g. 2025-06-15")
            cf = st.text_input("Filing", value="8-K material event")
        with cc2:
            cdet = st.text_area(
                "Event description",
                placeholder="Describe the SEC filing event here…",
                height=130,
            )
        if ct and cd and cdet:
            live_event = {"ticker": ct, "date": cd, "filing": cf or "8-K",
                          "detail": cdet, "test_idx": None}
            gt2 = []

    st.markdown("---")
    b1, b2, _ = st.columns([1, 1, 3])
    with b1:
        run_both = st.button("▶ Run Both Models", type="primary",
                             use_container_width=True, disabled=live_event is None)
    with b2:
        run_raft = st.button("▶ RAFT Only (faster)",
                             use_container_width=True, disabled=live_event is None)

    if live_event and (run_both or run_raft):
        msgs = _build_msgs(
            live_event["ticker"], live_event["date"],
            live_event["filing"], live_event["detail"],
        )
        gt_live = gt2 if live_event.get("test_idx") is not None else []
        gt_live_set = set(gt_live)

        col_base, col_raft = st.columns(2)

        if run_both:
            with col_base:
                st.markdown(
                    '<div style="background:#111827;border:1.5px solid #64748b;border-radius:8px;'
                    'padding:10px 14px;margin-bottom:8px">'
                    '<b style="color:#94a3b8;font-size:14px">Base Llama 3.1 8B (S1–S3)</b><br/>'
                    '<span style="color:#475569;font-size:11px">No RAFT fine-tuning</span></div>',
                    unsafe_allow_html=True,
                )
                base_ph = st.empty()
                base_ph.markdown(
                    '<div style="color:#475569;font-size:12px;font-style:italic">'
                    '⏳ Loading and generating…</div>',
                    unsafe_allow_html=True,
                )
                base_text = _stream_subprocess(MODEL_ID, None, msgs, MAX_TOK, base_ph)
                base_tickers = _parse_tickers(base_text)
                if base_tickers:
                    bp, br, bf = _prf(base_tickers, gt_live_set)
                    badges = "".join(_badge_html(t, t in gt_live_set) for t in base_tickers)
                    st.markdown(
                        f'<div style="margin-top:8px"><b style="font-size:12px;color:#94a3b8">'
                        f'Extracted — {_tp(base_tickers, gt_live_set)} hit(s) / {len(base_tickers)} predicted:</b>'
                        f'<div style="line-height:2.0;margin-top:4px">{badges}</div></div>',
                        unsafe_allow_html=True,
                    )
                    if gt_live_set:
                        mc1, mc2, mc3 = st.columns(3)
                        mc1.metric("P", f"{bp:.3f}")
                        mc2.metric("R", f"{br:.3f}")
                        mc3.metric("F1", f"{bf:.3f}")

        with col_raft:
            st.markdown(
                '<div style="background:#0d1f35;border:1.5px solid #38bdf8;border-radius:8px;'
                'padding:10px 14px;margin-bottom:8px">'
                '<b style="color:#38bdf8;font-size:14px">S4 — RAFT Adapter ★</b><br/>'
                '<span style="color:#475569;font-size:11px">'
                'QLoRA rank-8 · 276 steps · 80 MB</span></div>',
                unsafe_allow_html=True,
            )
            raft_ph = st.empty()
            raft_ph.markdown(
                '<div style="color:#475569;font-size:12px;font-style:italic">'
                '⏳ Loading RAFT adapter and generating…</div>',
                unsafe_allow_html=True,
            )
            raft_text = _stream_subprocess(MODEL_ID, ADAPTER, msgs, MAX_TOK, raft_ph)
            raft_tickers = _parse_tickers(raft_text)
            if raft_tickers:
                rp, rr, rf = _prf(raft_tickers, gt_live_set)
                badges = "".join(_badge_html(t, t in gt_live_set) for t in raft_tickers)
                st.markdown(
                    f'<div style="margin-top:8px"><b style="font-size:12px;color:#94a3b8">'
                    f'Extracted — {_tp(raft_tickers, gt_live_set)} hit(s) / {len(raft_tickers)} predicted:</b>'
                    f'<div style="line-height:2.0;margin-top:4px">{badges}</div></div>',
                    unsafe_allow_html=True,
                )
                if gt_live_set:
                    mc1, mc2, mc3 = st.columns(3)
                    mc1.metric("P", f"{rp:.3f}")
                    mc2.metric("R", f"{rr:.3f}")
                    mc3.metric("F1", f"{rf:.3f}")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — AGGREGATE RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_agg:
    _metrics_path = ROOT / "data/eval/baseline_suite_ff.json"
    _stat_path    = ROOT / "data/eval/stat_tests_ff.json"
    _metrics = json.loads(_metrics_path.read_text()) if _metrics_path.exists() else {}
    _stat    = json.loads(_stat_path.read_text()) if _stat_path.exists() else {}

    _order  = ["S0", "S1", "S2", "S3", "S4", "S4P"]
    _labels = {
        "S0": "Sector co-movement (no LLM)",
        "S1": "LLM-only (no retrieval)",
        "S2": "LLM + RAG text (BM25+BGE)",
        "S3": "LLM + RAG + KG (hybrid_graph)",
        "S4": "RAFT adapter, stored oracle context",
        "S4P": "S4' — RAFT adapter, genuine hybrid_graph retrieval",
    }
    _lines = [
        "| System | Description | Precision | Recall | F1 | MRR |",
        "|--------|-------------|-----------|--------|----|-----|",
    ]
    for _sid in _order:
        _m = _metrics.get("systems", {}).get(_sid)
        if not _m:
            continue
        _bold = "**" if _sid in ("S0", "S4P") else ""
        _lines.append(
            f"| {_bold}{_sid}{_bold} | {_labels[_sid]} | {_m['precision']:.3f} | "
            f"{_m['recall']:.3f} | {_bold}{_m['f1']:.3f}{_bold} | {_m['mrr']:.3f} |"
        )
    st.markdown("\n".join(_lines))

    st.markdown("---")
    _s4_a1 = _stat.get("tests", {}).get("T1_bootstrap", {}).get("S4_vs_A1")
    st.markdown(f"""
**Gate L4 — KG hop-1 signal (FF conditional, event-clustered bootstrap)**
- Δ = +1.44 pp · 95% CI [+0.10, +2.88] · **p = 0.016 ★**
- Joint-venture signal: +10.15 pp (BH-corrected significant, n=285 pairs)

**The two clean ablations (adapter isolated from context construction):**
- S4 vs A1 (context fixed = stored oracle context): ΔF1 = −0.002 · p = 0.176 · not significant
- S4′ vs S3 (context fixed = genuine retrieval): ΔF1 = −0.003 · p = 0.386 · not significant
- S4 vs S4′ (adapter fixed, context varies): ΔF1 = −0.041 · **p < 0.001 · highly significant**

**Key takeaway:** the RAFT adapter itself does not significantly change performance either way.
What drives S4's low headline F1 is being evaluated on a narrow, oracle-selected context
(~5–9 named firms) rather than genuine retrieval (up to 20) — S4′, the same adapter run through
S3's exact retrieval path, scores almost identically to S3 (F1 0.071 vs 0.074). See the
Knowledge Transfer doc §9 for the full account.
""")

    with st.expander("Architecture"):
        st.markdown("""
```
8-K Filing
    ├─ S0: Sector lookup (instant, no LLM)
    └─ S1–S4′: LLM pipeline
           ├─ BM25 retrieval  ──┐
           ├─ BGE-base dense  ──┤  RRF fusion (no score multiplier) → top-k firm profiles
           └─ KG hop-expand   ──┘  (hop-distance-ranked list, fused as a 3rd RRF signal)
                   ↓
         Llama 3.1 8B Instruct · 4-bit NF4 · Apple MLX
           S1/S2/S3: base weights, mode-specific retrieved context (none/text/graph)
           S4:   + RAFT QLoRA adapter, RAFT's own stored oracle-selected context
           S4′:  + RAFT QLoRA adapter, S3's exact genuine hybrid_graph retrieval
```
**KG:** 149 firms · 2,610 edges · 7 types · `supplier_of`(633) `customer_of`(634)
`competitor_of`(191) `partner_of`(53) `joint_venture_with`(33) `subsidiary_of`(867) `parent_of`(199)

**Training:** 1,104 RAFT examples · Kaggle T4×2 · 276 steps · loss 0.221
""")
