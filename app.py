"""PaperOrchestra (OpenAI adaptation) — Streamlit app.

Full 5-agent reproduction of Song, Song, Pfister, Yoon (2026) arXiv:2604.05018v1,
adapted to use OpenAI APIs exclusively.

Input: idea summary + experimental log + target venue.
Output: LaTeX manuscript + BibTeX + generated figures + review history.

Theme: QuantSeras (Material Dark + desaturated green).
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from langchain_openai import ChatOpenAI
from openai import OpenAI

from paper_orchestra_pipeline import interpret_run, run_full_pipeline


# =============================================================================
# Helpers
# =============================================================================


def load_secret_key() -> str:
    """Priority: st.secrets -> env var -> empty (sidebar input)."""
    try:
        val = st.secrets.get("OPENAI_API_KEY", "")
        if val:
            return val
    except (FileNotFoundError, Exception):
        pass
    return os.getenv("OPENAI_API_KEY", "")


# =============================================================================
# Page config
# =============================================================================


st.set_page_config(
    page_title="PaperOrchestra (OpenAI)",
    page_icon="🎼",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# QuantSeras CSS
# =============================================================================


CUSTOM_CSS = """
<style>
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

:root {
    --qs-bg: #121212;
    --qs-surface-1: #1D1D1D;
    --qs-surface-2: #212121;
    --qs-surface-3: #242424;
    --qs-primary: #69F0AE;
    --qs-primary-variant: #00C853;
    --qs-secondary: #03DAC6;
    --qs-profit: #00E676;
    --qs-loss: #FF5252;
    --qs-warning: #FFB74D;
    --qs-error: #CF6679;
    --qs-text-high: rgba(255,255,255,0.87);
    --qs-text-med: rgba(255,255,255,0.60);
    --qs-text-dis: rgba(255,255,255,0.38);
    --qs-border: rgba(255,255,255,0.08);
}

html, body, [class*="css"] {
    font-family: 'Inter', 'IBM Plex Sans', -apple-system, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 0% 0%, rgba(105, 240, 174, 0.06) 0%, transparent 45%),
        radial-gradient(circle at 100% 100%, rgba(3, 218, 198, 0.04) 0%, transparent 45%),
        var(--qs-bg);
    color: var(--qs-text-high);
}

.qs-hero {
    text-align: center;
    padding: 1rem 0 1.25rem 0;
    border-bottom: 1px solid var(--qs-border);
    margin-bottom: 1.5rem;
}
.qs-hero h1 {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #69F0AE 0%, #03DAC6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    letter-spacing: -0.02em;
}
.qs-hero .tagline {
    color: var(--qs-text-med);
    font-size: 0.8rem;
    margin-top: 0.4rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}
.qs-hero .paper-ref {
    color: var(--qs-text-dis);
    font-size: 0.7rem;
    margin-top: 0.3rem;
    font-family: 'JetBrains Mono', monospace;
}

section[data-testid="stSidebar"] {
    background: var(--qs-surface-1);
    border-right: 1px solid var(--qs-border);
}
.qs-sidebar-brand {
    text-align: center;
    padding: 0.5rem 0 1rem 0;
    border-bottom: 1px solid var(--qs-border);
    margin-bottom: 0.75rem;
}
.qs-sidebar-brand h2 {
    font-size: 1.5rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(135deg, #69F0AE 0%, #03DAC6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.qs-sidebar-brand p {
    color: var(--qs-text-med);
    font-size: 0.7rem;
    margin-top: 0.2rem;
    letter-spacing: 0.05em;
}
.qs-section {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: var(--qs-text-med);
    margin: 1rem 0 0.4rem 0;
    font-weight: 700;
}
.qs-input-label {
    font-size: 0.75rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--qs-text-med);
    font-weight: 600;
    margin-bottom: 0.35rem;
    font-family: 'JetBrains Mono', monospace;
}
.qs-headline-card {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 12px;
    padding: 1.5rem 2rem;
    text-align: center;
    margin: 1rem 0;
}
.qs-headline-label {
    font-size: 0.75rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: var(--qs-text-med);
    margin-bottom: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
}
.qs-headline-value {
    font-size: 2.4rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.2;
    letter-spacing: -0.01em;
    margin: 0.25rem 0;
    color: var(--qs-text-high);
}
.qs-headline-interp {
    color: var(--qs-text-high);
    font-size: 0.95rem;
    line-height: 1.55;
    margin-top: 0.75rem;
    padding-top: 0.75rem;
    border-top: 1px solid var(--qs-border);
}
.qs-stat-row {
    display: flex;
    gap: 0.5rem;
    justify-content: center;
    flex-wrap: wrap;
    margin-top: 0.75rem;
}
.qs-stat {
    background: var(--qs-surface-2);
    border: 1px solid var(--qs-border);
    border-radius: 6px;
    padding: 0.5rem 0.85rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--qs-text-med);
}
.qs-stat strong {
    color: var(--qs-text-high);
    font-weight: 700;
    margin-left: 0.35rem;
}
.stButton > button {
    background: var(--qs-surface-2);
    border: 1px solid var(--qs-border);
    color: var(--qs-text-high);
    border-radius: 6px;
    font-weight: 500;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    border-color: var(--qs-primary);
    color: var(--qs-primary);
    background: rgba(105, 240, 174, 0.08);
}
.stButton > button[kind="primary"] {
    background: var(--qs-primary);
    color: #000;
    border: none;
    font-weight: 700;
}
.stButton > button[kind="primary"]:hover {
    background: var(--qs-primary-variant);
    color: #000;
}
.stTextInput input,
.stTextArea textarea,
div[data-baseweb="select"] > div {
    background: var(--qs-surface-1) !important;
    border-color: var(--qs-border) !important;
    color: var(--qs-text-high) !important;
    font-family: 'Inter', monospace;
}
.stTextArea textarea {
    font-size: 0.88rem !important;
    line-height: 1.5 !important;
}
.stTextInput input:focus,
.stTextArea textarea:focus,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--qs-primary) !important;
}
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: var(--qs-primary) !important;
    border-color: var(--qs-primary) !important;
}
[data-testid="stDataFrame"] {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 8px;
}
.qs-feature {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 8px;
    padding: 1.25rem;
    height: 100%;
}
.qs-feature .icon { font-size: 1.8rem; margin-bottom: 0.5rem; }
.qs-feature h3 {
    color: var(--qs-primary);
    font-size: 0.95rem;
    margin: 0 0 0.5rem 0;
    font-family: 'JetBrains Mono', monospace;
}
.qs-feature p {
    color: var(--qs-text-med);
    font-size: 0.85rem;
    margin: 0;
    line-height: 1.5;
}
[data-testid="stExpander"] {
    background: var(--qs-surface-1);
    border: 1px solid var(--qs-border);
    border-radius: 8px;
}
[data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: transparent;
}
[data-baseweb="tab"] {
    background: var(--qs-surface-1) !important;
    border-radius: 6px !important;
    padding: 0.5rem 1rem !important;
    color: var(--qs-text-med) !important;
}
[data-baseweb="tab"][aria-selected="true"] {
    background: var(--qs-surface-3) !important;
    color: var(--qs-primary) !important;
}
[data-testid="stAlert"] {
    background: var(--qs-surface-1) !important;
    border: 1px solid var(--qs-border) !important;
    border-left: 3px solid var(--qs-secondary) !important;
    border-radius: 8px !important;
}
[data-testid="stCaptionContainer"] { color: var(--qs-text-med) !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# Demo research ideas
# =============================================================================


EXAMPLES: dict[str, dict] = {
    "🧠 Sparse MoE for long-context reasoning": {
        "description": (
            "Proposes a token-routing Mixture-of-Experts that activates different experts "
            "for near vs. far context, improving reasoning efficiency on 128k-token tasks."
        ),
        "venue": "NeurIPS",
        "idea": (
            "We propose Distance-Aware Sparse MoE (DA-MoE), a Transformer architecture where "
            "the router conditions on the relative distance between the query token and each "
            "memory chunk. Chunks in the near field (<4k tokens) are routed to a small set of "
            "high-capacity 'detail' experts, while far-field chunks (>32k) are routed to a "
            "larger set of low-capacity 'gist' experts. The hypothesis is that long-context "
            "reasoning benefits from asymmetric computation budgets across distances."
        ),
        "exp_log": (
            "Baselines: dense Llama-3.1 8B, vanilla top-2 MoE (8 experts), LongLoRA.\n"
            "Datasets: LongBench-v2, RULER-128k, needle-in-a-haystack @ 1/4/16/64/128k.\n"
            "Metrics: accuracy, tokens-per-second, active-parameter ratio.\n\n"
            "Results (preliminary):\n"
            "- DA-MoE beats vanilla MoE by +4.2pp on RULER-128k mean accuracy.\n"
            "- Near-field expert usage: 38% of FLOPs concentrated in first 4k tokens.\n"
            "- Far-field expert usage: 62% but each far expert is 3x smaller.\n"
            "- Inference throughput: 1.9x faster than dense 8B at 128k context.\n"
            "- Ablation: removing distance conditioning drops RULER accuracy by 3.1pp."
        ),
    },
    "👁️ Self-supervised monocular depth": {
        "description": (
            "Self-supervised depth estimation from monocular video using a consistency loss "
            "between adjacent frames' reprojected photometric maps."
        ),
        "venue": "CVPR",
        "idea": (
            "We propose CrossFrame-Depth, a self-supervised monocular depth estimator that "
            "augments the photometric reprojection loss with a dense feature-consistency term "
            "extracted from a frozen DINOv2 backbone. The hypothesis is that DINO features are "
            "invariant to lighting / texture-poor regions where photometric loss fails."
        ),
        "exp_log": (
            "Baselines: Monodepth2, ManyDepth, SC-Depth-v3.\n"
            "Datasets: KITTI-Eigen, DDAD, NYUv2 (zero-shot).\n"
            "Metrics: AbsRel, SqRel, RMSE, delta<1.25.\n\n"
            "Results:\n"
            "- KITTI-Eigen: AbsRel 0.095 (ours) vs 0.106 (Monodepth2) vs 0.098 (SC-Depth-v3).\n"
            "- DDAD: AbsRel 0.142 vs 0.157 (baseline). \n"
            "- NYUv2 zero-shot: delta<1.25 = 0.811 vs 0.772 (SC-Depth-v3).\n"
            "- Ablation: removing DINO feature loss adds +0.011 AbsRel on KITTI.\n"
            "- Texture-poor regions (sky, road): DINO feature loss reduces error by 18%."
        ),
    },
    "📊 LLM-as-judge bias calibration": {
        "description": (
            "Debiases LLM-as-judge scores via prompt-side calibration using known-bias probe sets, "
            "correcting for position bias, verbosity bias, and self-preference."
        ),
        "venue": "ICLR",
        "idea": (
            "We propose PromptCal, a calibration procedure for LLM-as-judge evaluators. Given a "
            "fixed judge model, we estimate its latent bias vector over a probe set where the "
            "ground-truth winner is known (order-swapped pairs, verbosity-matched pairs, and "
            "self-vs-other pairs). We then subtract the bias vector from the judge's scores at "
            "eval time. Unlike debiasing at the prompt level (e.g. chain-of-thought), our approach "
            "requires NO modification of the judge's inference-time prompt."
        ),
        "exp_log": (
            "Judges: GPT-4o, Claude 3.5 Sonnet, Llama-3.1-70B-Instruct.\n"
            "Benchmarks: MT-Bench, AlpacaEval 2.0, Arena-Hard.\n"
            "Metrics: Pearson corr with Chatbot Arena, position-bias gap, self-preference gap.\n\n"
            "Results:\n"
            "- MT-Bench: Pearson with Arena 0.82 (PromptCal) vs 0.74 (raw GPT-4o judge).\n"
            "- Position bias gap reduced from 0.12 to 0.03 on AlpacaEval.\n"
            "- Self-preference inflation dropped from +7.3pp to +1.1pp for GPT-4o.\n"
            "- Ablation: calibration with 100 probe pairs recovers 90% of the debiasing effect.\n"
            "- Cost: +2.5x probe queries at calibration time, 0x overhead at eval time."
        ),
    },
}


# =============================================================================
# Init session state
# =============================================================================


if "idea_text" not in st.session_state:
    _first = next(iter(EXAMPLES.values()))
    st.session_state["idea_text"] = _first["idea"]
    st.session_state["exp_log_text"] = _first["exp_log"]
    st.session_state["venue_select"] = _first["venue"]


# =============================================================================
# Sidebar
# =============================================================================


with st.sidebar:
    st.markdown(
        '<div class="qs-sidebar-brand">'
        '<h2>🎼 PaperOrchestra</h2>'
        '<p>OpenAI Adaptation · Song et al. 2026</p>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="qs-section">🔑 Authentication</div>', unsafe_allow_html=True)
    secret_key = load_secret_key()
    if secret_key:
        api_key = secret_key
        st.success("✅ Loaded from secrets", icon="🔒")
    else:
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            label_visibility="collapsed",
        )

    st.markdown('<div class="qs-section">🧠 Text LLM (agents)</div>', unsafe_allow_html=True)
    llm_model = st.selectbox(
        "LLM",
        options=["gpt-5.4", "gpt-4.1", "gpt-4o", "gpt-4o-mini"],
        index=0,
        label_visibility="collapsed",
        help="Used for Outline / Writing / Refinement / tier-tagging agents.",
    )

    st.markdown('<div class="qs-section">🖼️ Image model (plotting)</div>', unsafe_allow_html=True)
    image_model = st.selectbox(
        "Image model",
        options=["gpt-image-1", "dall-e-3"],
        index=0,
        label_visibility="collapsed",
        help="Generates conceptual diagrams. Statistical plots use matplotlib-via-LLM regardless.",
    )

    st.markdown('<div class="qs-section">👁️ Vision critic</div>', unsafe_allow_html=True)
    vision_model = st.selectbox(
        "Vision critic",
        options=["gpt-4o", "gpt-4o-mini", "gpt-5.4"],
        index=0,
        label_visibility="collapsed",
        help="Judges generated figures in closed-loop refinement (Plotting Agent Step 2).",
    )

    st.markdown('<div class="qs-section">⚙️ Pipeline controls</div>', unsafe_allow_html=True)
    enable_plots = st.checkbox(
        "Enable Plotting Agent",
        value=True,
        help="If disabled, skips figure generation entirely (cheaper & faster).",
    )
    max_refinement_iter = st.slider(
        "Max refinement rounds",
        0, 4, 2, 1,
        help="How many reviewer → author iterations to run (paper halts on score non-increase).",
    )

    st.markdown('<div class="qs-section">📋 Demo ideas</div>', unsafe_allow_html=True)
    example_name = st.selectbox(
        "Example",
        options=list(EXAMPLES.keys()),
        index=0,
        label_visibility="collapsed",
        key="example_select",
    )
    st.caption(EXAMPLES[example_name]["description"])
    if st.button("📥 Load selected example", use_container_width=True, type="primary"):
        ex = EXAMPLES[example_name]
        st.session_state["idea_text"] = ex["idea"]
        st.session_state["exp_log_text"] = ex["exp_log"]
        st.session_state["venue_select"] = ex["venue"]
        st.session_state.pop("result", None)
        st.rerun()

    st.markdown('<div class="qs-section">⚙️ Actions</div>', unsafe_allow_html=True)
    if st.button("🧹 Clear all", use_container_width=True):
        st.session_state["idea_text"] = ""
        st.session_state["exp_log_text"] = ""
        st.session_state.pop("result", None)
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("📄 arXiv:2604.05018v1 · Apr 2026")
    st.caption(
        "⚠️ Full pipeline ≈ 40-80 LLM calls + 1-3 image gens + ~20 Semantic Scholar queries. "
        "gpt-4o-mini: ~$0.30 / run. gpt-5.4: ~$3-8 / run."
    )


# =============================================================================
# Hero
# =============================================================================


st.markdown(
    '<div class="qs-hero">'
    '<h1>🎼 PaperOrchestra (OpenAI Edition)</h1>'
    '<div class="tagline">Outline · Plotting · LitReview · Writing · Refinement</div>'
    '<div class="paper-ref">Song · Song · Pfister · Yoon · arXiv:2604.05018v1 · Apr 2026</div>'
    '</div>',
    unsafe_allow_html=True,
)


# =============================================================================
# API key gate
# =============================================================================


if not api_key:
    st.info("👈 ใส่ OpenAI API Key ที่ sidebar เพื่อเริ่มเขียน paper")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            '<div class="qs-feature"><div class="icon">💡</div>'
            '<h3>INPUT</h3><p>Paste idea summary + experimental log + เลือก venue '
            '(ICLR / CVPR / NeurIPS / arXiv)</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="qs-feature"><div class="icon">🎼</div>'
            '<h3>5 AGENTS</h3><p>Outline → Plotting (image+vision critic) → '
            'LitReview (web search + Semantic Scholar) → Writing → Refinement loop</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            '<div class="qs-feature"><div class="icon">📄</div>'
            '<h3>OUTPUT</h3><p>LaTeX manuscript (.tex) + BibTeX (.bib) + verified citations '
            '+ generated figures + reviewer scores</p></div>',
            unsafe_allow_html=True,
        )
    st.stop()


# =============================================================================
# Input area
# =============================================================================


st.markdown(
    "กรอก **idea summary** + **experimental log** → ระบบจะ orchestrate 5 agents "
    "(ใช้ OpenAI API ทั้งหมด) เพื่อสร้าง submission-ready LaTeX manuscript"
)

c_idea, c_log = st.columns(2)
with c_idea:
    st.markdown('<div class="qs-input-label">💡 IDEA SUMMARY</div>', unsafe_allow_html=True)
    idea_text = st.text_area(
        "Idea summary",
        height=260,
        label_visibility="collapsed",
        placeholder="Describe the core method, hypothesis, and contribution in 2-4 paragraphs...",
        key="idea_text",
    )
with c_log:
    st.markdown('<div class="qs-input-label">🧪 EXPERIMENTAL LOG</div>', unsafe_allow_html=True)
    exp_log_text = st.text_area(
        "Experimental log",
        height=260,
        label_visibility="collapsed",
        placeholder="Baselines, datasets, metrics, numeric results, ablations, …",
        key="exp_log_text",
    )

st.markdown('<div class="qs-input-label">🎯 TARGET VENUE</div>', unsafe_allow_html=True)
target_venue = st.selectbox(
    "Target venue",
    options=["ICLR", "CVPR", "NeurIPS", "arXiv"],
    label_visibility="collapsed",
    key="venue_select",
)

st.markdown("<br>", unsafe_allow_html=True)

col_btn, _ = st.columns([1, 4])
with col_btn:
    analyze = st.button(
        "🎼 Run 5-agent pipeline",
        type="primary",
        use_container_width=True,
        disabled=(not idea_text.strip()),
    )


# =============================================================================
# Run pipeline
# =============================================================================


if analyze:
    try:
        llm = ChatOpenAI(model=llm_model, api_key=api_key, temperature=0.3)
        openai_client = OpenAI(api_key=api_key)

        with st.status("🎼 Running 5-agent PaperOrchestra pipeline...", expanded=True) as status:
            def progress_cb(stage: str, detail: str) -> None:
                st.write(f"**[{stage}]** {detail}")

            result = run_full_pipeline(
                idea_summary=idea_text,
                experimental_log=exp_log_text,
                target_venue=target_venue,
                llm=llm,
                openai_client=openai_client,
                llm_model=llm_model,
                image_model=image_model,
                vision_model=vision_model,
                max_refinement_iter=max_refinement_iter,
                enable_plots=enable_plots,
                progress_cb=progress_cb,
            )
            st.write(
                f"🎯 Manuscript ready · **{len(result['citations'])}** citations · "
                f"**{len(result['figures'])}** figures · "
                f"**{len(result['reviews'])}** review rounds"
            )
            status.update(label="✅ Pipeline complete", state="complete", expanded=False)

        st.session_state["result"] = result
    except Exception as exc:
        st.error(f"Pipeline failed: {exc}")
        st.exception(exc)


# =============================================================================
# Results
# =============================================================================


result = st.session_state.get("result")

if result:
    label, narrative = interpret_run(result)

    outline = result["outline"]
    figures = result["figures"]
    citations = result["citations"]
    reviews = result["reviews"]
    timeline = result["timeline"]

    n_p0 = sum(1 for c in citations if c.tier == "P0")
    final_score = reviews[-1].overall_score if reviews else None

    st.markdown(
        f'<div class="qs-headline-card">'
        f'<div class="qs-headline-label">MANUSCRIPT VERDICT</div>'
        f'<div class="qs-headline-value">{label}</div>'
        f'<div class="qs-headline-interp">{narrative}</div>'
        f'<div class="qs-stat-row">'
        f'<div class="qs-stat">title <strong>{outline.title[:40]}</strong></div>'
        f'<div class="qs-stat">citations <strong>{len(citations)}</strong></div>'
        f'<div class="qs-stat">P0 <strong>{n_p0}</strong></div>'
        f'<div class="qs-stat">figures <strong>{len(figures)}</strong></div>'
        f'<div class="qs-stat">review rounds <strong>{len(reviews)}</strong></div>'
        f'<div class="qs-stat">final score <strong>{final_score or "—"}</strong></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "📄 Manuscript",
        "📚 Citations",
        "🖼️ Figures",
        "🧑‍⚖️ Reviews",
        "🗺️ Outline",
        "⏱️ Timeline",
    ])

    # --- Manuscript ---
    with tabs[0]:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.download_button(
                "⬇️ Download manuscript.tex",
                data=result["full_tex"],
                file_name="manuscript.tex",
                mime="text/x-tex",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                "⬇️ Download references.bib",
                data=result["bib"],
                file_name="references.bib",
                mime="text/x-bibtex",
                use_container_width=True,
            )
        st.caption(
            f"Output directory: `{result['out_dir']}` — compile with `pdflatex manuscript.tex && "
            "bibtex manuscript && pdflatex manuscript.tex && pdflatex manuscript.tex`"
        )
        with st.expander("View full .tex", expanded=False):
            st.code(result["full_tex"], language="latex")
        with st.expander("View body (before preamble)", expanded=True):
            st.code(result["body_tex"], language="latex")

    # --- Citations ---
    with tabs[1]:
        st.caption(
            f"{len(citations)} verified via Semantic Scholar. P0 = must-cite "
            f"(core baselines/methods/datasets) · P1 = good-to-cite (context)."
        )
        rows = []
        for c in citations:
            rows.append({
                "tier": "🟢 P0" if c.tier == "P0" else "🔵 P1",
                "key": c.citation_key,
                "title": c.title[:80] + ("…" if len(c.title) > 80 else ""),
                "authors": ", ".join(c.authors[:3]) + (" +" if len(c.authors) > 3 else ""),
                "year": c.year or "—",
                "venue": (c.venue or "—")[:30],
                "matched": c.relevance_note,
            })
        # Sort P0 first, then by year desc
        rows.sort(key=lambda r: (0 if r["tier"].endswith("P0") else 1, -(r["year"] if isinstance(r["year"], int) else 0)))
        st.dataframe(rows, use_container_width=True, hide_index=True)

    # --- Figures ---
    with tabs[2]:
        if not figures:
            st.info("Plotting Agent ถูกปิด หรือยังไม่ได้ generate figures. เปิดใน sidebar แล้ว rerun.")
        else:
            cols = st.columns(min(len(figures), 3))
            for i, f in enumerate(figures):
                with cols[i % len(cols)]:
                    if f.png_bytes:
                        st.image(f.png_bytes, caption=f"{f.label} — {f.caption[:80]}", use_container_width=True)
                    else:
                        st.warning(f"{f.label}: render failed")
                    st.caption(
                        f"**kind:** {f.kind} · **critic score:** {f.critic_score:.1f}/10"
                    )
                    if f.critic_notes:
                        st.caption(f"_notes:_ {f.critic_notes}")

    # --- Reviews ---
    with tabs[3]:
        if not reviews:
            st.info("ไม่มี review rounds (max_refinement_iter = 0 หรือ early halt).")
        else:
            for i, r in enumerate(reviews):
                with st.expander(
                    f"Round {i+1} — overall {r.overall_score:.1f}/10 "
                    f"(clarity {r.clarity:.1f} · soundness {r.soundness:.1f} · presentation {r.presentation:.1f})",
                    expanded=(i == len(reviews) - 1),
                ):
                    st.markdown("**Strengths**")
                    for s in r.strengths:
                        st.markdown(f"- {s}")
                    st.markdown("**Weaknesses**")
                    for w in r.weaknesses:
                        st.markdown(f"- {w}")
                    st.markdown("**Required fixes applied in next revision**")
                    for fx in r.required_fixes:
                        st.markdown(f"- {fx}")

    # --- Outline ---
    with tabs[4]:
        st.markdown(f"### {outline.title}")
        st.markdown("**Abstract bullets**")
        for b in outline.abstract_bullets:
            st.markdown(f"- {b}")

        st.markdown("**Search queries**")
        q_rows = [
            {"macro": q.macro_topic, "micro": q.micro_topic, "keywords": " · ".join(q.keywords)}
            for q in outline.search_queries
        ]
        st.dataframe(q_rows, use_container_width=True, hide_index=True)

        st.markdown("**Visualizations**")
        v_rows = [
            {"title": v.title, "kind": v.kind, "aspect": v.aspect_ratio, "description": v.description[:80]}
            for v in outline.visualizations
        ]
        st.dataframe(v_rows, use_container_width=True, hide_index=True)

        st.markdown("**Sections**")
        for s in outline.sections:
            with st.expander(s.name, expanded=False):
                st.markdown("_bullets:_")
                for b in s.bullets:
                    st.markdown(f"- {b}")
                if s.citation_hints:
                    st.markdown("_citation hints:_ " + ", ".join(s.citation_hints))

        st.download_button(
            "⬇️ Download outline.json",
            data=outline.model_dump_json(indent=2),
            file_name="outline.json",
            mime="application/json",
        )

    # --- Timeline ---
    with tabs[5]:
        rows = []
        for s in timeline:
            rows.append({
                "stage": s.name,
                "duration (s)": round(s.duration_s, 1),
                "detail": s.detail,
            })
        st.dataframe(rows, use_container_width=True, hide_index=True)
        total = sum(s.duration_s for s in timeline)
        st.caption(f"Total pipeline time: **{total:.1f}s**")

    st.caption(
        "📘 Framework: Song et al. (2026) PaperOrchestra · OpenAI-only adaptation · "
        "LaTeX output requires local TeX Live (`pdflatex` + `bibtex`) to compile."
    )
