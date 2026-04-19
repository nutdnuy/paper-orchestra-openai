# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Streamlit tool (**PaperOrchestra — OpenAI Edition**) that reproduces the full 5-agent pipeline from:

> Song, Song, Pfister, Yoon (2026). "PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing." arXiv:2604.05018v1.

User pastes `idea_summary` + `experimental_log` + picks `target_venue` (ICLR / CVPR / NeurIPS / arXiv) → the app runs 5 agents (Outline, Plotting, Literature Review, Section Writing, Content Refinement) and emits a LaTeX manuscript + BibTeX + figures.

This is **NOT** a paper-reading chatbot. The goal is to draft papers from raw materials.

**Adaptation choice**: paper uses Gemini/GPT + Google tooling (PaperBanana, AgentReview). This repo uses **OpenAI exclusively** — image generation via `gpt-image-1`, vision critic via `gpt-4o`, web search via OpenAI Responses API's `web_search` tool, and AgentReview is simulated via multi-role Pydantic structured output.

## Commands

```bash
# Create venv — REQUIRES Python 3.10+ (langchain v1 won't install on 3.9)
/opt/anaconda3/bin/python3.13 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

# Run the app
./venv/bin/streamlit run app.py

# Smoke test (headless, auto-exit)
./venv/bin/streamlit run app.py --server.headless true --server.port 8765 &
sleep 5 && curl -sf http://localhost:8765/ > /dev/null && echo OK
pkill -f "streamlit run app.py"

# Verify pipeline imports without launching Streamlit
./venv/bin/python -c "from paper_orchestra_pipeline import run_full_pipeline, interpret_run, Outline; print('OK')"
```

No test suite, linter, or formatter is configured. Syntax check via `python3 -m py_compile app.py paper_orchestra_pipeline.py`.

## Architecture

**Two-file design** (mirrors the `paper_to_LLM_App` reference template):

| File | Role |
|---|---|
| `paper_orchestra_pipeline.py` | Pure pipeline. 5 agent functions: `outline_agent`, `plotting_agent`, `literature_review_agent`, `section_writing_agent`, `content_refinement_agent`. Orchestrator: `run_full_pipeline`. Pydantic models: `Outline`, `SectionPlan`, `SearchQuery`, `VisualizationPlan`, `CitationRecord`, `ReviewFeedback`. Helpers: `assemble_tex`, `citations_to_bibtex`. Runtime containers: `GeneratedFigure`, `AgentStage`. No Streamlit imports. |
| `app.py` | Streamlit UI. Sidebar: API key, text/image/vision model selects, plot-enable toggle, refinement-iter slider, demo selector. Main panel: 2-column (idea + exp log) + venue selectbox + Run button. Results: 6 tabs (Manuscript / Citations / Figures / Reviews / Outline / Timeline). QuantSeras CSS inlined. |

**Runtime flow** (one button click):
1. **Outline Agent** — `ChatOpenAI.with_structured_output(Outline)` produces JSON plan with search queries, viz plan, and section bullets+citation hints.
2. **Plotting Agent** (optional, gated by checkbox) — for each `VisualizationPlan`:
   - `conceptual_diagram` → `client.images.generate(model="gpt-image-1", …)` → b64 → PNG
   - `statistical_plot` → LLM emits matplotlib script → `exec()` in restricted namespace → PNG
   - Either way: `gpt-4o` vision critic scores 0-10 via `response_format` JSON schema; regen up to `max_iter=2` if score < 7.
3. **Literature Review Agent** — for each keyword in each `SearchQuery`:
   - OpenAI Responses API `/v1/responses` with `tools=[{"type":"web_search"}]` as discovery (optional, silent fallback on error)
   - Semantic Scholar Graph API `/paper/search` for authoritative verification + abstracts
   - Dedup by `paperId`, then a P0/P1 tier-tagging LLM call using `_TierAssignments` structured output keyed off `SectionPlan.citation_hints`.
4. **Section Writing Agent** — single `ChatOpenAI.invoke()` with the outline JSON, experimental log, citation bank (with `citation_key` / tier), and figure bank (with `label`). Constrained prompt forbids inventing citations or numbers.
5. **Content Refinement Agent** — up to `max_refinement_iter` rounds of:
   - Reviewer (`with_structured_output(ReviewFeedback)`) produces scored feedback + required fixes
   - Author LLM revises the body applying the fixes
   - Halts if `overall_score` does NOT increase, or if `required_fixes` is empty.

**Key design decisions to preserve**:
- **All structured outputs** (Outline, ReviewFeedback, tier assignments, vision critic JSON) use Pydantic + `with_structured_output` or OpenAI `response_format` JSON schema. Do NOT revert to raw text parsing.
- **OpenAI Responses API** is wrapped defensively: `_openai_web_search` silently returns `[]` on any exception. Semantic Scholar alone is always sufficient for a minimal citation bank.
- **matplotlib exec sandbox** is restricted via a custom `__builtins__` dict. `OUTPUT_PATH` is injected as a global so the LLM script just calls `plt.savefig(OUTPUT_PATH, …)`. If you add features, keep this namespace minimal.
- **Citation-key constraint**: the writing agent receives an explicit bank of allowed `\cite{key}` values. Never pass raw citation text — only keys.
- **Figure labels**: every `GeneratedFigure.label` is `fig:{slugified_title}`; the writing agent is instructed to use `\ref{label}` only from the provided bank.
- **Venue preambles** live in `VENUE_PREAMBLES` dict. Adding a new venue = add a new entry; body drafts don't need to change.
- **Timeline** (`AgentStage` list) is constructed inline in `run_full_pipeline`; it's the single source of truth for the "Timeline" tab.
- **Results live in `st.session_state["result"]`** so tab navigation doesn't re-trigger the pipeline. Session keys match widget `key=` (idea_text, exp_log_text, venue_select) — required for "Load example" buttons.

## Extending

- **Parallelise Step 2 + Step 3** (paper calls them out as parallel): wrap `plotting_agent` + `literature_review_agent` in `concurrent.futures.ThreadPoolExecutor(max_workers=2)`. Both are I/O bound.
- **Compile to PDF in-app**: add a subprocess call to `pdflatex` + `bibtex` if `which pdflatex` returns a path. Gate behind a sidebar checkbox. Otherwise keep the download-only workflow.
- **More venues**: add entries to `VENUE_PREAMBLES` (ACL, EMNLP, AAAI). Consider loading official `\documentclass` template files from the user's conference pack.
- **Figure upload path** (paper's optional `F` input): add `st.file_uploader` in app.py → skip plotting for uploaded figures, still run vision critic to generate caption, splice them into the figure bank.
- **Caching** (big win for re-runs): wrap `outline_agent` / `literature_review_agent` with `@st.cache_data` keyed on `(input_hash, model)`. The Plotting Agent should NOT be cached (non-determinism desired).

## Visual Design

QuantSeras Design System (Material Dark + desaturated green `#69F0AE` on `#121212` base). Tokens live inline in the `CUSTOM_CSS` block in `app.py` under `--qs-*` CSS variables. Mirror the reference Obsidian file at `~/Documents/Obsidian Vault/visual Design System/01 - QuantSeras Design System.md`. Do NOT invent shades.

## Gotchas

- **Python 3.9 will NOT work** — `langchain>=1.0` requires 3.10+.
- **`gpt-image-1` access**: requires an OpenAI org with images enabled. If user sees 403s, fall back to `dall-e-3` (already in the sidebar selectbox).
- **Semantic Scholar rate limit**: 100 req/5min for unkeyed. We space queries by 0.25s and return `[]` on 429 after one retry. If the user hits the limit, the citation bank is smaller but the rest of the pipeline still works.
- **Web search**: OpenAI's `web_search` tool is only on newer models (Responses API). Older models will trigger the silent fallback path.
- **matplotlib exec** runs in-process. The sandbox blocks most obvious attacks, but do NOT expose this UI to untrusted users. For public deploy, switch the plotting path to OpenAI Assistants API Code Interpreter.
- **`.streamlit/secrets.toml`** is gitignored; `.streamlit/secrets.toml.example` is the template.
- **`paper/` and `*.pdf`** are gitignored — never commit the source paper.
