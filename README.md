# 🎼 PaperOrchestra (OpenAI Edition)

A Streamlit tool that takes your **idea summary + experimental log + target venue** and runs a **5-agent pipeline** to produce a submission-ready LaTeX manuscript. All agents run on **OpenAI APIs only** — no Google / Gemini / Semantic Scholar keys required.

This is a faithful reproduction of:

> Song, Y., Song, Y., Pfister, T., & Yoon, J. (2026). *PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing*. arXiv:2604.05018v1.
> Project page: https://yiwen-song.github.io/paper_orchestra/

**Not a paper chatbot.** You feed it raw pre-writing materials; it emits a `.tex` + `.bib` + figures.

---

## 🎯 The 5 agents (paper → OpenAI mapping)

| Step | Agent | Paper default | OpenAI adaptation |
|---|---|---|---|
| 1 | **Outline Agent** | Gemini / GPT structured output | `ChatOpenAI.with_structured_output(Outline)` |
| 2 | **Plotting Agent** | PaperBanana (Zhu et al. 2026) + VLM critic | `gpt-image-1` for conceptual diagrams + `gpt-4o` vision critic + matplotlib-code-exec for statistical plots |
| 3 | **Literature Review Agent** | LLM web search + Semantic Scholar API | OpenAI **Responses API `web_search` tool** + **Semantic Scholar Graph API** (free, no key) for verification |
| 4 | **Section Writing Agent** | LLM | `ChatOpenAI` with constrained citation-key + figure-label banks |
| 5 | **Content Refinement Agent** | AgentReview (Jin et al. 2024) | Multi-role simulated review: `ReviewFeedback` Pydantic structured output → Author revise loop, halts on score non-increase |

---

## Quick start

Requires **Python 3.10+** (LangChain v1 will NOT install on 3.9).

```bash
# 1. Clone + create venv
git clone https://github.com/<you>/paper-orchestra-openai
cd paper-orchestra-openai
python3 -m venv venv
./venv/bin/pip install --upgrade pip
./venv/bin/pip install -r requirements.txt

# 2. Add your OpenAI key
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit .streamlit/secrets.toml

# 3. Run
./venv/bin/streamlit run app.py
```

Then open http://localhost:8501.

---

## API key resolution

| Priority | Source | When to use |
|---|---|---|
| 1 | `st.secrets["OPENAI_API_KEY"]` | local `.streamlit/secrets.toml` **or** Streamlit Cloud Secrets UI |
| 2 | `OPENAI_API_KEY` env var | Docker / self-hosted deploy |
| 3 | Sidebar text input | No secrets configured — ad-hoc testing |

---

## Deploy to Streamlit Cloud

1. Push this repo to GitHub.
2. https://share.streamlit.io → **New app**.
3. Select repo, branch `master`, entry `app.py`.
4. In the app's **Secrets** tab:
   ```toml
   OPENAI_API_KEY = "sk-proj-..."
   ```
5. Deploy.

⚠️ On a **public** Streamlit app, anyone can burn through your quota. Prefer leaving the key empty so each user enters their own.

---

## Cost estimate per run

A full 5-agent run makes roughly:
- `5–10` LLM calls for Outline + structured steps
- `3–8` LLM calls for plotting (code gen + vision critic)
- `5–12` LLM calls for Literature Review (per search query)
- `1–3` LLM calls for Section Writing (large context)
- `2 × max_refinement_iter` LLM calls for Refinement
- `1–3` image generations (`gpt-image-1` ≈ $0.04 each at medium quality)
- `~20` Semantic Scholar queries (free)

| Model | Rough cost per run |
|---|---|
| `gpt-4o-mini` (text) + `gpt-image-1` | **~$0.30** |
| `gpt-4.1` / `gpt-4o` | **~$1–2** |
| `gpt-5.4` (frontier) | **~$3–8** |

Use `gpt-4o-mini` for dev; flip to a frontier model once the outline + citations look serious.

---

## What you get back

- `manuscript.tex` — full LaTeX with venue-appropriate preamble (ICLR / CVPR / NeurIPS / arXiv), `\maketitle`, all sections, inline `\cite{}`, `\ref{}`, and a `\bibliography{references}` line.
- `references.bib` — BibTeX entries with Semantic Scholar IDs in `note = {}`.
- `fig_*.png` — generated figures (conceptual diagrams + statistical plots).
- `outline.json` — structured plan produced by the Outline Agent.
- **Reviewer scores** per refinement round, with required-fix lists.

To compile locally:

```bash
cd "$(dirname manuscript.tex)"
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

---

## What this is NOT

- **Not a paper reader / chatbot.** It drafts papers; it doesn't explain papers.
- **Not a guarantee.** The LLM may still hallucinate claims. Human review before submission is mandatory.
- **Not a full PaperBanana port.** Plotting uses `gpt-image-1` + `matplotlib`; the paper's PaperBanana module is a separate closed system we substitute for.

---

## Project layout

```
paper-orchestra-openai/
├── app.py                        # Streamlit UI + QuantSeras dark theme
├── paper_orchestra_pipeline.py   # Pure pipeline (5 agents, OpenAI-only)
├── requirements.txt
├── README.md
├── CLAUDE.md
├── .gitignore
└── .streamlit/
    ├── config.toml
    └── secrets.toml.example
```

---

## Paper citation

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

## License

Code in this repository: MIT. The underlying paper is © the authors.
