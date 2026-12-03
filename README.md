# LangChain RAG, Tool Agent & Streamlit Studio

Knowledge Studio is a local LangChain app for grounded document Q&A, tool-using agent workflows, and a Streamlit chat UI.
It covers three internship tasks: Task 2 RAG over custom documents, Task 3 a console ReAct/tool agent, and Task 4 a Streamlit interface.
The default setup uses free providers only: OpenRouter chat (`openrouter/free`) plus local embeddings (`fastembed`); Gemini/OpenAI/Tavily are optional.

![Knowledge Studio onboarding (light)](docs/screenshots/01-onboarding-1440-light.png)
![Knowledge Studio chat answer with citations (light)](docs/screenshots/02-chat-answer-citations-1440-light.png)
![Knowledge Studio chat answer with citations (dark)](docs/screenshots/02-chat-answer-citations-1440-dark.png)
![Knowledge Studio tool timeline](docs/screenshots/03-tool-timeline-1440-light.png)

Task 1 repo: https://github.com/Takalimane/python-generative-ai-langchain-internship-task-1

Combined internship submission for **Tasks 2, 3 and 4**. No API key is ever printed, logged, or committed.

## Requirements → files → tests

| Official requirement | Implementation | Verification |
| --- | --- | --- |
| **Task 2:** Load PDF/text docs, chunk recursively, embed, store in ChromaDB or FAISS, retrieve context | `src/rag_agent_app/rag.py` (`DocumentIndex`, `RecursiveCharacterTextSplitter`, `embed_with_backoff`, `FAISS`) | `tests/test_rag.py`, `tests/test_security.py::test_document_index_adds_one_page_citations`, `tests/test_security.py::test_batch_embedding_retries_on_rate_limit` |
| Deliverable: working RAG answering **strictly from loaded custom PDFs**, with **source page citations** | `src/rag_agent_app/rag.py` (`SYSTEM_PROMPT`, `build_rag_chain`, `format_answer`), `src/rag_agent_app/rag_cli.py`, `examples/sample.pdf`, `examples/rag_questions.md` | `tests/test_cli.py::test_rag_cli_index_and_ask_with_fakes`, `tests/test_security.py::test_format_answer_appends_locations_and_preserves_abstention` |
| **Task 3:** LangChain/function-calling agent with real-time web search (DuckDuckGo/Tavily), Python math calculator, local file reader | `src/rag_agent_app/tools.py` (`web_search`, `calculate`, `read_local_file`), `src/rag_agent_app/agent.py` | `tests/test_tools.py`, `tests/test_security.py`, `tests/test_agent_tools.py` |
| Deliverable: **console AI agent** autonomously choosing/invoking tools for compound queries, showing **Thought / Action / Action Input / Observation → Final Answer** | `src/rag_agent_app/react.py`, `src/rag_agent_app/agent_cli.py`, `scripts/run_agent.py`, `examples/agent_queries.md`, `docs/agent_transcript.md` | `tests/test_react.py`, `tests/test_agent_tools.py::test_compound_query_selects_three_tools_in_order`, `tests/test_cli.py::test_agent_cli_one_shot_with_scripted_model` |
| Robustness: stop sequences, invented-observation stripping, first-line parsing, repeat guard, partial answers, retry, timeout, redaction | `src/rag_agent_app/react.py`, `src/rag_agent_app/tools.py::run_tool` | `tests/test_react.py::test_exact_openrouter_transcript_regression_prints_only_real_observations`, `test_repeated_identical_tool_call_nudges_without_calling_twice`, `test_step_limit_returns_best_partial_answer`, `test_tool_timeout_returns_graceful_error` |
| **Task 4:** Streamlit UI with streaming tokens, chat history, clear session-state management (`st.chat_message`, `st.chat_input`, `st.session_state`) | `app.py`, `src/rag_agent_app/ui/state.py`, `src/rag_agent_app/ui/chat.py` | `tests/test_phase3_ui.py`, `tests/test_ui.py`, `scripts/verify_ui_live.py` |
| Deliverable: interactive local browser app with real-time streaming (`st.write_stream`) | `app.py` (`stream_answer`, `stream_agent`), `docs/screenshots/01-*.png` … `08-*.png` | `tests/test_phase3_ui.py::test_apptest_streaming_answer`, `tests/test_screenshots.py`, offline Playwright run |

## Quick start

Tested on: Windows, Python 3.13, install `pip install -e ".[test,local-embeddings]"`.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test,local-embeddings]"
Copy-Item .env.example .env
python -m pytest
python scripts/scan_secrets.py
python scripts/preflight_all.py
python scripts/preflight_all.py --web
```

`preflight_all.py` runs the secret scan and pytest; add `--web` to include the live keyless `ddgs` search check.

## Free provider setup

### OpenRouter chat + local embeddings (primary, free)

This is the default free path: OpenRouter chat with `openrouter/free` and local `fastembed` embeddings. Minimal `.env`:

```dotenv
AI_PROVIDER=openrouter
OPENROUTER_API_KEY=PASTE_KEY_HERE
OPENROUTER_MODEL=openrouter/free
EMBEDDING_PROVIDER=local
```

OpenRouter free models allow **50 requests/day without credits**. When the daily limit is hit, the app prints only the stage, provider/model, status `429`, and a one-line reset hint from `X-RateLimit-Reset`; it does not retry or print provider error bodies. To lower usage: use local embeddings, keep ReAct at 6 steps or fewer (`--max-steps 3`), avoid repeated chat turns, and rely on the Settings **Test connection** free `GET /api/v1/key` check (no completion). Adding credits is **NOT required**; wait for reset or use another provider.

### Gemini (optional)

Gemini can be used as an optional chat/embedding provider. Create a key in Google AI Studio; the code passes it explicitly as `google_api_key` because the library reads `GOOGLE_API_KEY` while this project uses `GEMINI_API_KEY`. Gemini free tier may be unavailable per project; if Gemini embeddings are unavailable, embeddings fall back to local automatically.

```dotenv
AI_PROVIDER=gemini
GEMINI_API_KEY=PASTE_KEY_HERE
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_PROVIDER=auto
```

### Web search

`ddgs` is keyless and is the default web backend. Add `TAVILY_API_KEY` to use `langchain-tavily` instead.

Embeddings default to `auto`: keyed Gemini/OpenAI embeddings are probed when configured and fall back to `local` on free-tier `403`, quota, or rate-limit errors. `local` uses `fastembed` with `BAAI/bge-small-en-v1.5` (about 69 MB, cached after first download); no fake or deterministic hash embeddings are used. Set `EMBEDDING_PROVIDER=local|gemini|openai` to force one backend.

### Paid (optional)

`AI_PROVIDER=openai` with `OPENAI_API_KEY` requires credits. No paid API is required for this submission.

## Run commands

### Task 2 — RAG console

```powershell
python -m rag_agent_app.rag_cli index examples/sample.pdf
python -m rag_agent_app.rag_cli ask "What is the purpose of the Aurora project?"
python -m rag_agent_app.rag_cli chat
```

Options work before or after the subcommand: `--chunk-size`, `--chunk-overlap`, `--batch-size`, `--top-k`, `--index-dir`, `--max-distance`, `--provider`, `--model`, `--embeddings auto|local|gemini|openai`, `--verbose`, and `--save PATH`. `--save` writes a redacted UTF-8 Markdown report with the same structure as the agent report. The first output line shows `chat: <provider>/<model> | embeddings: <backend>`. The FAISS index persists in `data/index/` with `embedding.json` metadata; asking with a different backend refuses until `rag_cli index ...` rebuilds it.

**Why FAISS?** It is explicitly permitted by the task, runs locally, has no hosted service or extra key, and is already a pinned dependency. For Chroma, replace `FAISS.from_embeddings`/`FAISS.load_local` in `rag.py` with `Chroma.from_embeddings`/`Chroma.load_local`; the splitter, prompt, and citation logic are unchanged.

**Why LCEL instead of RetrievalQA?** `RetrievalQA` is deprecated in the installed LangChain 0.3.30. `build_rag_chain` uses `RunnablePassthrough | ChatPromptTemplate | model | StrOutputParser`, which is the current supported pattern.

If the retrieved passages do not contain the answer, the pipeline replies exactly:

> The uploaded documents don't contain enough information to answer that.

### Task 3 — console agent

```powershell
python -m rag_agent_app.agent_cli
python -m rag_agent_app.agent_cli --ask "Search the latest stable Python version, compute how many days since 3.12 was released, then read workspace/notes.txt and summarise it."
python -m rag_agent_app.agent_cli --ask "what is 15*2" --save agent-runs/run.md --no-color
python -m rag_agent_app.agent_cli --mode tools --model gpt-4o-mini --max-steps 8 --no-color
python scripts/run_agent.py --ask "what is 15*2"
```

Default mode is a self-contained text ReAct loop (no LangChain Hub/network prompt dependency), so it works even when the model lacks native tool calling. It passes stop sequences where supported, strips model-invented `Observation:` lines, and ignores leaked markup such as `</arg_value>`/`<tool_call>`. `--mode tools` uses `create_tool_calling_agent`. Flags: `--ask`, `--provider`, `--model`, `--max-steps` (default 6 to conserve free quota), `--mode`, `--no-color`. Web prompts prefer authoritative sources such as `python.org` and ask for source URLs in the final answer.

Use `--save PATH` instead of `Tee-Object`: it writes a UTF-8 Markdown report containing the timestamp, provider/model, question, every Thought/Action/Action Input/Observation line, and the Final Answer. API keys and `user_id` fields are redacted before writing.

An offline demo transcript produced with a scripted fake model (no provider calls) is saved at [`docs/agent_transcript.md`](docs/agent_transcript.md). Real-run evidence is kept in `docs/real_run_*.md` only.

### Task 4 — Streamlit UI

```powershell
streamlit run app.py
```

Upload a PDF/TXT/MD/CSV in the sidebar, click **Index**, then ask questions. Sources appear in the right panel; tokens stream progressively; history survives reruns via `st.session_state`. The app runs either the RAG path (when an index exists) or the agent path (with ReAct fallback when the model rejects tools). Settings → Diagnostics shows **Requests this session**; OpenRouter **Test connection** uses only the free `GET /api/v1/key` check, never a completion.

Screenshots: [`docs/screenshots/`](docs/screenshots/) contains 11 distinct offline demo states/themes: `01-onboarding-1440-light/dark`, `02-chat-answer-citations-1440-light/dark`, `03-tool-timeline-1440-light`, `04-error-card-1440-light`, `05-settings-dialog-1440-light`, `06-sources-panel-1440-light`, `07-mobile-390-chat-light/dark`, and `08-mobile-390-sidebar-open-light`. Regenerate with `python scripts/screenshots.py`: it starts an isolated `KS_DEMO=1` server, uses fake chat/local demo embeddings only, needs no keys, and fails on duplicate hashes, blank images, weak light/dark contrast, unexpected Streamlit errors, or missing state markers. The flag is off by default; `?demo_state=...` is refused unless `KS_DEMO=1`.

### Real-run evidence

[`docs/real_run_agent.md`](docs/real_run_agent.md) and [`docs/real_run_rag.md`](docs/real_run_rag.md) are real redacted runs on `openrouter/free` with local embeddings. The agent run uses web search on `python.org`, the calculator, and the local file reader; the RAG run shows a cited answer and a refusal. Adding credits is **NOT required**.

Regenerate with:

```powershell
python -m rag_agent_app.agent_cli --ask "Search the latest stable Python version, compute how many days since 3.12 was released, then read workspace/notes.txt and summarise it." --save docs/real_run_agent.md --no-color
python -m rag_agent_app.rag_cli index examples/sample.pdf
python -m rag_agent_app.rag_cli ask "What is the purpose of the Aurora project?" --save docs/real_run_rag.md
```

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| **401 Authentication rejected** | Verified causes: invalid/placeholder/revoked key, stale shell variable overriding `.env`, or a proxy rewriting requests. Check with `python scripts/smoke_openrouter.py` (prints only `describe_key` flags, never the key). Confirm quotes, `Bearer` prefix, internal whitespace, and that the key matches the selected provider. |
| **402** | Free model/account needs credits. Choose another model or switch to Gemini. |
| **404** | Wrong model id or endpoint. Check `OPENROUTER_MODEL`/`GEMINI_MODEL`. |
| **429** | Free-tier quota/rate limit. Generic 429s back off for embeddings; chat calls wait and retry manually. If the hint says `OpenRouter free daily limit reached`, the app stops immediately (no retry/loop) and shows the local reset time from `X-RateLimit-Reset`. Wait for reset or use another provider; credits are not required. |
| **Stale env var** | Restart the terminal/Streamlit after editing `.env`; `load_dotenv()` runs once at startup. Keys entered in Settings live in `st.session_state`, not `os.environ`. |
| **Proxy / network** | `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` hosts are shown (not values) in Settings → Diagnostics. |
| **No tool calling** | Use the default `--mode react`; the Streamlit UI also falls back to the same ReAct core automatically. |
| **Unicode/ascii errors** | `safe_external_text` normalises smart punctuation before provider calls. |
| **File reader denied** | Only `workspace/` is accessible; `.env*`, dotfiles, `.git`, absolute paths and symlinks are rejected. |
| **Calculator rejected** | AST-only arithmetic, 200-char input cap, exponent caps, 2-second timeout (`9**9**9` fails fast). |

## Safety

- Keys stay in `st.session_state` (UI) or environment variables (console); never logged, printed, or committed.
- Provider error output shows only stage, provider/model, status code, and one-line hint; raw provider bodies, `user_id`/other IDs, metadata, and headers are redacted in CLIs, Streamlit, logs, and `--save` reports.
- Dynamic HTML is escaped; tool observations and logs are redacted; no raw tracebacks are rendered.
- The file reader is sandboxed to `workspace/`; calculator is AST-based with length/exponent caps.
- `scripts/scan_secrets.py` checks editable project files for OpenRouter/OpenAI/Gemini keys and private-key headers; local `.env*` files are ignored.
- Demo fakes require explicit `KS_DEMO=1` and never save to real index paths; normal runs with the flag unset refuse `?demo_state=...` requests.
