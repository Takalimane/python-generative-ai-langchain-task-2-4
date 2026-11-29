# Demo compound queries for the console agent

Run with:

```powershell
python -m rag_agent_app.agent_cli --ask "QUESTION" --no-color
```

Add `--mode tools` to try native tool calling (requires a model with tool support).

## 1. Web + calculator + file reader

> Search the latest stable Python version, compute how many days since 3.12 was released, then read `workspace/notes.txt` and summarise it.

## 2. Calculator + file reader

> Read `workspace/README.txt`, count the words in the first line, and multiply that count by 7.

## 3. Web + calculator

> Search the current population of South Africa, then calculate what 4.2% of that number is.

## Notes

- Each query needs at least two tool calls; the console prints `Thought`, `Action`, `Action Input`, `Observation`, then `Final Answer`.
- Web search is keyless with DuckDuckGo; set `TAVILY_API_KEY` for Tavily.
- The file reader is sandboxed to `workspace/` and rejects dotfiles, `.env*`, `.git`, and symlinks.
