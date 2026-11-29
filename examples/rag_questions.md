# Example RAG questions for `examples/sample.pdf`

Build the index first:

```powershell
python -m rag_agent_app.rag_cli index examples/sample.pdf
```

Then ask any of these:

1. What is the purpose of the Aurora project, and where are observations stored before archival?
2. What equipment is used at each field station, and when are logs reviewed?
3. What is the name of the central register, and how often is it updated?
4. When did the spring migration peak, and what was the strongest predictor of shorebird counts?
5. What is the capital of France? *(intentionally not in the document — the pipeline must answer exactly: "The uploaded documents don't contain enough information to answer that.")*

Answers must end with citations in the form `filename, p.N` (1-based pages; text files use `chunk N`).
