# Fast AI (repo: fish)

Fast AI is a single-file, offline question answerer that uses only the Python standard library (3.10+). It needs no network or training. It tokenizes the question, scores a packed knowledge base with TF-IDF cosine similarity, composes the top hits, and runs a tool when the query is trig or arithmetic.

## Getting started

```bash
python3 fast_ai.py "sin of 90 degrees"
python3 fast_ai.py "who are you"
python3 fast_ai.py            # no argument: see main() in fast_ai.py
```

`index.html` is a browser copy of the same loop, served at https://fitzyracing1.github.io/fish/.

The repo has no tests and no CI. MIT License. Copyright (c) 2026 Joshua Almeida
