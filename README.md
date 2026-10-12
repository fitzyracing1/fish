# Fast AI

Single-file, offline, millisecond AI. No network. No training.

**Pages:** https://fitzyracing1.github.io/fish/

## Run

```bash
python3 fast_ai.py "sin of 90 degrees"
python3 fast_ai.py "who are you"
python3 fast_ai.py
```

Python 3.10+ is enough. Stdlib only.

The GitHub Pages site is a live browser copy of the same loop (`index.html`).

## What it does

Tokenize the question, score a packed knowledge base with TF-IDF cosine, compose the top hits, and run a tool if the query is trig or arithmetic.

## Pages

Repo Settings → Pages → Source: **Deploy from a branch** → `main` / `/ (root)`.

## License

MIT. See `LICENSE`.

## Documentation

- In-repo docs: [docs/](docs/index.md)
- Wiki: [https://github.com/fitzyracing1/fish/wiki](https://github.com/fitzyracing1/fish/wiki)
