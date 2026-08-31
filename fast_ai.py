#!/usr/bin/env python3
"""
FAST AI — single-file, offline, millisecond AI.

Run:
    python3 fast_ai.py "what is sin of 90 degrees"
    python3 fast_ai.py                  # REPL
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections import Counter
from typing import Callable

# ---------------------------------------------------------------------------
# Knowledge — packed facts the model can retrieve and compose
# ---------------------------------------------------------------------------

KB: list[tuple[str, str]] = [
    ("who are you", "Fast AI. One file. No cloud. Answers in milliseconds."),
    ("what are you", "A local retrieval-plus-compose AI. Zero network. Instant."),
    ("how do you work", "Tokenize, score knowledge with TF-IDF cosine, compose the top hits, run any matched tool."),
    ("python trigonometry import", "from math import sin, cos, tan, radians, degrees, pi\n# degrees: sin(radians(90))"),
    ("sin cos tan", "Use math.sin/cos/tan in radians. Convert with radians(deg) or degrees(rad)."),
    ("sin 90", "sin(90°) = 1.  In Python: math.sin(math.radians(90))"),
    ("pi", "pi ≈ 3.141592653589793.  math.pi"),
    ("radians degrees", "radians(d) = d * pi / 180.  degrees(r) = r * 180 / pi."),
    ("fastest ai", "This process. Smallest loop that still answers: retrieve, compute, speak."),
    ("what can you do", "Answer from packed knowledge, do trig, arithmetic, and keep a one-turn memory."),
]


# ---------------------------------------------------------------------------
# Tiny tools — executed when the query looks like work, not chat
# ---------------------------------------------------------------------------

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


def _tool_trig(q: str) -> str | None:
    m = re.search(rf"\b(sin|cos|tan)\s*(?:of\s*)?({_NUM})\s*(deg|degree|degrees|°|rad|radians)?", q, re.I)
    if not m:
        return None
    fn, val, unit = m.group(1).lower(), float(m.group(2)), (m.group(3) or "deg").lower()
    x = val if unit.startswith("rad") else math.radians(val)
    y = {"sin": math.sin, "cos": math.cos, "tan": math.tan}[fn](x)
    unit_s = "rad" if unit.startswith("rad") else "°"
    return f"{fn}({val}{unit_s}) = {y:.12g}"


def _tool_eval(q: str) -> str | None:
    m = re.search(rf"^\s*(?:what(?:'s| is)|compute|calc(?:ulate)?|eval)?\s*({_NUM}\s*[-+*/^]\s*{_NUM})\s*\??\s*$", q, re.I)
    if not m:
        return None
    expr = m.group(1).replace("^", "**")
    try:
        return f"{expr.replace('**', '^')} = {eval(expr, {'__builtins__': {}}, {})}"
    except Exception:
        return None


TOOLS: list[Callable[[str], str | None]] = [_tool_trig, _tool_eval]


# ---------------------------------------------------------------------------
# Fast retrieval (TF-IDF cosine) — no torch, no train, no disk
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def toks(s: str) -> list[str]:
    return _WORD.findall(s.lower())


def vec(words: list[str], idf: dict[str, float], vocab: dict[str, int]) -> list[float]:
    tf = Counter(words)
    n = max(len(words), 1)
    v = [0.0] * len(vocab)
    for w, c in tf.items():
        i = vocab.get(w)
        if i is not None:
            v[i] = (c / n) * idf.get(w, 0.0)
    return v


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def nrm(a: list[float]) -> float:
    return math.sqrt(dot(a, a)) or 1e-12


class FastAI:
    def __init__(self, kb: list[tuple[str, str]]):
        self.kb = kb
        docs = [toks(k + " " + v) for k, v in kb]
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1.0 for w, c in df.items()}
        self.vocab = {w: i for i, w in enumerate(sorted(self.idf))}
        self.doc_vecs = [vec(d, self.idf, self.vocab) for d in docs]
        self.doc_nrm = [nrm(v) for v in self.doc_vecs]
        self.last = ""

    def retrieve(self, q: str, k: int = 3) -> list[tuple[float, str]]:
        qv = vec(toks(q), self.idf, self.vocab)
        qn = nrm(qv)
        scored = []
        for i, dv in enumerate(self.doc_vecs):
            s = dot(qv, dv) / (qn * self.doc_nrm[i])
            if s > 0:
                scored.append((s, self.kb[i][1]))
        scored.sort(reverse=True)
        return scored[:k]

    def answer(self, q: str) -> str:
        q = q.strip()
        if not q:
            return ""
        t0 = time.perf_counter()

        for tool in TOOLS:
            hit = tool(q)
            if hit:
                ms = (time.perf_counter() - t0) * 1000
                self.last = hit
                return f"{hit}\n[{ms:.2f} ms]"

        hits = self.retrieve(q)
        if not hits or hits[0][0] < 0.08:
            ms = (time.perf_counter() - t0) * 1000
            return f"No packed fact for that. Ask trig, arithmetic, or how I work.\n[{ms:.2f} ms]"

        # compose: best fact, then any extra non-duplicate snippet
        parts = [hits[0][1]]
        for s, text in hits[1:]:
            if s >= 0.18 and text not in parts[0]:
                parts.append(text)
                break
        body = "\n".join(parts)
        ms = (time.perf_counter() - t0) * 1000
        self.last = body
        return f"{body}\n[{ms:.2f} ms]"


def repl(ai: FastAI) -> None:
    print("FAST AI  |  empty line or quit to exit")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q or q.lower() in {"q", "quit", "exit"}:
            return
        print(ai.answer(q))


def main(argv: list[str]) -> int:
    ai = FastAI(KB)
    if len(argv) > 1:
        print(ai.answer(" ".join(argv[1:])))
        return 0
    if sys.stdin.isatty():
        repl(ai)
    else:
        print(ai.answer(sys.stdin.read()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
