"""Word error rate with an explicit alignment, plus text normalisation.

Written out rather than imported so the scoring rule is visible: normalise
both sides the same way, align with Levenshtein, then count substitutions,
deletions and insertions over the reference length.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Spoken forms for tokens that a reference transcript may write as an
# abbreviation while the model writes the word out (or the reverse). Applied to
# both sides, so it can only remove spelling-only disagreements.
_ABBREV = {
    "mr": "mister", "mrs": "missus", "ms": "miss", "dr": "doctor",
    "st": "saint", "sr": "senior", "jr": "junior", "vs": "versus",
    "mt": "mount", "ft": "fort", "no": "number",
}

_PUNCT = re.compile(r"[^a-z0-9'\s]+")
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> list[str]:
    """Lowercase, strip punctuation, expand a few abbreviations, split words."""
    t = text.lower()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("&", " and ")
    t = _PUNCT.sub(" ", t)
    t = t.replace("'", "")  # quilter's -> quilters on both sides
    t = _SPACE.sub(" ", t).strip()
    if not t:
        return []
    return [_ABBREV.get(w, w) for w in t.split()]


@dataclass
class Alignment:
    ref_len: int
    hyp_len: int
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    hits: int = 0
    errors: list[dict] = field(default_factory=list)

    @property
    def wer(self) -> float:
        return 0.0 if self.ref_len == 0 else (
            self.substitutions + self.deletions + self.insertions) / self.ref_len

    def as_dict(self, keep_errors: int = 0) -> dict:
        d = {
            "wer": round(self.wer, 4),
            "ref_words": self.ref_len,
            "hyp_words": self.hyp_len,
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
            "hits": self.hits,
        }
        if keep_errors:
            d["errors"] = self.errors[:keep_errors]
        return d


def align(ref: list[str], hyp: list[str], keep_errors: int = 0) -> Alignment:
    """Levenshtein alignment of two token lists, with a backtrace for error types."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = edit distance between ref[:i] and hyp[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    out = Alignment(ref_len=n, hyp_len=m)
    i, j = n, m
    ops: list[tuple[str, str | None, str | None]] = []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            if ref[i - 1] == hyp[j - 1]:
                ops.append(("hit", ref[i - 1], hyp[j - 1]))
            else:
                ops.append(("sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    ops.reverse()

    for kind, r, h in ops:
        if kind == "hit":
            out.hits += 1
        elif kind == "sub":
            out.substitutions += 1
        elif kind == "del":
            out.deletions += 1
        else:
            out.insertions += 1
        if kind != "hit" and len(out.errors) < keep_errors:
            out.errors.append({"type": kind, "ref": r, "hyp": h})
    return out


def wer(ref_text: str, hyp_text: str, keep_errors: int = 0) -> Alignment:
    return align(normalize(ref_text), normalize(hyp_text), keep_errors=keep_errors)


def corpus_wer(pairs: list[tuple[str, str]]) -> Alignment:
    """WER over a whole sample set: total edits / total reference words."""
    total = Alignment(ref_len=0, hyp_len=0)
    for ref_text, hyp_text in pairs:
        a = align(normalize(ref_text), normalize(hyp_text))
        total.ref_len += a.ref_len
        total.hyp_len += a.hyp_len
        total.hits += a.hits
        total.substitutions += a.substitutions
        total.deletions += a.deletions
        total.insertions += a.insertions
    return total
