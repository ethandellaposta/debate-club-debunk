from __future__ import annotations
import re

# Tiny lexicon-based sentiment (offline & deterministic).
POS = {
  "good","great","excellent","love","like","awesome","amazing","win","winning","based","smart","brilliant",
  "agree","true","correct","nice","happy","glad","funny","cool"
}
NEG = {
  "bad","terrible","awful","hate","dislike","stupid","idiot","dumb","lying","liar","fake","fraud","corrupt",
  "evil","scam","trash","garbage","worst","loser","cry","crying","pathetic","disgusting","gross",
  "racist","sexist","nazi","fascist","communist","terrorist"
}

WORD_RE = re.compile(r"[a-z']{2,}")

def simple_compound(text: str) -> float:
    t = (text or "").lower()
    words = WORD_RE.findall(t)
    if not words:
        return 0.0
    p = sum(1 for w in words if w in POS)
    n = sum(1 for w in words if w in NEG)
    # normalize by length and clamp to [-1, 1]
    score = (p - n) / max(6, len(words))
    if score > 1: score = 1.0
    if score < -1: score = -1.0
    return float(score)
