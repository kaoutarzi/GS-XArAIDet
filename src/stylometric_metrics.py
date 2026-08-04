"""
Lexical diversity / stylometric metrics used as handcrafted features.
"""

import math
import numpy as np
from collections import Counter
from .text_cleaning import safe_div


def herdans_c(words):
    n, v = len(words), len(set(words))
    if n <= 1 or v <= 1:
        return 0
    return safe_div(math.log(v), math.log(n))


def maas_ttr(words):
    n, v = len(words), len(set(words))
    if n <= 1 or v <= 1:
        return 0
    return safe_div(math.log(n) - math.log(v), (math.log(n) ** 2))


def yules_k(words):
    if not words:
        return 0
    freqs = Counter(words)
    m1 = len(words)
    m2 = sum(f * f for f in freqs.values())
    return 10000 * (m2 - m1) / (m1 * m1) if m1 > 0 else 0


def simpsons_index(words):
    if not words:
        return 0
    freqs = Counter(words)
    n = len(words)
    return 1 - sum((f / n) ** 2 for f in freqs.values())


def msttr(words, segment_size=50):
    if len(words) < segment_size:
        return safe_div(len(set(words)), len(words)) if len(words) else 0
    scores = []
    for i in range(0, len(words) - segment_size + 1, segment_size):
        seg = words[i:i + segment_size]
        scores.append(safe_div(len(set(seg)), len(seg)))
    return np.mean(scores) if scores else 0


def mattr(words, window_size=50):
    if len(words) < window_size:
        return safe_div(len(set(words)), len(words)) if len(words) else 0
    scores = []
    for i in range(len(words) - window_size + 1):
        win = words[i:i + window_size]
        scores.append(safe_div(len(set(win)), len(win)))
    return np.mean(scores) if scores else 0


def brunets_w(words):
    n, v = len(words), len(set(words))
    if n == 0 or v == 0:
        return 0
    return n ** (v ** -0.165)


def honores_r(words):
    n = len(words)
    freqs = Counter(words)
    v = len(freqs)
    v1 = sum(1 for w, c in freqs.items() if c == 1)
    if n == 0 or v == 0 or v1 == v:
        return 0
    return 100 * math.log(n) / (1 - safe_div(v1, v))


def repeated_ngram_ratio(words, n=2):
    if len(words) < n:
        return 0
    ngrams = list(zip(*[words[i:] for i in range(n)]))
    if not ngrams:
        return 0
    counts = Counter(ngrams)
    repeated = sum(1 for g, c in counts.items() if c > 1)
    return safe_div(repeated, len(counts))
