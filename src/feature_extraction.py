"""
Handcrafted feature extraction combining surface, lexical-diversity,
and Arabic-specific readability metrics.
"""

import re
import math
from collections import Counter
import numpy as np

from .text_cleaning import (
    normalize_arabic, split_sentences, tokenize_words,
    safe_div, ARABIC_FUNCTION_WORDS
)
from .readability_metrics import aari_index, osman_index
from .stylometric_metrics import (
    herdans_c, maas_ttr, yules_k, simpsons_index,
    msttr, mattr, brunets_w, honores_r, repeated_ngram_ratio
)


def extract_features(text):
    text = normalize_arabic(text)

    words = tokenize_words(text)
    sentences = split_sentences(text)

    n_chars = len(text)
    n_words = len(words)
    unique_words = len(set(words))
    n_sentences = len(sentences)

    word_lengths = [len(w) for w in words] if words else [0]
    sent_lengths = [len(tokenize_words(s)) for s in sentences] if sentences else [0]

    punct_count = len(re.findall(r'[.,،؛:!?؟()\[\]{}"«»]', text))
    arabic_char_count = len(re.findall(r'[\u0600-\u06FF]', text))
    latin_char_count = len(re.findall(r'[A-Za-z]', text))
    digit_count = len(re.findall(r'\d', text))
    spaces_count = text.count(" ")

    func_word_count = sum(1 for w in words if w in ARABIC_FUNCTION_WORDS)
    long_words = sum(1 for w in words if len(w) >= 7)
    short_words = sum(1 for w in words if len(w) <= 3)

    freqs = Counter(words)
    hapax = sum(1 for w, c in freqs.items() if c == 1)
    repeated_words = sum(1 for w, c in freqs.items() if c > 1)

    char3 = [text[i:i + 3] for i in range(len(text) - 2)]
    char4 = [text[i:i + 4] for i in range(len(text) - 3)]

    aari = aari_index(words, sentences, text)
    osman = osman_index(text)

    features = {
        "char_count": n_chars,
        "word_count": n_words,
        "unique_word_count": unique_words,
        "sentence_count": n_sentences,
        "avg_word_length": np.mean(word_lengths),
        "std_word_length": np.std(word_lengths),
        "avg_sentence_length": np.mean(sent_lengths),
        "std_sentence_length": np.std(sent_lengths),
        "min_sentence_length": np.min(sent_lengths),
        "max_sentence_length": np.max(sent_lengths),

        "punctuation_density": safe_div(punct_count, n_chars),
        "arabic_char_ratio": safe_div(arabic_char_count, n_chars),
        "latin_char_ratio": safe_div(latin_char_count, n_chars),
        "digit_ratio": safe_div(digit_count, n_chars),
        "space_ratio": safe_div(spaces_count, n_chars),

        "function_word_ratio": safe_div(func_word_count, n_words),
        "long_word_ratio": safe_div(long_words, n_words),
        "short_word_ratio": safe_div(short_words, n_words),

        "ttr": safe_div(unique_words, n_words),
        "root_ttr": safe_div(unique_words, math.sqrt(n_words)) if n_words > 0 else 0,
        "corrected_ttr": safe_div(unique_words, math.sqrt(2 * n_words)) if n_words > 0 else 0,
        "log_ttr": safe_div(math.log(unique_words + 1), math.log(n_words + 1)) if n_words > 0 else 0,
        "herdans_c": herdans_c(words),
        "maas_ttr": maas_ttr(words),
        "yules_k": yules_k(words),
        "simpsons_index": simpsons_index(words),
        "msttr": msttr(words, 50),
        "mattr": mattr(words, 50),
        "brunets_w": brunets_w(words),
        "honores_r": honores_r(words),

        "hapax_ratio": safe_div(hapax, unique_words),
        "repeated_word_ratio": safe_div(repeated_words, unique_words),
        "repeated_bigram_ratio": repeated_ngram_ratio(words, 2),
        "repeated_trigram_ratio": repeated_ngram_ratio(words, 3),

        "aari_index": aari,
        "osman_index": osman,

        "char3_unique_ratio": safe_div(len(set(char3)), len(char3)) if len(char3) else 0,
        "char4_unique_ratio": safe_div(len(set(char4)), len(char4)) if len(char4) else 0,

        "comma_count": text.count("،"),
        "period_count": text.count("."),
        "colon_count": text.count(":"),
        "semicolon_count": text.count("؛"),
        "question_count": text.count("؟"),
        "exclamation_count": text.count("!"),
        "parentheses_count": text.count("(") + text.count(")"),
        "quote_count": text.count('"') + text.count("«") + text.count("»")
    }

    return features


def build_feature_matrix(df):
    """Build a feature DataFrame X and label array y from a DataFrame with
    'text' and 'label' columns."""
    import pandas as pd
    feats = [extract_features(t) for t in df["text"].tolist()]
    X = pd.DataFrame(feats)
    y = df["label"].values
    return X, y
