"""
Arabic readability metrics: Adapted ARI (AARI) and OSMAN index.
"""

import textstat
from .text_cleaning import safe_div


def aari_index(words, sentences, text):
    """
    Automatic Arabic Readability Index (Adapted ARI)

    Formula:
        AARI = 4.71 x ACW + 0.50 x AWS - 21.43

    where:
        ACW = Average Characters per Word = n_chars / n_words
        AWS = Average Words per Sentence  = n_words / n_sentences
    """
    n_words = len(words)
    n_sentences = len(sentences)

    if n_words == 0 or n_sentences == 0:
        return 0.0

    n_chars = len(text.replace(" ", ""))

    acw = safe_div(n_chars, n_words)
    aws = safe_div(n_words, n_sentences)

    return 4.71 * acw + 0.50 * aws - 21.43


def osman_index(text):
    """
    OSMAN readability metric (uses the textstat implementation,
    which supports Arabic with and without diacritics).
    """
    try:
        return textstat.osman(text)
    except Exception:
        return 0.0
