"""
Basic Arabic text normalization and tokenization utilities.
"""

import re

ARABIC_DIACRITICS = re.compile(r'[\u0617-\u061A\u064B-\u0652]')
ARABIC_LETTERS = re.compile(r'[\u0600-\u06FF]')
LATIN_LETTERS = re.compile(r'[A-Za-z]')

ARABIC_FUNCTION_WORDS = set([
    "في", "من", "على", "الى", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "هو", "هي", "هم", "هن", "كما", "وقد", "ثم", "او", "أو", "بل", "لكن", "لأن",
    "إن", "أن", "كان", "كانت", "يكون", "تكون", "تم", "قد", "ما", "لا", "لم", "لن",
    "كل", "بعض", "بين", "بعد", "قبل", "حتى", "اذا", "إذا", "حيث", "أي", "اي"
])


def normalize_arabic(text):
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = ARABIC_DIACRITICS.sub('', text)
    text = re.sub(r'[إأآا]', 'ا', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'ؤ', 'و', text)
    text = re.sub(r'ئ', 'ي', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'ـ', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def split_sentences(text):
    sents = re.split(r'[.!؟؛\n]+', text)
    return [s.strip() for s in sents if s.strip()]


def tokenize_words(text):
    return re.findall(r'[\u0600-\u06FFA-Za-z0-9]+', text)


def safe_div(a, b):
    return a / b if b != 0 else 0.0
