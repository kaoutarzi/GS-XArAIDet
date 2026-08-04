"""
Global explainability for the AraBERT classifier: occlusion-based token
and phrase importance.
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from collections import defaultdict

from .config import OUTPUT_DIR, MAX_LEN
from .text_cleaning import tokenize_words
from .text_viz_utils import wrap_arabic_text


def get_arabert_prob_fn(model, tokenizer, device):
    model.eval()

    def predict_proba(texts):
        probs = []
        with torch.no_grad():
            for txt in texts:
                enc = tokenizer(
                    str(txt), truncation=True, padding="max_length",
                    max_length=MAX_LEN, return_tensors="pt"
                ).to(device)
                out = model(**enc)
                p = torch.softmax(out.logits, dim=1).cpu().numpy()[0]
                probs.append(p)
        return np.array(probs)

    return predict_proba


def global_token_importance_arabert(test_df, tokenizer, model):
    print("\nRunning global token importance for AraBERT on FULL TEST SET...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    prob_fn = get_arabert_prob_fn(model, tokenizer, device)

    sample_df = test_df.reset_index(drop=True)
    token_scores = defaultdict(list)
    timing_rows = []
    total_start = time.time()

    for i, row in sample_df.iterrows():
        sample_start = time.time()
        text = row["text"]
        words = tokenize_words(text)
        base_prob = prob_fn([text])[0][1]

        for w in list(set(words))[:60]:
            masked = text.replace(w, "")
            masked_prob = prob_fn([masked])[0][1]
            token_scores[w].append(base_prob - masked_prob)

        timing_rows.append({"sample_id": i, "time_sec": time.time() - sample_start})

    elapsed = time.time() - total_start

    token_df = pd.DataFrame([
        {"token": tok, "mean_importance": np.mean(vals),
         "abs_importance": np.mean(np.abs(vals)), "count": len(vals)}
        for tok, vals in token_scores.items()
    ]).sort_values("abs_importance", ascending=False)

    token_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_global_token_importance.csv"), index=False)

    timing_df = pd.DataFrame(timing_rows)
    timing_df["cumulative_time_sec"] = timing_df["time_sec"].cumsum()
    timing_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_token_importance_per_sample_time.csv"), index=False)

    top_tokens = token_df.head(20).copy()
    top_tokens["token_display"] = top_tokens["token"].apply(wrap_arabic_text)

    plt.figure(figsize=(14, 10))
    sns.barplot(data=top_tokens, x="mean_importance", y="token_display")
    plt.title("AraBERT Global Important Tokens")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "arabert_global_tokens.png"), dpi=300)
    plt.close()

    pd.DataFrame([{"arabert_token_importance_total_time_sec": elapsed}]).to_csv(
        os.path.join(OUTPUT_DIR, "arabert_token_importance_total_time.csv"), index=False)

    return token_df


def extract_global_phrases_arabert(test_df, tokenizer, model):
    print("\nExtracting important phrases for AraBERT on FULL TEST SET...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    prob_fn = get_arabert_prob_fn(model, tokenizer, device)

    sample_df = test_df.reset_index(drop=True)
    phrase_scores = defaultdict(list)
    timing_rows = []
    total_start = time.time()

    for i, row in sample_df.iterrows():
        sample_start = time.time()
        text = row["text"]
        words = tokenize_words(text)
        base_prob = prob_fn([text])[0][1]

        ngrams = []
        for n in [2, 3]:
            ngrams.extend([" ".join(words[i:i + n]) for i in range(len(words) - n + 1)])

        for ph in list(set(ngrams))[:50]:
            masked = text.replace(ph, "")
            masked_prob = prob_fn([masked])[0][1]
            phrase_scores[ph].append(base_prob - masked_prob)

        timing_rows.append({"sample_id": i, "time_sec": time.time() - sample_start})

    elapsed = time.time() - total_start

    phrase_df = pd.DataFrame([
        {"phrase": ph, "mean_importance": np.mean(vals),
         "abs_importance": np.mean(np.abs(vals)), "count": len(vals)}
        for ph, vals in phrase_scores.items()
    ]).sort_values("abs_importance", ascending=False)

    phrase_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_global_phrase_importance.csv"), index=False)

    timing_df = pd.DataFrame(timing_rows)
    timing_df["cumulative_time_sec"] = timing_df["time_sec"].cumsum()
    timing_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_phrase_importance_per_sample_time.csv"), index=False)

    top_phrases = phrase_df.head(20).copy()
    top_phrases["phrase_display"] = top_phrases["phrase"].apply(wrap_arabic_text)

    plt.figure(figsize=(14, 10))
    sns.barplot(data=top_phrases, x="mean_importance", y="phrase_display")
    plt.title("AraBERT Global Important Phrases")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "arabert_global_phrases.png"), dpi=300)
    plt.close()

    pd.DataFrame([{"arabert_phrase_importance_total_time_sec": elapsed}]).to_csv(
        os.path.join(OUTPUT_DIR, "arabert_phrase_importance_total_time.csv"), index=False)

    return phrase_df
