"""
Global explainability for classical models: LIME, SHAP, and
TF-IDF-based important-word extraction.
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .config import SEED, OUTPUT_DIR
from .text_cleaning import normalize_arabic, tokenize_words
from .text_viz_utils import wrap_arabic_text


def global_lime_classical(model_pipe, X_train, X_test, feature_names):
    print("\nRunning GLOBAL LIME for classical model on FULL TEST SET...")

    scaler = model_pipe.named_steps["scaler"]
    clf = model_pipe.named_steps["clf"]

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    explainer = LimeTabularExplainer(
        training_data=X_train_scaled,
        feature_names=feature_names,
        class_names=["Human", "Machine"],
        mode="classification"
    )

    lime_rows = []
    timing_rows = []
    total_start = time.time()

    for i in range(len(X_test_scaled)):
        sample_start = time.time()
        exp = explainer.explain_instance(
            X_test_scaled[i], clf.predict_proba, num_features=len(feature_names)
        )
        timing_rows.append({"sample_id": i, "time_sec": time.time() - sample_start})

        for feat_rule, weight in dict(exp.as_list()).items():
            lime_rows.append({"sample_id": i, "feature_rule": feat_rule, "weight": weight})

    lime_df = pd.DataFrame(lime_rows)
    total_elapsed = time.time() - total_start

    def extract_base_feature(rule):
        for f in feature_names:
            if f in rule:
                return f
        return rule

    lime_df["feature"] = lime_df["feature_rule"].apply(extract_base_feature)

    global_lime = lime_df.groupby("feature")["weight"].mean().reset_index()
    global_lime["abs_weight"] = global_lime["weight"].abs()
    global_lime = global_lime.sort_values("abs_weight", ascending=False)
    global_lime.to_csv(os.path.join(OUTPUT_DIR, "global_lime_classical.csv"), index=False)

    time_df = pd.DataFrame(timing_rows)
    time_df["cumulative_time_sec"] = time_df["time_sec"].cumsum()
    time_df.to_csv(os.path.join(OUTPUT_DIR, "lime_classical_per_sample_time.csv"), index=False)

    top10 = global_lime.head(10)
    plt.figure(figsize=(12, 7))
    sns.barplot(data=top10, x="weight", y="feature")
    plt.title("Global LIME - Top 10 Classical Features")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "global_lime_classical_top10.png"), dpi=300)
    plt.close()

    pd.DataFrame([{"lime_total_time_sec": total_elapsed}]).to_csv(
        os.path.join(OUTPUT_DIR, "lime_classical_total_time.csv"), index=False)

    return global_lime


def global_shap_classical(model_pipe, X_train, X_test):
    print("\nRunning GLOBAL SHAP for classical model on FULL TEST SET...")

    scaler = model_pipe.named_steps["scaler"]
    clf = model_pipe.named_steps["clf"]

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    feature_names = X_train.columns.tolist()

    sample_times = []
    all_values = []
    total_start = time.time()

    if isinstance(clf, (LogisticRegression, DecisionTreeClassifier)):
        if isinstance(clf, LogisticRegression):
            explainer = shap.Explainer(clf, X_train_scaled, feature_names=feature_names)
        else:
            explainer = shap.TreeExplainer(clf)

        for i in range(len(X_test_scaled)):
            sample_start = time.time()
            sv = explainer(X_test_scaled[i:i + 1])
            sample_times.append({"sample_id": i, "time_sec": time.time() - sample_start})

            vals = sv.values
            if vals.ndim == 3:
                vals = vals[:, :, 1]
            all_values.append(vals.reshape(1, -1)[0])

        values = np.array(all_values)
    else:
        background = shap.sample(X_train_scaled, min(100, len(X_train_scaled)), random_state=SEED)
        explainer = shap.KernelExplainer(clf.predict_proba, background)

        for i in range(len(X_test_scaled)):
            sample_start = time.time()
            sv = explainer.shap_values(X_test_scaled[i:i + 1])
            sample_times.append({"sample_id": i, "time_sec": time.time() - sample_start})

            if isinstance(sv, list):
                vals = sv[1][0]
            else:
                vals = sv[0, :, 1] if sv.ndim == 3 else sv[0]
            all_values.append(vals)

        values = np.array(all_values)

    total_elapsed = time.time() - total_start

    mean_abs_shap = np.abs(values).mean(axis=0)
    shap_df = pd.DataFrame({"feature": feature_names, "shap_importance": mean_abs_shap})
    shap_df = shap_df.sort_values("shap_importance", ascending=False)
    shap_df.to_csv(os.path.join(OUTPUT_DIR, "global_shap_classical.csv"), index=False)

    time_df = pd.DataFrame(sample_times)
    time_df["cumulative_time_sec"] = time_df["time_sec"].cumsum()
    time_df.to_csv(os.path.join(OUTPUT_DIR, "shap_classical_per_sample_time.csv"), index=False)

    top10 = shap_df.head(10)
    plt.figure(figsize=(12, 7))
    sns.barplot(data=top10, x="shap_importance", y="feature")
    plt.title("Global SHAP - Top 10 Classical Features")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "global_shap_classical_top10.png"), dpi=300)
    plt.close()

    try:
        shap.summary_plot(values, X_test_scaled, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "global_shap_classical_beeswarm.png"),
                    bbox_inches="tight", dpi=300)
        plt.close()
    except Exception:
        pass

    pd.DataFrame([{"shap_total_time_sec": total_elapsed}]).to_csv(
        os.path.join(OUTPUT_DIR, "shap_classical_total_time.csv"), index=False)

    return shap_df


def important_words_global(df_train, y_train):
    print("\nExtracting important global words (classical)...")

    vectorizer = TfidfVectorizer(
        tokenizer=tokenize_words, preprocessor=normalize_arabic,
        max_features=5000, ngram_range=(1, 2)
    )
    X_tfidf = vectorizer.fit_transform(df_train["text"])
    clf = LogisticRegression(max_iter=2000, random_state=SEED)
    clf.fit(X_tfidf, y_train)

    vocab = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]
    word_df = pd.DataFrame({"term": vocab, "weight": coefs})

    human_words = word_df.sort_values("weight", ascending=True).head(20).copy()
    machine_words = word_df.sort_values("weight", ascending=False).head(20).copy()

    word_df.to_csv(os.path.join(OUTPUT_DIR, "global_important_words_classical.csv"), index=False)

    human_words["term_display"] = human_words["term"].apply(wrap_arabic_text)
    machine_words["term_display"] = machine_words["term"].apply(wrap_arabic_text)

    plt.figure(figsize=(14, 10))
    sns.barplot(data=machine_words, x="weight", y="term_display")
    plt.title("Top Global Words -> Machine", fontsize=15)
    plt.xlabel("Weight")
    plt.ylabel("Term")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_machine_words_classical.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(14, 10))
    sns.barplot(data=human_words, x="weight", y="term_display")
    plt.title("Top Global Words -> Human", fontsize=15)
    plt.xlabel("Weight")
    plt.ylabel("Term")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_human_words_classical.png"), dpi=300)
    plt.close()

    return word_df
