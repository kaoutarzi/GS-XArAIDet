"""
Interpretable Decision Tree surrogate trained to mimic AraBERT predictions
from handcrafted features, with SHAP-based explanation of the surrogate.
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import shap

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from .config import SEED, OUTPUT_DIR
from .feature_extraction import extract_features


def _arabert_predict_labels(texts, tokenizer, model, batch_size=32):
    all_preds = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        enc = tokenizer(batch_texts, truncation=True, padding=True,
                         max_length=256, return_tensors="pt")
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds)
    return np.array(all_preds)


def surrogate_model_for_arabert(train_df, test_df, tokenizer, model):
    print("\nTraining interpretable surrogate model for AraBERT predictions...")

    X_train = pd.DataFrame([extract_features(t) for t in train_df["text"]])
    X_test = pd.DataFrame([extract_features(t) for t in test_df["text"]])

    train_pseudo = _arabert_predict_labels(train_df["text"].tolist(), tokenizer, model)
    test_pseudo = _arabert_predict_labels(test_df["text"].tolist(), tokenizer, model)

    start = time.time()
    surrogate = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, random_state=SEED))
    ])
    surrogate.fit(X_train, train_pseudo)
    surrogate_time = time.time() - start

    surrogate_pred = surrogate.predict(X_test)

    fidelity_df = pd.DataFrame([{
        "fidelity_accuracy": accuracy_score(test_pseudo, surrogate_pred),
        "fidelity_precision": precision_score(test_pseudo, surrogate_pred, zero_division=0),
        "fidelity_recall": recall_score(test_pseudo, surrogate_pred, zero_division=0),
        "fidelity_f1": f1_score(test_pseudo, surrogate_pred, zero_division=0),
        "surrogate_train_time_sec": surrogate_time
    }])
    fidelity_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_surrogate_fidelity.csv"), index=False)
    print("Surrogate fidelity:")
    print(fidelity_df)

    clf = surrogate.named_steps["clf"]
    feat_df = pd.DataFrame({
        "feature": X_train.columns, "importance": clf.feature_importances_
    }).sort_values("importance", ascending=False)
    feat_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_surrogate_feature_importance.csv"), index=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=feat_df.head(15), x="importance", y="feature")
    plt.title("AraBERT Surrogate Global Feature Importance (Decision Tree)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "arabert_surrogate_feature_importance.png"), dpi=300)
    plt.close()

    rules = export_text(clf, feature_names=list(X_train.columns))
    with open(os.path.join(OUTPUT_DIR, "arabert_surrogate_rules.txt"), "w", encoding="utf-8") as f:
        f.write(rules)

    plt.figure(figsize=(24, 14))
    plot_tree(clf, feature_names=X_train.columns, class_names=["Human", "AI"],
              filled=True, rounded=True, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "arabert_surrogate_tree.png"), dpi=300)
    plt.close()

    X_train_scaled = surrogate.named_steps["scaler"].transform(X_train)
    X_test_scaled = surrogate.named_steps["scaler"].transform(X_test)

    explainer = shap.TreeExplainer(clf)
    shap_values_all = []
    sample_times = []
    total_start = time.time()

    for i in range(len(X_test_scaled)):
        sample_start = time.time()
        sv = explainer.shap_values(X_test_scaled[i:i + 1])
        sample_times.append({"sample_id": i, "time_sec": time.time() - sample_start})
        vals = sv[1][0] if isinstance(sv, list) else sv[0]
        shap_values_all.append(vals)

    total_elapsed = time.time() - total_start
    vals = np.array(shap_values_all)
    if vals.ndim == 3:
        vals = vals[:, :, 1]

    shap_df = pd.DataFrame({
        "feature": X_train.columns, "shap_importance": np.abs(vals).mean(axis=0)
    }).sort_values("shap_importance", ascending=False)
    shap_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_surrogate_shap_importance.csv"), index=False)

    time_df = pd.DataFrame(sample_times)
    time_df["cumulative_time_sec"] = time_df["time_sec"].cumsum()
    time_df.to_csv(os.path.join(OUTPUT_DIR, "arabert_surrogate_per_sample_time.csv"), index=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(data=shap_df.head(15), x="shap_importance", y="feature")
    plt.title("AraBERT Surrogate SHAP Global Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "arabert_surrogate_shap_bar.png"), dpi=300)
    plt.close()

    try:
        shap.summary_plot(vals, pd.DataFrame(X_test_scaled, columns=X_train.columns), show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "arabert_surrogate_shap_summary.png"),
                    bbox_inches="tight", dpi=300)
        plt.close()
    except Exception:
        pass

    pd.DataFrame([{"arabert_surrogate_shap_total_time_sec": total_elapsed}]).to_csv(
        os.path.join(OUTPUT_DIR, "arabert_surrogate_shap_total_time.csv"), index=False)

    return surrogate, feat_df, shap_df, test_pseudo, surrogate_pred
