"""
Comparison between AraBERT and the interpretable surrogate model, plus
misclassification / error analysis.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from .config import OUTPUT_DIR


def compare_models_and_error_analysis(arabert_pred_df, aarat5_pred_df, test_df, surrogate, X_test):
    print("\n" + "=" * 80)
    print("MODEL COMPARISON & ERROR ANALYSIS")
    print("=" * 80)

    arabert_preds = arabert_pred_df["arabert_pred"].values
    arabert_probs = arabert_pred_df["arabert_prob_machine"].values
    y_true = test_df["label"].values

    scaler = surrogate.named_steps["scaler"]
    X_test_scaled = scaler.transform(X_test)
    surrogate_preds = surrogate.predict(X_test_scaled)
    surrogate_probs = surrogate.predict_proba(X_test_scaled)[:, 1]

    arabert_cm = confusion_matrix(y_true, arabert_preds)
    surrogate_cm = confusion_matrix(y_true, surrogate_preds)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.heatmap(arabert_cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Human", "Machine"], yticklabels=["Human", "Machine"], ax=axes[0])
    axes[0].set_title("AraBERT Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")

    sns.heatmap(surrogate_cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=["Human", "Machine"], yticklabels=["Human", "Machine"], ax=axes[1])
    axes[1].set_title("Surrogate Model Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_comparison.png"), dpi=300)
    plt.close()

    arabert_metrics = {
        "model": "AraBERT",
        "accuracy": accuracy_score(y_true, arabert_preds),
        "precision": precision_score(y_true, arabert_preds, zero_division=0),
        "recall": recall_score(y_true, arabert_preds, zero_division=0),
        "f1": f1_score(y_true, arabert_preds, zero_division=0)
    }
    surrogate_metrics = {
        "model": "Surrogate",
        "accuracy": accuracy_score(y_true, surrogate_preds),
        "precision": precision_score(y_true, surrogate_preds, zero_division=0),
        "recall": recall_score(y_true, surrogate_preds, zero_division=0),
        "f1": f1_score(y_true, surrogate_preds, zero_division=0)
    }

    comparison_df = pd.DataFrame([arabert_metrics, surrogate_metrics])
    comparison_df.to_csv(os.path.join(OUTPUT_DIR, "model_metrics_comparison.csv"), index=False)
    print("Model Comparison:")
    print(comparison_df)

    arabert_misclassified = arabert_preds != y_true
    surrogate_misclassified = surrogate_preds != y_true

    def _errors(mask, preds, probs):
        errors = test_df[mask].copy()
        errors["true_label"] = y_true[mask]
        errors["predicted_label"] = preds[mask]
        errors["confidence"] = probs[mask]
        errors["true_label_name"] = errors["true_label"].map({0: "Human", 1: "Machine"})
        errors["predicted_label_name"] = errors["predicted_label"].map({0: "Human", 1: "Machine"})
        return errors[["text", "true_label_name", "predicted_label_name", "confidence"]]

    arabert_errors_clean = _errors(arabert_misclassified, arabert_preds, arabert_probs)
    arabert_errors_clean.to_csv(os.path.join(OUTPUT_DIR, "arabert_misclassified_examples.csv"), index=False)
    print(f"\nAraBERT misclassified: {len(arabert_errors_clean)}/{len(test_df)} samples")

    surrogate_errors_clean = _errors(surrogate_misclassified, surrogate_preds, surrogate_probs)
    surrogate_errors_clean.to_csv(os.path.join(OUTPUT_DIR, "surrogate_misclassified_examples.csv"), index=False)
    print(f"Surrogate misclassified: {len(surrogate_errors_clean)}/{len(test_df)} samples")

    both_wrong = arabert_misclassified & surrogate_misclassified
    only_arabert_wrong = arabert_misclassified & ~surrogate_misclassified
    only_surrogate_wrong = surrogate_misclassified & ~arabert_misclassified

    print(f"Both models misclassified: {both_wrong.sum()} samples")
    print(f"Only AraBERT wrong: {only_arabert_wrong.sum()} samples")
    print(f"Only Surrogate wrong: {only_surrogate_wrong.sum()} samples")

    agreement = (arabert_preds == surrogate_preds).sum()
    agreement_pct = 100 * agreement / len(test_df)

    agreement_stats = pd.DataFrame([{
        "total_samples": len(test_df),
        "agreement_count": agreement,
        "agreement_percentage": agreement_pct,
        "both_misclassified": both_wrong.sum(),
        "only_arabert_wrong": only_arabert_wrong.sum(),
        "only_surrogate_wrong": only_surrogate_wrong.sum()
    }])
    agreement_stats.to_csv(os.path.join(OUTPUT_DIR, "model_agreement_analysis.csv"), index=False)

    return comparison_df, arabert_errors_clean, surrogate_errors_clean
