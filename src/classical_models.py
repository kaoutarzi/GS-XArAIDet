"""
Classical ML models (Logistic Regression, SVM, Decision Tree): training,
cross-validation and evaluation on handcrafted features.
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import SEED, OUTPUT_DIR


def get_classical_models():
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=SEED),
        "SVM": SVC(kernel="rbf", probability=True, random_state=SEED),
        "DecisionTree": DecisionTreeClassifier(random_state=SEED, max_depth=8),
    }


def evaluate_classical_models_cv(X_train, y_train):
    print("\n" + "=" * 80)
    print("CROSS-VALIDATION - CLASSICAL MODELS")
    print("=" * 80)

    models = get_classical_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    scoring = {"accuracy": "accuracy", "precision": "precision",
               "recall": "recall", "f1": "f1"}

    results = []
    for name, model in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])

        start = time.time()
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        elapsed = time.time() - start

        row = {
            "model": name,
            "acc_mean": np.mean(scores["test_accuracy"]),
            "acc_std": np.std(scores["test_accuracy"]),
            "precision_mean": np.mean(scores["test_precision"]),
            "precision_std": np.std(scores["test_precision"]),
            "recall_mean": np.mean(scores["test_recall"]),
            "recall_std": np.std(scores["test_recall"]),
            "f1_mean": np.mean(scores["test_f1"]),
            "f1_std": np.std(scores["test_f1"]),
            "cv_time_sec": elapsed
        }
        results.append(row)
        print(f"\n{name}")
        print(row)

    results_df = pd.DataFrame(results).sort_values("f1_mean", ascending=False)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "classical_cv_results.csv"), index=False)
    return results_df


def fit_best_classical_model(X_train, y_train, X_test, y_test, best_model_name):
    models = get_classical_models()
    model = models[best_model_name]

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", model)])

    start = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob) if y_prob is not None else 0,
        "train_time_sec": train_time
    }

    print("\n" + "=" * 80)
    print(f"BEST CLASSICAL MODEL: {best_model_name}")
    print("=" * 80)
    print(metrics)

    pd.DataFrame([metrics]).to_csv(
        os.path.join(OUTPUT_DIR, "best_classical_test_metrics.csv"), index=False)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Human", "Machine"], yticklabels=["Human", "Machine"])
    plt.title(f"{best_model_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "best_classical_confusion_matrix.png"))
    plt.close()

    return pipe, y_pred, y_prob
