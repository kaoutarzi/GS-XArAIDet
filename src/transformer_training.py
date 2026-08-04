"""
Fine-tuning and evaluation of transformer classifiers (AraBERT, AraT5).
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
from scipy.special import softmax

from .config import OUTPUT_DIR, ARABERT_MODEL, ARAT5_MODEL
from .transformer_dataset import TextDataset, compute_metrics


def _build_training_args(output_dir):
    use_fp16 = torch.cuda.is_available()
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=3e-5,
        save_strategy="epoch",
        eval_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=use_fp16,
        report_to="none",
        save_total_limit=1
    )


def _evaluate_and_save(trainer, test_df, test_dataset, label_col, prob_col,
                        metrics_filename, cm_filename, predictions_filename, cmap):
    pred_output = trainer.predict(test_dataset)
    logits = pred_output.predictions
    y_pred = np.argmax(logits, axis=1)
    y_prob = softmax(logits, axis=1)[:, 1]
    y_true = test_df["label"].values

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }
    print(metrics)
    pd.DataFrame([metrics]).to_csv(os.path.join(OUTPUT_DIR, metrics_filename), index=False)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                xticklabels=["Human", "Machine"], yticklabels=["Human", "Machine"])
    plt.title(cm_filename.replace("_", " ").replace(".png", "").title())
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, cm_filename), dpi=300)
    plt.close()

    pred_df = test_df.copy()
    pred_df[label_col] = y_pred
    pred_df[prob_col] = y_prob
    pred_df.to_csv(os.path.join(OUTPUT_DIR, predictions_filename), index=False)

    return pred_df, metrics


def train_and_eval_arabert(train_df, val_df, test_df):
    print("\n" + "=" * 80)
    print("TRAINING ARABERT")
    print("=" * 80)

    tokenizer = AutoTokenizer.from_pretrained(ARABERT_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(ARABERT_MODEL, num_labels=2)

    train_dataset = TextDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer)
    val_dataset = TextDataset(val_df["text"].tolist(), val_df["label"].tolist(), tokenizer)
    test_dataset = TextDataset(test_df["text"].tolist(), test_df["label"].tolist(), tokenizer)

    training_args = _build_training_args("./arabert_output")
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset,
                       eval_dataset=val_dataset, compute_metrics=compute_metrics)

    start = time.time()
    trainer.train()
    train_time = time.time() - start
    print(f"AraBERT train time: {train_time:.1f}s")

    pred_df, metrics = _evaluate_and_save(
        trainer, test_df, test_dataset,
        "arabert_pred", "arabert_prob_machine",
        "arabert_test_metrics.csv", "arabert_confusion_matrix.png",
        "arabert_test_predictions.csv", "Blues"
    )

    return trainer, tokenizer, model, pred_df


def train_and_eval_aarat5(train_df, val_df, test_df):
    print("\n" + "=" * 80)
    print("TRAINING AraT5")
    print("=" * 80)

    try:
        tokenizer = AutoTokenizer.from_pretrained(ARAT5_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(ARAT5_MODEL, num_labels=2)
    except Exception as e:
        print(f"Warning: Could not load AraT5 model ({e}).")
        return None, None, None, None

    train_dataset = TextDataset(train_df["text"].tolist(), train_df["label"].tolist(), tokenizer)
    val_dataset = TextDataset(val_df["text"].tolist(), val_df["label"].tolist(), tokenizer)
    test_dataset = TextDataset(test_df["text"].tolist(), test_df["label"].tolist(), tokenizer)

    training_args = _build_training_args("./aarat5_output")
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset,
                       eval_dataset=val_dataset, compute_metrics=compute_metrics)

    start = time.time()
    trainer.train()
    train_time = time.time() - start
    print(f"AraT5 train time: {train_time:.1f}s")

    pred_df, metrics = _evaluate_and_save(
        trainer, test_df, test_dataset,
        "aarat5_pred", "aarat5_prob_machine",
        "aarat5_test_metrics.csv", "aarat5_confusion_matrix.png",
        "aarat5_test_predictions.csv", "Greens"
    )

    return trainer, tokenizer, model, pred_df
