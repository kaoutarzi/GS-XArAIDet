"""
Pair-aware loading and splitting of the human/machine abstract dataset.
"""

import os
import numpy as np
import pandas as pd
from datasets import load_dataset

from .config import SEED, OUTPUT_DIR, DATASET_NAME, DATASET_CONFIG
from .text_cleaning import normalize_arabic


def load_polishing_dataset_with_pairs():
    """Load the dataset and track human/machine pairs so they can be kept
    within the same split during train/val/test partitioning."""
    print("=" * 80)
    print("LOADING DATASET WITH PAIR TRACKING")
    print("=" * 80)

    dataset = load_dataset(DATASET_NAME)
    ds = dataset[DATASET_CONFIG]

    pairs = []
    for idx, sample in enumerate(ds):
        human = sample.get("original_abstract", "")
        machine = sample.get("openai_generated_abstract", "")

        if (isinstance(human, str) and len(human.split()) >= 30 and
                isinstance(machine, str) and len(machine.split()) >= 30):
            pairs.append({
                "pair_id": idx,
                "human_text": normalize_arabic(human),
                "machine_text": normalize_arabic(machine)
            })

    print(f"Total pairs loaded: {len(pairs)}")

    rows = []
    for pair in pairs:
        rows.append({"text": pair["human_text"], "label": 0,
                      "source": "human", "pair_id": pair["pair_id"]})
        rows.append({"text": pair["machine_text"], "label": 1,
                      "source": "machine", "pair_id": pair["pair_id"]})

    df = pd.DataFrame(rows)
    print(f"Initial dataset size: {len(df)}")
    print(df["label"].value_counts())

    return df


def balance_split(df, split_name):
    """Balance a split by sampling equal human and machine examples."""
    human_df = df[df["label"] == 0]
    machine_df = df[df["label"] == 1]
    n = min(len(human_df), len(machine_df))
    balanced = pd.concat([human_df.iloc[:n], machine_df.iloc[:n]], axis=0)
    balanced = balanced.sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f"  {split_name}: balanced to {len(balanced)} samples")
    return balanced


def split_dataset_by_pairs(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15):
    """Split the dataset into train/val/test while keeping human-AI pairs
    together, then balance each split."""
    print("\n" + "=" * 80)
    print("PAIR-AWARE DATASET SPLITTING")
    print("=" * 80)

    unique_pairs = df["pair_id"].unique()
    n_pairs = len(unique_pairs)

    np.random.seed(SEED)
    shuffled_pairs = np.random.permutation(unique_pairs)

    n_train = int(n_pairs * train_ratio)
    n_val = int(n_pairs * val_ratio)

    train_pairs = shuffled_pairs[:n_train]
    val_pairs = shuffled_pairs[n_train:n_train + n_val]
    test_pairs = shuffled_pairs[n_train + n_val:]

    train_df = df[df["pair_id"].isin(train_pairs)].reset_index(drop=True)
    val_df = df[df["pair_id"].isin(val_pairs)].reset_index(drop=True)
    test_df = df[df["pair_id"].isin(test_pairs)].reset_index(drop=True)

    train_df = balance_split(train_df, "train")
    val_df = balance_split(val_df, "validation")
    test_df = balance_split(test_df, "test")

    print("\nFinal split sizes:")
    print(f"Train: {len(train_df)} ({train_df['label'].value_counts().to_dict()})")
    print(f"Val:   {len(val_df)} ({val_df['label'].value_counts().to_dict()})")
    print(f"Test:  {len(test_df)} ({test_df['label'].value_counts().to_dict()})")

    train_df.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(OUTPUT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)

    return train_df, val_df, test_df
