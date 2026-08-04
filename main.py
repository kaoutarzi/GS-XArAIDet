"""
End-to-end pipeline: data loading -> feature extraction -> classical
models -> transformer models -> global explainability -> model
comparison / error analysis.

Run with:
    python main.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

from src.config import OUTPUT_DIR
from src.data_loading import load_polishing_dataset_with_pairs, split_dataset_by_pairs
from src.feature_extraction import build_feature_matrix
from src.classical_models import evaluate_classical_models_cv, fit_best_classical_model
from src.explainability_classical import (
    global_lime_classical, global_shap_classical, important_words_global
)
from src.transformer_training import train_and_eval_arabert, train_and_eval_aarat5
from src.explainability_transformer import (
    global_token_importance_arabert, extract_global_phrases_arabert
)
from src.surrogate_model import surrogate_model_for_arabert
from src.model_comparison import compare_models_and_error_analysis


def main():
    # 1. Load data with pair tracking
    df = load_polishing_dataset_with_pairs()

    # 2. Pair-aware train/val/test split
    train_df, val_df, test_df = split_dataset_by_pairs(df)

    # 3. Handcrafted feature extraction
    print("\nExtracting handcrafted features...")
    X_train, y_train = build_feature_matrix(train_df)
    X_val, y_val = build_feature_matrix(val_df)
    X_test, y_test = build_feature_matrix(test_df)

    X_train.to_csv(os.path.join(OUTPUT_DIR, "X_train_features.csv"), index=False)
    X_test.to_csv(os.path.join(OUTPUT_DIR, "X_test_features.csv"), index=False)

    # 4. Classical model cross-validation & best-model fit
    cv_results = evaluate_classical_models_cv(X_train, y_train)
    best_model_name = cv_results.iloc[0]["model"]

    best_model_pipe, y_pred_classical, y_prob_classical = fit_best_classical_model(
        X_train, y_train, X_test, y_test, best_model_name
    )

    # 5. Global explainability for the classical model
    global_lime_classical(best_model_pipe, X_train, X_test, X_train.columns.tolist())
    global_shap_classical(best_model_pipe, X_train, X_test)
    important_words_global(train_df, y_train)

    # 6. Transformer models
    arabert_trainer, arabert_tokenizer, arabert_model, arabert_test_pred_df = \
        train_and_eval_arabert(train_df, val_df, test_df)

    aarat5_trainer, aarat5_tokenizer, aarat5_model, aarat5_test_pred_df = \
        train_and_eval_aarat5(train_df, val_df, test_df)

    # 7. AraBERT explainability (token / phrase occlusion importance)
    global_token_importance_arabert(test_df, arabert_tokenizer, arabert_model)
    extract_global_phrases_arabert(test_df, arabert_tokenizer, arabert_model)

    # 8. Interpretable surrogate model for AraBERT
    surrogate, surrogate_feat_df, surrogate_shap_df, test_pseudo, surrogate_pred = \
        surrogate_model_for_arabert(train_df, test_df, arabert_tokenizer, arabert_model)

    # 9. Model comparison & error analysis
    compare_models_and_error_analysis(
        arabert_test_pred_df, aarat5_test_pred_df, test_df, surrogate, X_test
    )

    print("\n" + "=" * 80)
    print(f"All outputs saved in: {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()
