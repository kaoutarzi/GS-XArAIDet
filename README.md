# AraGenAbs-Detect 🔍

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Status: Under Review](https://img.shields.io/badge/Status-Under%20Review-orange.svg)]()

**Interpretable Detection of AI-Generated Arabic Academic Abstracts**

A machine learning framework that detects AI-generated Arabic academic abstracts by combining handcrafted stylometric/readability features, classical ML baselines, fine-tuned transformer classifiers, and multi-level global explainability (LIME, SHAP, occlusion-based importance, and an interpretable surrogate model).

> **Anonymous Repository**: This repository has been prepared for anonymous peer review. All author-identifying information has been removed. Please do not attempt to de-anonymize the authors.

---

## 🎯 Overview

AraGenAbs-Detect addresses the challenge of distinguishing human-written from AI-generated Arabic academic abstracts. Beyond raw classification accuracy, the framework is built around **explainability**: every model in the pipeline — from simple linear baselines to a fine-tuned transformer — is paired with global explanation techniques so that *why* a text is flagged as AI-generated is as important as *whether* it is.

### Key Innovation
A three-layer explainability stack: (1) handcrafted Arabic-specific stylometric/readability features analyzed via LIME and SHAP, (2) occlusion-based token/phrase importance directly on the transformer, and (3) an interpretable decision-tree **surrogate model** trained to mimic the transformer's decisions, bridging black-box accuracy with white-box interpretability.

---

## ✨ Features

- ✅ **Pair-Aware Splitting**: Human/AI abstract pairs are kept together across train/val/test splits to prevent leakage
- 🧮 **Arabic-Specific Features**: AARI & OSMAN readability indices, plus 10+ lexical-diversity metrics (Yule's K, Herdan's C, MATTR, Honoré's R, etc.)
- 🏗️ **Classical + Transformer Pipeline**: Logistic Regression, SVM, Decision Tree baselines alongside fine-tuned AraBERT and AraT5
- 🔍 **Global Explainability**: LIME, SHAP, TF-IDF word importance, and occlusion-based token/phrase importance
- 🌳 **Interpretable Surrogate**: A decision tree trained to approximate transformer predictions, with fidelity metrics and exported rules
- 📊 **Model Comparison & Error Analysis**: Confusion matrices, agreement statistics, and exported misclassified examples
- 📦 **Modular & Extensible**: Clean, single-responsibility modules that are easy to customize and reuse

---

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Repository Structure](#-repository-structure)
- [Dataset](#-dataset)
- [Framework Architecture](#-framework-architecture)
- [Usage](#-usage)
- [Evaluation](#-evaluation)
- [Citation](#-citation)
- [License](#-license)

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone <anonymized-repository-url>
cd AraGenAbs-Detect

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python main.py
```

---

## 📦 Installation

### Requirements
- Python 3.8 or higher
- PyTorch 2.0+
- CUDA support (optional, for GPU-accelerated fine-tuning)

### Step-by-Step Installation

1. **Clone the Repository**
   ```bash
   git clone <anonymized-repository-url>
   cd AraGenAbs-Detect
   ```

2. **Create a Virtual Environment (Recommended)**
   ```bash
   python -m venv env
   source env/bin/activate  # On Windows: env\Scripts\activate
   ```

3. **Install Required Packages**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Installation**
   ```bash
   python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   ```

---

## 📁 Repository Structure

```
AraGenAbs-Detect/
│
├── src/                              # Source code modules
│   ├── config.py                     # Global settings, seeds, model IDs
│   ├── text_cleaning.py              # Arabic normalization & tokenization
│   ├── text_viz_utils.py             # Arabic text rendering for plots
│   ├── readability_metrics.py        # AARI & OSMAN readability indices
│   ├── stylometric_metrics.py        # Lexical diversity metrics
│   ├── feature_extraction.py         # Handcrafted feature matrix builder
│   ├── data_loading.py               # Pair-aware dataset loading/splitting
│   ├── classical_models.py           # LR / SVM / Decision Tree + CV
│   ├── explainability_classical.py   # LIME / SHAP / TF-IDF word importance
│   ├── transformer_dataset.py        # PyTorch Dataset + metrics
│   ├── transformer_training.py       # AraBERT / AraT5 fine-tuning
│   ├── explainability_transformer.py # Token/phrase occlusion importance
│   ├── surrogate_model.py            # Interpretable surrogate + SHAP
│   └── model_comparison.py           # Comparison & error analysis
│
├── outputs/                          # Generated at runtime (metrics, plots, CSVs)
├── main.py                           # End-to-end pipeline entry point
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
└── LICENSE                           # MIT License
```

---

## 🗂️ Dataset

The framework is evaluated on a publicly available Arabic academic-abstract dataset containing paired **human-written** and **AI-generated** abstracts.

**Content:**
- Human-written academic abstracts
- AI-generated academic abstracts (generated from title-conditioned prompts)

The dataset identifier is configured in `src/config.py` (`DATASET_NAME`) and is loaded via the Hugging Face `datasets` library. Human/AI pairs are tracked by `pair_id` and kept within the same split to avoid train/test leakage.

---

## 🏗️ Framework Architecture

### Stage 1: Handcrafted Feature Models
Classical classifiers trained on Arabic stylometric and readability features, selected via 5-fold stratified cross-validation:

| Model | Type | Notes |
|-------|------|-------|
| **Logistic Regression** | Linear | Fast, interpretable baseline |
| **SVM (RBF kernel)** | Non-linear | Probabilistic output for ROC-AUC |
| **Decision Tree** | Non-linear | Max depth 8, directly interpretable |

### Stage 2: Transformer Classifiers
Two Arabic-capable transformer encoders fine-tuned end-to-end:

| Model | Architecture | Language Support |
|-------|--------------|-------------------|
| **AraBERT** | BERT-based | Arabic |
| **AraT5** | T5-based encoder | Arabic |

### Stage 3: Explainability Layer
- **Classical models** → LIME (per-sample, aggregated globally), SHAP (Tree/Kernel/Linear explainers), TF-IDF logistic-regression word importances
- **AraBERT** → occlusion-based global token importance, occlusion-based global phrase (bigram/trigram) importance
- **Surrogate model** → a Decision Tree trained on handcrafted features to mimic AraBERT's predictions, evaluated for fidelity and explained via SHAP and exported rule text

---

## 🔄 Pipeline Overview

### Step 1: Load & Split
```
load_polishing_dataset_with_pairs() → paired human/AI abstracts
split_dataset_by_pairs(df) → pair-aware, balanced train/val/test splits
```

### Step 2: Handcrafted Features
```
build_feature_matrix(df) → 40+ stylometric & readability features
```

### Step 3: Classical Models
```
evaluate_classical_models_cv(X_train, y_train) → 5-fold CV comparison
fit_best_classical_model(...) → best model fit on full training set
```

### Step 4: Transformer Fine-Tuning
```
train_and_eval_arabert(train_df, val_df, test_df)
train_and_eval_aarat5(train_df, val_df, test_df)
```

### Step 5: Global Explainability
```
global_lime_classical(...) / global_shap_classical(...) / important_words_global(...)
global_token_importance_arabert(...) / extract_global_phrases_arabert(...)
```

### Step 6: Surrogate & Comparison
```
surrogate_model_for_arabert(...) → interpretable decision tree
compare_models_and_error_analysis(...) → agreement stats & misclassified examples
```

---

## 💻 Usage

### Running the Complete Pipeline

```bash
python main.py
```

This single command runs the entire pipeline end-to-end: data loading, feature extraction, classical model training, transformer fine-tuning, global explainability, and error analysis. All artifacts are written to `outputs/`.

### Using Individual Modules

```python
from src.data_loading import load_polishing_dataset_with_pairs, split_dataset_by_pairs
from src.feature_extraction import build_feature_matrix
from src.classical_models import evaluate_classical_models_cv, fit_best_classical_model

# Load and split data
df = load_polishing_dataset_with_pairs()
train_df, val_df, test_df = split_dataset_by_pairs(df)

# Extract handcrafted features
X_train, y_train = build_feature_matrix(train_df)
X_test, y_test = build_feature_matrix(test_df)

# Cross-validate and fit the best classical model
cv_results = evaluate_classical_models_cv(X_train, y_train)
best_model_name = cv_results.iloc[0]["model"]
pipe, y_pred, y_prob = fit_best_classical_model(
    X_train, y_train, X_test, y_test, best_model_name
)
```

### Available Models

```python
CLASSICAL_MODELS = ['LogisticRegression', 'SVM', 'DecisionTree']
TRANSFORMER_MODELS = {
    'AraBERT': 'aubmindlab/bert-base-arabertv02',
    'AraT5':   'SLPL/arayuz-base'
}
```

---

## 📊 Evaluation

### Metrics Reported
- **Accuracy, Precision, Recall, F1-score**
- **ROC-AUC**
- **Confusion Matrix** (classical, AraBERT, AraT5, and surrogate)
- **Explainability fidelity** (how closely the surrogate tree matches AraBERT's predictions)
- **Model agreement analysis** (AraBERT vs. surrogate agreement rate, joint/individual error counts)

All metrics, plots, and per-sample timing logs are saved as CSV/PNG files in `outputs/`.

---

## 📚 Requirements

```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
datasets
transformers
torch
scipy
textstat
shap
lime
arabic-reshaper
python-bidi
sentencepiece
accelerate
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 📖 Citation

If you use this framework in your research, please cite our paper:

```bibtex
@article{,
  title={Interpretable Detection of AI-Generated Arabic Academic Abstracts},
  author={},
  journal={Under Review},
  year={2025}
}
```

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025 [Anonymized for Review]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
```

---

## 🙏 Acknowledgments

This work builds upon these exceptional open-source projects:

- [Hugging Face Transformers](https://huggingface.co/transformers/) - State-of-the-art NLP models
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/) - Dataset loading & processing
- [PyTorch](https://pytorch.org/) - Deep learning framework
- [Scikit-learn](https://scikit-learn.org/) - Machine learning library
- [SHAP](https://shap.readthedocs.io/) & [LIME](https://github.com/marcotcr/lime) - Model explainability
- [textstat](https://pypi.org/project/textstat/) - Readability metrics

Special thanks to the Arabic NLP community for providing Arabic-optimized models and datasets.

---

## 📧 Contact & Support

This repository is anonymized for peer review. Author and contact information will be added upon publication.

---

<div align="center">

**⭐ If you find this project helpful, please consider giving it a star!**

</div>
