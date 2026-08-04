# GS-XArAIDet
### Generation Strategy-Aware Explainable Detection of AI-Generated Arabic Abstracts

This repository contains the code, data splits, and outputs for our study on detecting
AI-generated Arabic academic abstracts under three generation strategies — **Polishing**,
**Title-Only**, and **Title+Content** — using both classical stylometric models (LR, SVM, DT)
and transformer-based models (AraBERT, AraT5), with explainability analysis via **LIME** and **SHAP**.

📄 Paper: *Generation Strategy-Aware Explainable Detection of AI-Generated Arabic Abstracts*
Kaoutar Zita, Attia Nehar, Abdelkader Khelil, Slimane Bellaouar, Hadda Cherroun
Preprint submitted to Elsevier.
Link: <ADD_PAPER_LINK_HERE>

---

## Overview

We investigate:
1. **Detection performance** of classical ML models vs. transformer-based models across
   three GPT-4 generation strategies, with cross-generator validation on Jais and Llama.
2. **Explainability**: which stylometric/structural features drive detection decisions,
   using LIME and SHAP applied consistently to both model families (see `docs/explainability_notes.md`
   for an important note on how Figures 3–6 were produced).

Pipeline (see Figure 1 in the paper):

```
Data & Generation Strategies → Preprocessing & Feature Extraction → Detection Models → Explainability (LIME/SHAP)
```

---

## Repository Structure

```
data/               pre-split train/val/test CSVs per generation strategy
src/                all pipeline code (preprocessing, features, models, explainability)
notebooks/          step-by-step notebooks matching each stage of the pipeline
outputs/            metrics, figures, and explainability tables (Excel/CSV)
docs/               internal notes, incl. LIME weight vs. Gini importance clarification
```

See inline comments in each module for details.

---

## Reproducing the Results

### 1. Environment setup

```bash
python -m venv venv
source venv/bin/activate        # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

### 2. Data

Pre-split CSVs (`train.csv`, `val.csv`, `test.csv`) for each generation strategy are provided
under `data/splits/<strategy>/`, each with `text` and `label` columns
(`0` = human-written, `1` = AI-generated). These were built with pair-aware splitting so that
human/AI pairs derived from the same source abstract never leak across splits
(see `src/preprocessing/build_splits.py`).

If you want to rebuild the splits from scratch:

```bash
python src/preprocessing/build_splits.py
```

This pulls from the [KFUPM-JRCAI/arabic-generated-abstracts](https://huggingface.co/datasets/KFUPM-JRCAI/arabic-generated-abstracts) dataset.

### 3. Train classical models + AraBERT/AraT5

```bash
python -m notebooks.02_classical_models_cv     # or run the corresponding .ipynb
python -m notebooks.03_arabert_arat5_training
```

Outputs (metrics, confusion matrices) are saved under `outputs/metrics/` and `outputs/figures/`.

### 4. Explainability analysis

```bash
python -m notebooks.04_explainability_svm         # Figure 3 (LIME) + Figure 4 (SHAP)
python -m notebooks.05_explainability_surrogate    # Figure 5 (LIME) + Figure 6 (SHAP)
```

**Important:** Figures 3 and 5 both use LIME, applied identically to the SVM and to the
AraBERT surrogate Decision Tree, so they are directly comparable. Gini-based feature
importance for the surrogate tree is also computed as a secondary diagnostic and saved
separately (`outputs/explainability_tables/surrogate_GINI_importance_NOT_LIME.xlsx`) —
it is **not** the same quantity as the LIME weights and should not be compared side-by-side
with Figure 3. See `docs/explainability_notes.md` for details.

### 5. Cross-generator evaluation (Jais, Llama)

```bash
python -m notebooks.06_cross_generator_eval
```

Produces Figure 2.

---

## Citation

If you use this code or dataset splits, please cite:

```bibtex
@article{zita2026gsxarait,
  title   = {Generation Strategy-Aware Explainable Detection of AI-Generated Arabic Abstracts},
  author  = {Zita, Kaoutar and Nehar, Attia and Khelil, Abdelkader and Bellaouar, Slimane and Cherroun, Hadda},
  journal = {Preprint submitted to Elsevier},
  year    = {2026}
}
```

## Contact

- Kaoutar Zita — zita.kaoutar@univ-ghardaia.edu.dz
- Attia Nehar — neharattia@univ-djelfa.dz

## License

This project is released under the [MIT License](LICENSE).
