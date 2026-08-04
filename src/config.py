"""
Global configuration and reproducibility settings.
"""

import os
import random
import numpy as np
import torch

# ------------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------------
# Model identifiers (public pretrained checkpoints)
# ------------------------------------------------------------------
ARABERT_MODEL = "aubmindlab/bert-base-arabertv02"
ARAT5_MODEL = "UBC-NLP/AraT5-base"
MAX_LEN = 256

# ------------------------------------------------------------------
# Dataset identifier (public HF dataset)
# ------------------------------------------------------------------
DATASET_NAME = "KFUPM-JRCAI/arabic-generated-abstracts"
DATASET_CONFIG = "from_title"
