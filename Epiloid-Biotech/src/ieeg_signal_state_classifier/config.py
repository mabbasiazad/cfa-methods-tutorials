"""Shared settings: paths, STFT parameters, classes, experiments, hyperparameters."""
import os
import random
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------- paths
CODE_DIR = Path(__file__).resolve().parent
# Default: Epiloid-Biotech/data/ (same place the iEEG tutorial uses).
# Override with:  export IEEG_DATA_DIR=/path/to/folder/with/DATASET_FNUSA
DATA_DIR = Path(os.environ.get("IEEG_DATA_DIR", CODE_DIR.parents[1] / "data"))
SPECTROGRAM_DIR = DATA_DIR / "spectrograms"   # written by step 0 (~16 GB)
RESULTS_DIR = CODE_DIR / "results"

# One folder per hospital, each with segments.csv + one .mat file per segment
DATASET_DIRS = {
    "fnusa": DATA_DIR / "DATASET_FNUSA",  # St. Anne's University Hospital, Brno (50 Hz mains)
    "mayo": DATA_DIR / "DATASET_MAYO",    # Mayo Clinic, USA (60 Hz mains)
}
SITE_LABELS = {"fnusa": "FNUSA", "mayo": "Mayo"}

# ---------------------------------------------------------------- signal / STFT
FS = 5000          # sampling frequency (Hz); every segment is 3 s = 15000 samples
NPERSEG = 256      # STFT window length (samples)
NOVERLAP = 128     # 50 % window overlap
NFFT = 1024        # FFT points -> 4.88 Hz per frequency bin
N_FREQ = 200       # keep the first 200 bins (0 to ~976 Hz)
N_TIME = 116       # number of STFT windows in a 3 s segment

# ---------------------------------------------------------------- classes
# category_id in segments.csv -> readable name
CLASS_NAMES = ["powerline", "artifact", "pathological", "physiological"]
# Without the power-line class (cross-institution) ids shift down by one
CLASS_NAMES_NO_POWERLINE = CLASS_NAMES[1:]

# ---------------------------------------------------------------- experiments
# Exactly the evaluations of Nejedly et al. 2020 (Sci Data 7:179), Tables 2 and 3.
EXPERIMENTS = (
    # Table 2: train on two reviewers, test on the third (4 classes, same hospital)
    [{"name": f"reviewer_{site}_test_r{r}", "kind": "cross_reviewer", "site": site, "test_reviewer": r}
     for site in ("fnusa", "mayo") for r in (1, 2, 3)]
    # Table 3: train on one hospital, test on the other (3 classes, power line removed)
    + [{"name": "institution_fnusa_to_mayo", "kind": "cross_institution", "site": "fnusa", "test_site": "mayo"},
       {"name": "institution_mayo_to_fnusa", "kind": "cross_institution", "site": "mayo", "test_site": "fnusa"}]
)

# Published numbers (mean over classes), for side-by-side comparison
PAPER_RESULTS = {
    "reviewer_mayo_test_r1": (0.97, 0.92), "reviewer_mayo_test_r2": (0.99, 0.97),
    "reviewer_mayo_test_r3": (0.95, 0.91),
    "reviewer_fnusa_test_r1": (0.94, 0.86), "reviewer_fnusa_test_r2": (0.87, 0.72),
    "reviewer_fnusa_test_r3": (0.91, 0.83),
    "institution_fnusa_to_mayo": (0.80, 0.71), "institution_mayo_to_fnusa": (0.84, 0.74),
}  # experiment -> (AUROC, AUPRC)

# ---------------------------------------------------------------- training
# One fixed recipe for every experiment; nothing is tuned on a test set.
EPOCHS = 10
BATCH_SIZE = 32
WEIGHT_DECAY = 1e-4
VALIDATION_FRACTION = 0.15  # share of training segments (whole patients) held out to pick the best epoch
SEEDS = (0, 1, 2)

MODELS = {
    # our model (slides 4-6)
    "cnn_transformer": {"lr": 1e-4},
    # the paper's model, re-trained with the same pipeline as a baseline
    "cnn_gru_paper": {"lr": 1e-3},
}

DEVICE = "cuda" if torch.cuda.is_available() else (
    "mps" if torch.backends.mps.is_available() else "cpu")


def set_seed(seed):
    """Make runs repeatable (up to GPU non-determinism)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
