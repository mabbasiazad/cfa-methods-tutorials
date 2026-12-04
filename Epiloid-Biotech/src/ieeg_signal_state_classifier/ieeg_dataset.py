"""iEEG segments: raw signal -> spectrogram, and the train / validation / test splits."""
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.signal as signal
import scipy.stats as stats

import config


# ---------------------------------------------------------------- one segment
def load_raw_segment(site, segment_id):
    """Raw voltage trace of one 3 s segment, shape (15000,)."""
    return sio.loadmat(config.DATASET_DIRS[site] / f"{segment_id}.mat")["data"][0, :]


def compute_stft(raw):
    """Raw trace -> z-scored spectrogram (N_FREQ, N_TIME), plus window centre times (s)."""
    _, times, sxx = signal.spectrogram(raw, fs=config.FS, nperseg=config.NPERSEG,
                                       noverlap=config.NOVERLAP, nfft=config.NFFT)
    sxx = stats.zscore(sxx[:config.N_FREQ, :], axis=1)  # normalise each frequency band over time
    return np.nan_to_num(sxx), times                     # flat (all-zero) bands -> 0


# ---------------------------------------------------------------- whole hospital
def spectrogram_path(site):
    return config.SPECTROGRAM_DIR / f"{site}.npy"


def load_site(site):
    """segments.csv table + all spectrograms of one hospital (from step 0)."""
    table = pd.read_csv(config.DATASET_DIRS[site] / "segments.csv")
    table["row"] = np.arange(len(table))  # row in the spectrogram array
    spectrograms = np.load(spectrogram_path(site))  # (N, 200, 116) float16, ~8 GB per site
    return table, spectrograms


def drop_powerline(table):
    """Remove class 0 (50 Hz in Europe vs 60 Hz in the USA) and renumber 1..3 -> 0..2."""
    table = table[table["category_id"] != 0].copy()
    table["category_id"] -= 1
    return table


def split_validation_patients(table, seed):
    """Hold out whole *training patients* (~15 % of segments) to choose the best epoch.

    Patients are added in random order until the target is reached; a patient
    bigger than twice the target is skipped so validation never eats the
    training set.
    """
    sizes = table["patient_id"].value_counts()
    target = config.VALIDATION_FRACTION * len(table)
    rng = np.random.default_rng(seed)
    val_patients, n_val = [], 0
    for patient in rng.permutation(np.sort(sizes.index)):
        if n_val >= target:
            break
        if sizes[patient] <= 2 * target - n_val:
            val_patients.append(patient)
            n_val += sizes[patient]
    is_val = table["patient_id"].isin(val_patients)
    return table[~is_val], table[is_val]


def make_splits(experiment, seed):
    """Return (train, validation, test) tables and the spectrogram arrays they index into."""
    site = experiment["site"]
    table, spectrograms = load_site(site)

    if experiment["kind"] == "cross_reviewer":
        is_test = table["reviewer_id"] == experiment["test_reviewer"]
        train, test = table[~is_test], table[is_test]
        test_spectrograms = spectrograms
        class_names = config.CLASS_NAMES
    else:  # cross_institution
        train = drop_powerline(table)
        test_table, test_spectrograms = load_site(experiment["test_site"])
        test = drop_powerline(test_table)
        class_names = config.CLASS_NAMES_NO_POWERLINE

    train, val = split_validation_patients(train, seed)
    return {"train": (train, spectrograms), "val": (val, spectrograms),
            "test": (test, test_spectrograms), "class_names": class_names}
