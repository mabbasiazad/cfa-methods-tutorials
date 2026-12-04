"""Step 0 - Turn every raw segment into a spectrogram once and save it.

Reads   data/DATASET_FNUSA/*.mat and data/DATASET_MAYO/*.mat
Writes  data/spectrograms/fnusa.npy and mayo.npy   (N, 200, 116) float16, ~16 GB total

Training then reads these arrays instead of re-computing the STFT every epoch.

    python 0_precompute_spectrograms.py        # ~2-5 min with many CPU cores
"""
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from tqdm import tqdm

import config
from ieeg_dataset import compute_stft, load_raw_segment, spectrogram_path


def one_segment(args):
    site, segment_id = args
    return compute_stft(load_raw_segment(site, segment_id))[0].astype(np.float16)


if __name__ == "__main__":
    config.SPECTROGRAM_DIR.mkdir(parents=True, exist_ok=True)
    for site in ("fnusa", "mayo"):
        path = spectrogram_path(site)
        if path.exists():
            print(f"{path} already exists, skipping")
            continue
        ids = pd.read_csv(config.DATASET_DIRS[site] / "segments.csv")["segment_id"]
        out = np.lib.format.open_memmap(path.with_suffix(".tmp.npy"), mode="w+", dtype=np.float16,
                                        shape=(len(ids), config.N_FREQ, config.N_TIME))
        with Pool(os.cpu_count()) as pool:
            jobs = pool.imap(one_segment, [(site, s) for s in ids], chunksize=256)
            for i, sxx in enumerate(tqdm(jobs, total=len(ids), desc=site)):
                out[i] = sxx
        out.flush()
        del out
        path.with_suffix(".tmp.npy").rename(path)  # only "done" once fully written
        print(f"saved {path}")
