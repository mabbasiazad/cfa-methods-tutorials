# iEEG signal state classifier

This folder trains a small deep-learning model that looks at a **3-second piece of intracranial EEG (iEEG)** and says which of four kinds of signal it is:

| Class | What it is |
|---|---|
| **physiological** | healthy, normal brain activity |
| **pathological** | epileptic activity: interictal spikes, HFOs riding on spikes |
| **artifact** | noise from movement, muscles, eyes, or bad contacts |
| **powerline** | 50 Hz (Europe) or 60 Hz (USA) electrical interference |

Why it matters: surgeons planning epilepsy surgery read hours of iEEG to find the seizure onset zone. A model that flags the pathological parts and filters out the artifacts saves that reading time.

The slides that go with this code are in [docs/OBI-Presentation-IEEG.pdf](docs/OBI-Presentation-IEEG.pdf).

---

## The idea in one picture

```
3 s raw signal ──STFT──► spectrogram ──► CNN ──► Transformer ──► CLS token ──► class probabilities
  (15000 samples)       (200 freq × 116 time)   (one token per      (attends to the
                                                 time step)          whole segment)
```

1. **Spectrogram (STFT).** Spikes, HFOs and noise are easier to tell apart in the time–frequency domain (slide 3).
2. **CNN.** One convolution covers all 200 frequency bins and 3 time steps. It turns each moment of the recording into a vector, called a token.
3. **Transformer.** A learnable **CLS token** looks at all the time tokens and collects what it needs. The CLS output goes to a linear classifier (slide 6).
4. **Attention map.** How much the CLS token "looks at" each moment shows where in the signal the decision comes from (slides 8–9).

---

## Data

This code uses the **Multicenter iEEG dataset** (Nejedly et al., *Scientific Data* 2020, <https://doi.org/10.1038/s41597-020-0532-5>). It comes from two hospitals:

| | St. Anne's (FNUSA), Czechia | Mayo Clinic, USA |
|---|---|---|
| physiological | 94,560 | 56,730 |
| pathological | 52,470 | 15,227 |
| artifact | 32,599 | 41,303 |
| powerline | 13,489 (50 Hz) | 41,922 (60 Hz) |
| **total** | **193,118** | **155,182** |
| patients / reviewers | 14 / 3 | 24 / 3 |

Download both archives (the download link is in the paper) and unpack them so you have:

```
Epiloid-Biotech/data/DATASET_FNUSA/segments.csv  + y000000.mat ...
Epiloid-Biotech/data/DATASET_MAYO/segments.csv   + x000000.mat ...
```

The data is somewhere else? Run `export IEEG_DATA_DIR=/your/folder` first.

---

## How to run it

Run from this folder with the project's Python environment (see `Epiloid-Biotech/requirements.txt`). A GPU is strongly recommended.

```bash
cd Epiloid-Biotech/src/ieeg_signal_state_classifier
source ../../.venv/bin/activate

python 0_precompute_spectrograms.py   # ~3 min, once. Writes data/spectrograms/ (~16 GB)
python 1_run_experiments.py --quick   # 10 s smoke test: is everything wired up?
python 1_run_experiments.py           # all experiments (see "Running faster" below)
python 2_summarize_results.py         # table + figure: our model vs the paper
python 3_visualize_attention.py       # attention-map examples
```

**Running faster.** Step 1 trains 48 models (8 experiments × 2 models × 3 seeds), about 2.5 hours in total on one A100 when the three seeds run side by side:

```bash
for s in 0 1 2; do python 1_run_experiments.py --seed $s & done; wait
```

You can also run just one piece, for example:

```bash
python 1_run_experiments.py --experiment reviewer_fnusa_test_r1 --model cnn_transformer --seed 0
```

---

## What the experiments are (same as the paper)

We repeat the two evaluations from the dataset paper exactly, so the numbers can be compared directly.

**Table 2 – cross-reviewer (4 classes).** Every segment was labelled by one of three experts. We train on the labels of two of them and test on the third, who was never seen in training. This is done for each reviewer (1, 2, 3) and each hospital, so 6 experiments.

**Table 3 – cross-institution (3 classes).** We train on one hospital and test on the other: FNUSA → Mayo and Mayo → FNUSA. The power-line class is removed because it is 50 Hz in Europe and 60 Hz in the USA, so it cannot transfer between hospitals.

**Two models, same pipeline.**

| Model | File | Notes |
|---|---|---|
| CNN-Transformer (**ours**) | [cnn_transformer.py](cnn_transformer.py) | 1 transformer layer, 128-dim tokens, 4 heads |
| CNN-GRU (**the paper's model**) | [cnn_gru_baseline.py](cnn_gru_baseline.py) | copied from the [paper's code](https://github.com/xnejed07/NoiseDetectionCNN-GRU) |

Both models see the same data splits, epochs, loss and model-selection rule. The only other difference is the learning rate: each model keeps its original one (1e-4 for ours, 1e-3 for the paper's).

### How we keep the numbers honest

- **The test set is only used once.** Each run trains for 10 epochs. After every epoch we check the loss on a **validation set**: whole *training* patients that are held out (about 15–30% of the training segments). The epoch with the lowest validation loss is kept, and only that model is scored on the test set.
- **One fixed set of hyperparameters** ([config.py](config.py)) for every experiment. Nothing was tuned by looking at test results.
- **3 random seeds** per experiment. We report mean ± standard deviation, so you can see how much is just luck.
- The paper's own code printed test scores after every epoch, so its reported numbers may be a little optimistic. That is why the paper's model is re-run here under the same rules.

---

## Results

Test-set scores, **mean ± std over 3 seeds**. AUROC and AUPRC are averaged over classes, as in the paper. The full table, with Cohen's kappa, is in [results/summary.md](results/summary.md).

![Comparison with the paper](results/comparison.png)

**Cross-reviewer (Table 2, 4 classes)**

| Train → Test | Paper | Paper's CNN-GRU, re-run | **Ours: CNN-Transformer** |
|---|---|---|---|
| FNUSA: reviewers 2+3 → 1 | 0.94 / 0.86 | 0.940 / 0.848 | **0.948 / 0.870** |
| FNUSA: reviewers 1+3 → 2 | 0.87 / 0.72 | 0.862 / 0.715 | **0.874 / 0.735** |
| FNUSA: reviewers 1+2 → 3 | 0.91 / 0.83 | 0.914 / 0.831 | **0.930 / 0.852** |
| Mayo: reviewers 2+3 → 1 | 0.97 / 0.92 | 0.965 / 0.905 | 0.963 / 0.896 |
| Mayo: reviewers 1+3 → 2 | 0.99 / 0.97 | 0.982 / 0.910 | 0.987 / 0.917 |
| Mayo: reviewers 1+2 → 3 | 0.95 / 0.91 | 0.934 / 0.854 | 0.933 / 0.855 |

**Cross-institution (Table 3, 3 classes)**

| Train → Test | Paper | Paper's CNN-GRU, re-run | **Ours: CNN-Transformer** |
|---|---|---|---|
| FNUSA → Mayo | 0.80 / 0.71 | 0.775 / 0.650 | **0.799 / 0.700** |
| Mayo → FNUSA | 0.84 / 0.74 | 0.840 / 0.719 | **0.861 / 0.757** |

(each cell: AUROC / AUPRC)

**What this tells us**

- **The comparison is fair.** Re-run under our rules, the paper's CNN-GRU gets close to its published numbers, especially at FNUSA. The cases where it falls short (Mayo reviewer 2 AUPRC, FNUSA → Mayo) suggest the published numbers were a bit optimistic.
- **Ours is better in 5 of the 8 experiments.** It wins at all three FNUSA reviewers and in both cross-institution directions, by about +0.01–0.02 AUROC and +0.02–0.05 AUPRC. The biggest gain is **Mayo → FNUSA (AUPRC 0.757 vs 0.719)**.
- **At Mayo cross-reviewer, the two models are tied.** The differences there are smaller than the spread between seeds.
- **Moving to a new hospital is still the hard part.** Both models drop from about 0.94 to about 0.83 AUROC when tested at a different hospital.
- **The attention maps** ([results/attention_maps/](results/attention_maps/)) show that for pathological segments, attention peaks on the epileptic spikes (for example `pathological_correct_y158453.png`).

> Note: earlier versions of these numbers (slide 7: 0.96 / 0.90 and 0.86 / 0.77) came from choosing the best epoch by looking at the test set. The numbers above do not, so they are a little lower and more trustworthy.

---

## Files

```
ieeg_signal_state_classifier/
├── README.md                     ← you are here
├── docs/OBI-Presentation-IEEG.pdf
│
├── 0_precompute_spectrograms.py  step 0: raw .mat → spectrogram arrays (once)
├── 1_run_experiments.py          step 1: train + test every experiment / model / seed
├── 2_summarize_results.py        step 2: comparison table + figure vs. the paper
├── 3_visualize_attention.py      step 3: where does the model look?
│
├── config.py                     all settings: paths, STFT, experiments, hyperparameters
├── ieeg_dataset.py               load segments, compute STFT, make train/val/test splits
├── cnn_transformer.py            our model
├── cnn_gru_baseline.py           the paper's model
├── training.py                   training loop (pick epoch on validation, test once)
├── metrics.py                    kappa, F1, AUROC, AUPRC
├── plotting.py                   figures
│
└── results/
    ├── summary.md                ← start here: the comparison table
    ├── summary.csv
    ├── comparison.png
    ├── attention_maps/           9 example figures
    └── runs/<experiment>/<model>/seed<k>/
        ├── metrics.json          test scores, confusion matrix, loss per epoch
        ├── train.log
        └── best_model.pt         (our model, seed 0 only)
```

**Where to start reading the code:** [config.py](config.py), then [ieeg_dataset.py](ieeg_dataset.py) for how a signal becomes model input, then [cnn_transformer.py](cnn_transformer.py) for the model, then [training.py](training.py).

## Reading the metrics

- **AUROC**: how well the model ranks one class above the others. 0.5 = random, 1 = perfect. Computed per class, then averaged (as in the paper).
- **AUPRC**: like AUROC, but harsher on rare classes. Random = how common the class is; the "chance" column in `train.log` shows it.
- **Cohen's kappa**: agreement between the model and the expert, corrected for chance. 0 = chance, 1 = perfect. Above 0.6 is usually called "substantial".
