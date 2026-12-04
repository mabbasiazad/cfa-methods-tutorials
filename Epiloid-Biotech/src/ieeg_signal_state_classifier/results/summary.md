# Results vs. Nejedly et al. 2020

Test-set scores, mean ± std over 3 seeds. AUROC / AUPRC = mean over classes (as in the paper). The epoch was chosen on held-out *training* patients; the test set was used once.

## Table 2 - cross-reviewer (4 classes)

| Train -> Test | Paper AUROC | Paper AUPRC | CNN-Transformer (ours) AUROC | CNN-Transformer (ours) AUPRC | CNN-Transformer (ours) kappa | CNN-GRU (paper model, re-run) AUROC | CNN-GRU (paper model, re-run) AUPRC | CNN-GRU (paper model, re-run) kappa |
|---|---|---|---|---|---|---|---|---|
| FNUSA: reviewers 2+3 -> reviewer 1 | 0.94 | 0.86 | 0.948 ± 0.006 | 0.870 ± 0.008 | 0.673 ± 0.031 | 0.940 ± 0.006 | 0.848 ± 0.010 | 0.599 ± 0.028 |
| FNUSA: reviewers 1+3 -> reviewer 2 | 0.87 | 0.72 | 0.874 ± 0.005 | 0.735 ± 0.011 | 0.508 ± 0.012 | 0.862 ± 0.004 | 0.715 ± 0.004 | 0.483 ± 0.006 |
| FNUSA: reviewers 1+2 -> reviewer 3 | 0.91 | 0.83 | 0.930 ± 0.014 | 0.852 ± 0.027 | 0.662 ± 0.036 | 0.914 ± 0.011 | 0.831 ± 0.015 | 0.600 ± 0.037 |
| Mayo: reviewers 2+3 -> reviewer 1 | 0.97 | 0.92 | 0.963 ± 0.016 | 0.896 ± 0.037 | 0.724 ± 0.056 | 0.965 ± 0.011 | 0.905 ± 0.015 | 0.700 ± 0.078 |
| Mayo: reviewers 1+3 -> reviewer 2 | 0.99 | 0.97 | 0.987 ± 0.010 | 0.917 ± 0.047 | 0.824 ± 0.083 | 0.982 ± 0.014 | 0.910 ± 0.048 | 0.730 ± 0.152 |
| Mayo: reviewers 1+2 -> reviewer 3 | 0.95 | 0.91 | 0.933 ± 0.009 | 0.855 ± 0.029 | 0.681 ± 0.050 | 0.934 ± 0.012 | 0.854 ± 0.034 | 0.691 ± 0.045 |

## Table 3 - cross-institution (3 classes, power line removed)

| Train -> Test | Paper AUROC | Paper AUPRC | CNN-Transformer (ours) AUROC | CNN-Transformer (ours) AUPRC | CNN-Transformer (ours) kappa | CNN-GRU (paper model, re-run) AUROC | CNN-GRU (paper model, re-run) AUPRC | CNN-GRU (paper model, re-run) kappa |
|---|---|---|---|---|---|---|---|---|
| FNUSA -> Mayo | 0.80 | 0.71 | 0.799 ± 0.016 | 0.700 ± 0.014 | 0.338 ± 0.061 | 0.775 ± 0.023 | 0.650 ± 0.039 | 0.339 ± 0.063 |
| Mayo -> FNUSA | 0.84 | 0.74 | 0.861 ± 0.009 | 0.757 ± 0.011 | 0.449 ± 0.053 | 0.840 ± 0.002 | 0.719 ± 0.004 | 0.388 ± 0.025 |

## Averages

| | Paper AUROC | Paper AUPRC | CNN-Transformer (ours) AUROC | CNN-Transformer (ours) AUPRC | CNN-GRU (paper model, re-run) AUROC | CNN-GRU (paper model, re-run) AUPRC |
|---|---|---|---|---|---|---|
| Cross-reviewer, both sites | 0.94 | 0.87 | 0.939 | 0.854 | 0.933 | 0.844 |
| Cross-institution | 0.82 | 0.72 | 0.830 | 0.729 | 0.808 | 0.685 |
