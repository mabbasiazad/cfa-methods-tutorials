"""Classification metrics: Cohen's kappa, F1, AUROC, AUPRC (per class + mean).

(Named metrics.py, not statistics.py, so it does not hide Python's built-in
`statistics` module.)
"""
import numpy as np
from scipy.special import softmax
from sklearn.metrics import (average_precision_score, cohen_kappa_score,
                             confusion_matrix, f1_score, roc_auc_score)


def compute_metrics(targets, logits):
    """targets: (N,) int class ids; logits: (N, C) raw model outputs."""
    num_classes = logits.shape[1]
    probs = softmax(logits, axis=1)
    preds = probs.argmax(axis=1)
    onehot = np.eye(num_classes)[targets]

    auroc = roc_auc_score(onehot, probs, average=None)
    auprc = average_precision_score(onehot, probs, average=None)
    return {
        "kappa": float(cohen_kappa_score(targets, preds)),
        "auroc_mean": float(auroc.mean()),
        "auprc_mean": float(auprc.mean()),
        "auroc_per_class": auroc.tolist(),
        "auprc_per_class": auprc.tolist(),
        # AUPRC of a random guess = how common each class is
        "auprc_chance": (np.bincount(targets, minlength=num_classes) / len(targets)).tolist(),
        "f1_per_class": f1_score(targets, preds, average=None, labels=range(num_classes)).tolist(),
        "confusion_matrix": confusion_matrix(targets, preds, labels=range(num_classes)).tolist(),
    }


def format_metrics(m, class_names):
    """Readable multi-line summary for the log."""
    lines = [f"kappa={m['kappa']:.3f}  mean AUROC={m['auroc_mean']:.3f}  mean AUPRC={m['auprc_mean']:.3f}",
             f"{'class':<15}{'AUROC':>7}{'AUPRC':>7}{'chance':>8}{'F1':>7}"]
    for i, name in enumerate(class_names):
        lines.append(f"{name:<15}{m['auroc_per_class'][i]:>7.3f}{m['auprc_per_class'][i]:>7.3f}"
                     f"{m['auprc_chance'][i]:>8.3f}{m['f1_per_class'][i]:>7.3f}")
    lines.append("confusion matrix (rows = true, cols = predicted):")
    lines += ["  " + " ".join(f"{v:>7d}" for v in row) for row in m["confusion_matrix"]]
    return "\n".join(lines)
