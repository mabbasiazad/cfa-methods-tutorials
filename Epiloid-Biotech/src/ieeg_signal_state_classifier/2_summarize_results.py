"""Step 2 - Compare our model with the paper (needs step 1).

Writes
    results/summary.md       table: paper vs CNN-GRU (re-run) vs CNN-Transformer (ours)
    results/summary.csv      same numbers, machine readable
    results/comparison.png   the same comparison as a figure

    python 2_summarize_results.py
"""
import json

import numpy as np
import pandas as pd

import config
from plotting import plot_comparison

MODEL_LABELS = {"cnn_gru_paper": "CNN-GRU (paper model, re-run)", "cnn_transformer": "CNN-Transformer (ours)"}

rows = []
for experiment in config.EXPERIMENTS:
    for model in config.MODELS:
        for seed in config.SEEDS:
            path = config.RESULTS_DIR / "runs" / experiment["name"] / model / f"seed{seed}" / "metrics.json"
            if not path.exists():
                print(f"missing: {path}")
                continue
            test = json.loads(path.read_text())["test"]
            rows.append({"experiment": experiment["name"], "model": model, "seed": seed,
                         "auroc": test["auroc_mean"], "auprc": test["auprc_mean"], "kappa": test["kappa"]})
runs = pd.DataFrame(rows)
summary = (runs.groupby(["experiment", "model"])[["auroc", "auprc", "kappa"]]
           .agg(["mean", "std"]).reset_index())
summary.columns = ["_".join(c).strip("_") for c in summary.columns]
summary.to_csv(config.RESULTS_DIR / "summary.csv", index=False, float_format="%.4f")


def describe(e):
    if e["kind"] == "cross_reviewer":
        others = [r for r in (1, 2, 3) if r != e["test_reviewer"]]
        return (f"{config.SITE_LABELS[e['site']]}: reviewers {others[0]}+{others[1]} "
                f"-> reviewer {e['test_reviewer']}")
    return f"{config.SITE_LABELS[e['site']]} -> {config.SITE_LABELS[e['test_site']]}"


def cell(experiment, model, metric):
    r = summary[(summary.experiment == experiment) & (summary.model == model)]
    if r.empty:
        return "-"
    return f"{r[metric + '_mean'].iloc[0]:.3f} ± {r[metric + '_std'].iloc[0]:.3f}"


lines = ["# Results vs. Nejedly et al. 2020", "",
         f"Test-set scores, mean ± std over {len(config.SEEDS)} seeds. AUROC / AUPRC = mean over classes "
         "(as in the paper). The epoch was chosen on held-out *training* patients; the test set was used once.", ""]
for kind, title in [("cross_reviewer", "Table 2 - cross-reviewer (4 classes)"),
                    ("cross_institution", "Table 3 - cross-institution (3 classes, power line removed)")]:
    lines += [f"## {title}", "",
              "| Train -> Test | Paper AUROC | Paper AUPRC | " + " | ".join(
                  f"{MODEL_LABELS[m]} {k}" for m in config.MODELS for k in ("AUROC", "AUPRC", "kappa")) + " |",
              "|---" * (3 + 3 * len(config.MODELS)) + "|"]
    for e in [e for e in config.EXPERIMENTS if e["kind"] == kind]:
        paper = config.PAPER_RESULTS[e["name"]]
        lines.append(f"| {describe(e)} | {paper[0]:.2f} | {paper[1]:.2f} | " + " | ".join(
            cell(e["name"], m, k) for m in config.MODELS for k in ("auroc", "auprc", "kappa")) + " |")
    lines.append("")

# Averages over the experiments of each table, like the paper's "AVG" row
lines += ["## Averages", "", "| | Paper AUROC | Paper AUPRC | " +
          " | ".join(f"{MODEL_LABELS[m]} AUROC | {MODEL_LABELS[m]} AUPRC" for m in config.MODELS) + " |",
          "|---" * (3 + 2 * len(config.MODELS)) + "|"]
for kind, label in [("cross_reviewer", "Cross-reviewer, both sites"), ("cross_institution", "Cross-institution")]:
    names = [e["name"] for e in config.EXPERIMENTS if e["kind"] == kind]
    paper = np.mean([config.PAPER_RESULTS[n] for n in names], axis=0)
    ours = [runs[(runs.experiment.isin(names)) & (runs.model == m)][["auroc", "auprc"]].mean() for m in config.MODELS]
    lines.append(f"| {label} | {paper[0]:.2f} | {paper[1]:.2f} | " +
                 " | ".join(f"{o.auroc:.3f} | {o.auprc:.3f}" for o in ours) + " |")

(config.RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

plot_comparison(summary, [(e["name"], describe(e)) for e in config.EXPERIMENTS], config.PAPER_RESULTS,
                MODEL_LABELS, config.RESULTS_DIR / "comparison.png")
print(f"\nsaved {config.RESULTS_DIR / 'summary.md'} and comparison.png")
