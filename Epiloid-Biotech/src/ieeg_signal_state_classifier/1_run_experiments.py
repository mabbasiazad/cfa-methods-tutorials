"""Step 1 - Run the paper's evaluations for both models.

For every experiment in config.EXPERIMENTS (paper Tables 2 and 3), every model
in config.MODELS and every seed, train and save
    results/runs/<experiment>/<model>/seed<k>/metrics.json   (+ train.log)

    python 1_run_experiments.py                    # everything (48 runs)
    python 1_run_experiments.py --seed 0           # one seed (run 3 of these in parallel)
    python 1_run_experiments.py --model cnn_transformer --experiment reviewer_fnusa_test_r1
    python 1_run_experiments.py --quick            # smoke test: 1 tiny run, results/quick_check/
"""
import argparse

import config
from cnn_gru_baseline import CNNGRU
from cnn_transformer import CNNTransformer
from ieeg_dataset import make_splits
from training import train_one_run


def build_model(name, num_classes):
    if name == "cnn_transformer":
        return CNNTransformer(num_classes, embed_dim=128, nhead=4, num_layers=1, mlp_dim=512, dropout=0.5)
    return CNNGRU(num_classes)


parser = argparse.ArgumentParser()
parser.add_argument("--experiment", choices=[e["name"] for e in config.EXPERIMENTS])
parser.add_argument("--model", choices=list(config.MODELS))
parser.add_argument("--seed", type=int, choices=config.SEEDS)
parser.add_argument("--quick", action="store_true")
args = parser.parse_args()

experiments = [e for e in config.EXPERIMENTS if args.experiment in (None, e["name"])]
models = [m for m in config.MODELS if args.model in (None, m)]
seeds = [s for s in config.SEEDS if args.seed in (None, s)]
results_dir = config.RESULTS_DIR / "runs"
if args.quick:
    experiments, models, seeds = experiments[:1], models[:1], seeds[:1]
    config.EPOCHS, results_dir = 1, config.RESULTS_DIR / "quick_check"

for experiment in experiments:
    for seed in seeds:
        splits = make_splits(experiment, seed)  # same splits for every model
        if args.quick:
            for key in ("train", "val", "test"):
                table, arr = splits[key]
                splits[key] = (table.iloc[::50], arr)
        for model_name in models:
            out_dir = results_dir / experiment["name"] / model_name / f"seed{seed}"
            out_dir.mkdir(parents=True, exist_ok=True)
            log_file = open(out_dir / "train.log", "w")

            def log(text):
                print(text, flush=True)
                log_file.write(text + "\n")

            log(f"=== {experiment['name']} | {model_name} | seed {seed} | device {config.DEVICE}")
            config.set_seed(seed)
            model = build_model(model_name, len(splits["class_names"]))
            train_one_run(model, splits, config.MODELS[model_name]["lr"], out_dir, log,
                          # keep weights of our seed-0 models (used by step 3)
                          save_checkpoint=(model_name == "cnn_transformer" and seed == 0))
            log_file.close()
