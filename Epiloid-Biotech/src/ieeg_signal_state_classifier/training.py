"""Train one model on one experiment: pick the epoch on validation, score the test set once."""
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn

import config
from metrics import compute_metrics, format_metrics


def batches(split, batch_size, shuffle):
    """Yield (spectrograms, labels) tensors from a (table, spectrogram array) pair."""
    table, spectrograms = split
    rows, labels = table["row"].values, table["category_id"].values
    order = np.random.permutation(len(rows)) if shuffle else np.arange(len(rows))
    for start in range(0, len(order), batch_size):
        idx = np.sort(order[start:start + batch_size])  # sorted reads are faster
        x = torch.from_numpy(spectrograms[rows[idx]]).float().unsqueeze(1)  # (B, 1, F, T)
        yield x.to(config.DEVICE, non_blocking=True), torch.from_numpy(labels[idx]).to(config.DEVICE)


def predict(model, split, loss_fn):
    """Average loss, true labels and logits over a whole split."""
    model.eval()
    losses, targets, logits = [], [], []
    with torch.no_grad():
        for x, t in batches(split, 512, shuffle=False):
            y = model(x)
            losses.append(loss_fn(y, t).item() * len(t))
            targets.append(t.cpu().numpy())
            logits.append(y.float().cpu().numpy())
    targets = np.concatenate(targets)
    return sum(losses) / len(targets), targets, np.concatenate(logits)


def train_one_run(model, splits, lr, out_dir, log, save_checkpoint=False):
    """Train for EPOCHS, keep the epoch with the lowest *validation* loss,
    then evaluate the test set exactly once with those weights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = splits["class_names"]
    model.to(config.DEVICE)

    # Class-weighted loss: rare classes count as much as common ones
    counts = np.bincount(splits["train"][0]["category_id"], minlength=len(class_names))
    weights = torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(config.DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)

    log(f"train={len(splits['train'][0]):,}  val={len(splits['val'][0]):,} "
        f"(patients {sorted(splits['val'][0]['patient_id'].unique().tolist())})  test={len(splits['test'][0]):,}")

    history = {"train_loss": [], "val_loss": []}
    best = {"val_loss": np.inf}
    for epoch in range(1, config.EPOCHS + 1):
        start = time.time()
        model.train()
        losses = []
        for x, t in batches(splits["train"], config.BATCH_SIZE, shuffle=True):
            optimizer.zero_grad()
            loss = loss_fn(model(x), t)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_loss, _, _ = predict(model, splits["val"], loss_fn)
        history["train_loss"].append(float(np.mean(losses)))
        history["val_loss"].append(val_loss)

        mark = ""
        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            mark = "  <- best so far"
        log(f"  epoch {epoch:2d}  train loss {history['train_loss'][-1]:.3f}  "
            f"val loss {val_loss:.3f}  ({time.time() - start:.0f}s){mark}")

    # Test set: used once, with the epoch chosen on validation data
    model.load_state_dict(best["state"])
    _, targets, logits = predict(model, splits["test"], loss_fn)
    test = compute_metrics(targets, logits)
    log(f"  TEST (epoch {best['epoch']} chosen on validation): " + format_metrics(test, class_names))

    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"class_names": class_names, "best_epoch": best["epoch"],
                   "history": history, "test": test}, f, indent=2)
    if save_checkpoint:
        torch.save(best["state"], out_dir / "best_model.pt")
    return test
