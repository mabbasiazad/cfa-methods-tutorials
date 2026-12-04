"""Step 3 - Where does the model look? (needs step 1)

Uses our model from the FNUSA "reviewers 2+3 -> reviewer 1" experiment (seed 0).
For artifact, pathological and physiological test segments, plots the raw
signal with the CLS-token attention underneath: 2 correct + 1 misclassified
example per class.

    python 3_visualize_attention.py
"""
import torch

import config
from cnn_transformer import CNNTransformer
from ieeg_dataset import compute_stft, load_raw_segment, load_site
from plotting import plot_attention

N_CORRECT = 2                # correctly classified examples per class
N_INCORRECT = 1              # misclassified examples per class
CLASSES_TO_SHOW = [1, 2, 3]  # artifact, pathological, physiological (power line is trivial)
SITE, TEST_REVIEWER = "fnusa", 1

checkpoint = (config.RESULTS_DIR / "runs" / f"reviewer_{SITE}_test_r{TEST_REVIEWER}"
              / "cnn_transformer" / "seed0" / "best_model.pt")
out_dir = config.RESULTS_DIR / "attention_maps"
out_dir.mkdir(parents=True, exist_ok=True)

# Same architecture as in step 1
model = CNNTransformer(num_classes=4, embed_dim=128, nhead=4, num_layers=1, mlp_dim=512, dropout=0.5)
model.load_state_dict(torch.load(checkpoint, map_location=config.DEVICE))
model.to(config.DEVICE).eval()

table, _ = load_site(SITE)
test = table[table["reviewer_id"] == TEST_REVIEWER]

for class_id in CLASSES_TO_SHOW:
    true_name = config.CLASS_NAMES[class_id]
    candidates = test[test["category_id"] == class_id].sample(n=300, random_state=42)
    wanted = {True: N_CORRECT, False: N_INCORRECT}
    n_saved = {True: 0, False: 0}

    for segment_id in candidates["segment_id"]:
        raw = load_raw_segment(SITE, segment_id)
        sxx, window_times = compute_stft(raw)
        x = torch.tensor(sxx[None, None], dtype=torch.float32, device=config.DEVICE)
        with torch.no_grad():
            pred_id = model(x).argmax(dim=1).item()
        correct = pred_id == class_id
        if n_saved[correct] >= wanted[correct]:
            continue
        n_saved[correct] += 1

        attention = model.cls_attention(x)[0].cpu().numpy()
        pred_name = config.CLASS_NAMES[pred_id]
        tag = "correct" if correct else f"WRONG_predicted_{pred_name}"
        save_path = out_dir / f"{true_name}_{tag}_{segment_id}.png"
        plot_attention(raw, config.FS, window_times, attention,
                       f"Segment {segment_id}: true = {true_name}, predicted = {pred_name}", save_path)
        print(f"saved {save_path.name}   (peak attention at {window_times[attention.argmax()]:.2f} s)")
        if n_saved == wanted:
            break
