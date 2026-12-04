"""Figures: comparison with the paper and attention maps (one shared, quiet style)."""
import matplotlib
matplotlib.use("Agg")  # write PNG files, no window needed
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
TRAIN_COLOR = "#257de0"  # blue
TEST_COLOR = "#f47230"   # orange
ATTENTION_CMAP = LinearSegmentedColormap.from_list(
    "attention_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_MUTED)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def plot_comparison(summary, experiments, paper_results, model_labels, save_path):
    """Dot plot per experiment: paper value vs each re-trained model (mean +/- std over seeds)."""
    colors = {"cnn_gru_paper": TEST_COLOR, "cnn_transformer": TRAIN_COLOR}  # orange, blue
    names = [name for name, _ in experiments][::-1]   # first experiment on top
    labels = [label for _, label in experiments][::-1]
    y = list(range(len(names)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.5 * len(names) + 1.8), sharey=True, facecolor=SURFACE)

    for ax, metric, col in zip(axes, ["auroc", "auprc"], [0, 1]):
        ax.scatter([paper_results[n][col] for n in names], y, marker="D", s=40, facecolor=SURFACE,
                   edgecolor=INK_SECONDARY, linewidth=1.5, label="Paper (Nejedly et al. 2020)", zorder=3)
        for k, (model, label) in enumerate(model_labels.items()):
            rows = summary[summary.model == model].set_index("experiment").reindex(names)
            offset = 0.18 if k == 0 else -0.18  # small vertical nudge so dots do not overlap
            ax.errorbar(rows[metric + "_mean"], [v + offset for v in y], xerr=rows[metric + "_std"],
                        fmt="o", ms=7, color=colors[model], mec=SURFACE, mew=1.5, elinewidth=2,
                        capsize=0, label=label, zorder=4)
        ax.set_title(f"Mean {metric.upper()} on the test set", color=INK)
        ax.set_xlabel(metric.upper(), color=INK_SECONDARY)
        _style(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, color=INK_SECONDARY)
    # dashed line separates Table 2 (cross-reviewer) from Table 3 (cross-institution)
    n_inst = sum(n.startswith("institution") for n in names)
    for ax in axes:
        ax.axhline(n_inst - 0.5, color=INK_MUTED, lw=1, ls="--")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False,
               labelcolor=INK_SECONDARY, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(save_path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def plot_attention(raw, fs, window_times, attention, title, save_path):
    """Raw trace on top, CLS attention per STFT window underneath."""
    fig, (ax_wave, ax_attn) = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                                           gridspec_kw={"height_ratios": [3, 1]}, facecolor=SURFACE)
    time = [i / fs for i in range(len(raw))]
    ax_wave.plot(time, raw, color=INK, lw=0.6)
    ax_wave.set_ylabel("Amplitude", color=INK_SECONDARY)
    ax_wave.set_title(title, color=INK, fontsize=11)

    dt = window_times[1] - window_times[0]
    extent = [window_times[0] - dt / 2, window_times[-1] + dt / 2, 0, 1]
    im = ax_attn.imshow(attention[None, :], aspect="auto", cmap=ATTENTION_CMAP, extent=extent)
    ax_attn.set_yticks([])
    ax_attn.set_xlabel("Time (s)", color=INK_SECONDARY)
    ax_attn.set_ylabel("CLS\nattention", color=INK_SECONDARY, fontsize=9)

    for ax in (ax_wave, ax_attn):
        _style(ax)
    ax_attn.grid(False)
    cbar = fig.colorbar(im, ax=[ax_wave, ax_attn], pad=0.02, fraction=0.05)
    cbar.set_label("Attention weight", color=INK_SECONDARY)
    cbar.ax.tick_params(colors=INK_MUTED)
    fig.savefig(save_path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
