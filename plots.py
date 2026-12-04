import json
import numpy as np
import matplotlib
matplotlib.use('Agg') # no screen on sherlock; only write files
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from metrics import per_class_scores, macro_f1

# figures for the report; every function writes one png

BACKGROUND_COLOR = (0.92, 0.92, 0.92)
NODATA_COLOR = (0.0, 0.0, 0.0)

def tidy(ax):
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)

def read_history(run_dir):
    history = []
    for line in (run_dir / 'history.jsonl').read_text().splitlines():
        history.append(json.loads(line))
    return history

def best_epoch_index(history):
    best = None # index of the epoch with the best dev score, the same one train.py saved as best.npz
    for e in range(len(history)):
        score = history[e]['dev_score']
        if np.isnan(score):
            continue
        if best is None or score > history[best]['dev_score']:
            best = e
    return best

def plot_history(run_dir, title):
    # curves.png: train and dev loss, and the dev score that picks the best epoch, with the best epoch marked
    # dev_f1_per_class.png: dev F1 of every class over the epochs
    history = read_history(run_dir)
    epochs = [record['epoch'] for record in history]
    best = best_epoch_index(history)
    score_name = history[0]['dev_score_name']

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    axes[0].plot(epochs, [record['train_loss'] for record in history], color='0.2', label='train')
    axes[0].plot(epochs, [record['dev_loss'] for record in history], color='0.6', label='dev')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss (cross-entropy + Dice)')
    axes[0].set_title(f"{title}: loss", loc='left', fontsize=10)
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, [record['dev_score'] for record in history], color='0.2')
    if best is not None:
        axes[1].axvline(epochs[best], color='0.6', ls='--', lw=1)
        axes[1].annotate(f"best: epoch {epochs[best]}, {history[best]['dev_score']:.3f}", (epochs[best], history[best]['dev_score']),
                         textcoords='offset points', xytext=(6, -14), fontsize=9)
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel(f"dev {score_name}")
    axes[1].set_title(f"{title}: dev {score_name} (used to pick the best epoch)", loc='left', fontsize=10)
    for ax in axes:
        tidy(ax)
    fig.savefig(run_dir / 'curves.png', dpi=150)
    plt.close(fig)

    class_names = list(history[0]['dev_f1'])
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    colors = plt.get_cmap('tab10')
    for c in range(len(class_names)):
        ax.plot(epochs, [record['dev_f1'][class_names[c]] for record in history], color=colors(c % 10), label=class_names[c])
    ax.set_xlabel('epoch')
    ax.set_ylabel('dev F1')
    ax.set_ylim(0, 1)
    ax.set_title(f"{title}: dev F1 per class", loc='left', fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5))
    tidy(ax)
    fig.savefig(run_dir / 'dev_f1_per_class.png', dpi=150)
    plt.close(fig)

def plot_confusion(confusion, class_names, title, path):
    # each row as a fraction of its true class, so rare classes are as readable as background
    row_totals = np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    fractions = confusion / row_totals
    size = 1.0 + 0.6 * len(class_names)
    fig, ax = plt.subplots(figsize=(size + 1.5, size), layout='constrained')
    image = ax.imshow(fractions, cmap='Greys', vmin=0, vmax=1)
    for t in range(len(class_names)):
        for p in range(len(class_names)):
            color = 'white' if fractions[t, p] > 0.5 else 'black'
            ax.text(p, t, f"{100 * fractions[t, p]:.0f}", ha='center', va='center', fontsize=8, color=color)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha='right')
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    ax.set_title(f"{title}\n(percent of each true class)", loc='left', fontsize=10)
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_class_scores(confusion, class_names, title, path, skip_background=False):
    precision, recall, f1, iou = per_class_scores(confusion)
    x = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(1.5 + 0.8 * len(class_names), 4), layout='constrained')
    ax.bar(x - 0.27, precision, width=0.27, color='0.75', label='precision')
    ax.bar(x, recall, width=0.27, color='0.5', label='recall')
    ax.bar(x + 0.27, f1, width=0.27, color='0.2', label='F1')
    ax.set_xticks(x, class_names, rotation=45, ha='right')
    ax.set_ylim(0, 1)
    which = ", background excluded" if skip_background else ""
    ax.set_title(f"{title} (macro F1 {macro_f1(confusion, skip_background):.3f}{which})", loc='left', fontsize=10)
    ax.legend(frameon=False, ncols=3)
    tidy(ax)
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_examples(examples, class_names, path):
    # one row per example tile: image, true labels, model A's prediction, pipeline prediction
    # labels use -1 for nodata, 0 for background, 1.. for model B's classes
    colors = [NODATA_COLOR, BACKGROUND_COLOR]
    tab10 = plt.get_cmap('tab10')
    for c in range(len(class_names) - 1):
        colors.append(tab10(c % 10)[:3])
    label_cmap = ListedColormap(colors)
    a_cmap = ListedColormap([NODATA_COLOR, BACKGROUND_COLOR, (0.2, 0.2, 0.2)])

    fig, axes = plt.subplots(len(examples), 4, figsize=(11, 2.8 * len(examples)), layout='constrained', squeeze=False)
    for row in range(len(examples)):
        example = examples[row]
        axes[row, 0].imshow(example['rgb'])
        axes[row, 0].set_ylabel(example['title'], fontsize=9)
        axes[row, 1].imshow(example['truth'] + 1, cmap=label_cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
        axes[row, 2].imshow(example['pred_a'] + 1, cmap=a_cmap, vmin=0, vmax=2, interpolation='nearest')
        axes[row, 3].imshow(example['pred_pipeline'] + 1, cmap=label_cmap, vmin=0, vmax=len(colors) - 1, interpolation='nearest')
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax, column_title in zip(axes[0], ['image', 'true labels', 'model A (dark = foreground)', 'pipeline (A then B)']):
        ax.set_title(column_title, fontsize=10)
    legend = [Patch(color=NODATA_COLOR, label='nodata')]
    for c in range(len(class_names)):
        legend.append(Patch(color=colors[c + 1], label=class_names[c]))
    fig.legend(handles=legend, loc='outside lower center', ncols=6, frameon=False, fontsize=9)
    fig.savefig(path, dpi=120)
    plt.close(fig)
