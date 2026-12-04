import numpy as np

# pixel-level metrics over valid pixels; add up confusion matrices over all batches, then score once at the end
# the definitions match the baseline's, so the scores compare directly:
#   macro F1 = mean F1 over the classes that occur in the ground truth (a class with no true pixels has no F1, not an F1 of 0),
#              with background left out of the mean when the matrix has a background row
#   a class that occurs but is never predicted correctly has F1 = 0 and does count
#   binary F1 = trash vs background: all trash classes merged into one, so trash called the wrong trash class still counts as found

def confusion_matrix(pred, y, valid, num_classes):
    # rows are true classes, columns are predicted classes
    pairs = y[valid] * num_classes + pred[valid] # one number per pixel that encodes its (true, predicted) pair
    counts = np.bincount(pairs, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)

def per_class_scores(confusion):
    tp = np.diag(confusion).astype(np.float64)
    fp = confusion.sum(axis=0) - tp # predicted as the class but actually something else
    fn = confusion.sum(axis=1) - tp # actually the class but predicted as something else
    with np.errstate(divide='ignore', invalid='ignore'): # 0/0 gives nan for a class that is neither present nor predicted
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2*tp / (2*tp + fp + fn)
        iou = tp / (tp + fp + fn)
    return precision, recall, f1, iou

def scored_classes(confusion, skip_background):
    # the classes a macro average is taken over: those with true pixels, minus background (index 0) if skip_background
    scored = []
    for c in range(len(confusion)):
        if skip_background and c == 0:
            continue
        if confusion[c].sum() > 0:
            scored.append(c)
    return scored

def macro_f1(confusion, skip_background=False):
    # skip_background=True for matrices whose class 0 is background (the pipeline); False for model B's matrix, which has none
    f1 = np.nan_to_num(per_class_scores(confusion)[2]) # nan only happens for classes that aren't scored anyway
    scored = scored_classes(confusion, skip_background)
    if len(scored) == 0:
        return float('nan')
    return float(np.mean(f1[scored]))

def binary_scores(confusion):
    # trash vs background from a matrix whose class 0 is background (model A's 2x2 matrix or the pipeline's)
    tp = float(confusion[1:, 1:].sum()) # trash predicted as any trash class
    fp = float(confusion[0, 1:].sum()) # background predicted as trash
    fn = float(confusion[1:, 0].sum()) # trash predicted as background
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else float('nan')
    return {'precision': precision, 'recall': recall, 'f1': f1}

def binary_f1(confusion):
    return binary_scores(confusion)['f1']

def error_decomposition(confusion):
    # where trash pixels went, pooled over the trash classes (same as the baseline's error decomposition)
    #   of the true trash pixels: called the right class, another trash class, or background
    #   of the pixels predicted as trash: really that class, really another trash class, or really background
    correct = float(np.trace(confusion[1:, 1:]))
    other_trash = float(confusion[1:, 1:].sum()) - correct
    truth_total = max(float(confusion[1:, :].sum()), 1.0)
    pred_total = max(float(confusion[:, 1:].sum()), 1.0)
    return {'truth_correct_class': correct / truth_total,
            'truth_other_trash': other_trash / truth_total,
            'truth_background': float(confusion[1:, 0].sum()) / truth_total,
            'pred_correct_class': correct / pred_total,
            'pred_other_trash': other_trash / pred_total,
            'pred_background': float(confusion[0, 1:].sum()) / pred_total}

def scores_report(confusion, class_names, skip_background=False):
    precision, recall, f1, iou = per_class_scores(confusion)
    scored = scored_classes(confusion, skip_background)
    report = {'macro_f1': macro_f1(confusion, skip_background), 'num_classes_scored': len(scored), 'classes': {}, 'confusion': confusion.tolist()}
    if skip_background:
        report['binary'] = binary_scores(confusion)
        report['error_decomposition'] = error_decomposition(confusion)
    for c in range(len(class_names)):
        report['classes'][class_names[c]] = {'precision': float(precision[c]), 'recall': float(recall[c]),
                                            'f1': float(f1[c]), 'iou': float(iou[c]), 'pixels': int(confusion[c].sum()),
                                            'in_macro_f1': c in scored}
    return report

# the format_ functions return markdown tables: readable in the slurm log, and they paste straight into a report

def format_scores(title, confusion, class_names, skip_background=False):
    precision, recall, f1, iou = per_class_scores(confusion)
    scored = scored_classes(confusion, skip_background)
    which = "background excluded, " if skip_background else ""
    lines = [f"### {title}", "", f"macro F1: **{macro_f1(confusion, skip_background):.4f}** ({which}mean over the {len(scored)} classes with true pixels)", ""]
    if skip_background:
        binary = binary_scores(confusion)
        lines.append(f"trash vs background: F1 **{binary['f1']:.4f}**, precision {binary['precision']:.4f}, recall {binary['recall']:.4f}")
        lines.append("")
    lines.append("| class | true pixels | precision | recall | F1 | IoU |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for c in range(len(class_names)):
        if confusion[c].sum() == 0:
            lines.append(f"| {class_names[c]} | 0 | - | - | not scored | - |")
            continue
        name = class_names[c] if c in scored else f"{class_names[c]} (not in macro F1)"
        lines.append(f"| {name} | {int(confusion[c].sum()):,} | {precision[c]:.4f} | {recall[c]:.4f} | {f1[c]:.4f} | {iou[c]:.4f} |")
    return "\n".join(lines) + "\n"

def format_error_decomposition(confusion):
    shares = error_decomposition(confusion)
    lines = ["### trash errors, pooled over all trash classes", ""]
    lines.append("| | right class | another trash class | background |")
    lines.append("|---|---:|---:|---:|")
    lines.append(f"| where true trash pixels went | {100 * shares['truth_correct_class']:.1f}% | {100 * shares['truth_other_trash']:.1f}% | {100 * shares['truth_background']:.1f}% |")
    lines.append(f"| what predicted trash pixels really were | {100 * shares['pred_correct_class']:.1f}% | {100 * shares['pred_other_trash']:.1f}% | {100 * shares['pred_background']:.1f}% |")
    lines.append("")
    lines.append("background in the first row is trash model A missed; in the second row it is false alarms from model A. another trash class is model B's mistakes.")
    return "\n".join(lines) + "\n"

def format_confusion(title, confusion, class_names):
    # counts, plus each row as a percentage of that true class, so rare classes are readable next to background
    lines = [f"### {title}", "", "rows are true classes, columns are predicted classes; each cell is pixels (percent of the row)", ""]
    lines.append("| true \\ predicted | " + " | ".join(class_names) + " |")
    lines.append("|---|" + "---:|" * len(class_names))
    for t in range(len(class_names)):
        row_total = max(int(confusion[t].sum()), 1)
        cells = []
        for p in range(len(class_names)):
            cells.append(f"{int(confusion[t, p]):,} ({100 * confusion[t, p] / row_total:.1f}%)")
        lines.append(f"| {class_names[t]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"

def format_error_breakdown(confusion, class_names):
    # for each foreground class, where its pixels ended up in the pipeline; column 0 of the pipeline confusion matrix is background,
    # so this separates model A's misses from model B's mistakes, which says which model to improve for each class
    lines = ["### where each class's pixels end up in the pipeline", ""]
    lines.append("| class | true pixels | correct | missed by A (called background) | wrong class from B |")
    lines.append("|---|---:|---:|---:|---:|")
    for c in range(1, len(class_names)):
        total = int(confusion[c].sum())
        if total == 0:
            lines.append(f"| {class_names[c]} | 0 | - | - | - |")
            continue
        correct = int(confusion[c, c])
        missed = int(confusion[c, 0])
        wrong = total - correct - missed
        lines.append(f"| {class_names[c]} | {total:,} | {100 * correct / total:.1f}% | {100 * missed / total:.1f}% | {100 * wrong / total:.1f}% |")
    return "\n".join(lines) + "\n"
