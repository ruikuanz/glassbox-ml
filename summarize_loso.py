import argparse
import json
import pathlib
import numpy as np
from evaluate import BASELINE_LOSO, BASELINE_LOSO_MEAN

# averages the held-out-site results of one experiment over every site it was run on (leave one site out), next to the baseline's
#   python summarize_loso.py RUNS_ROOT --report report_b1
# expects RUNS_ROOT/<site>/<report>/metrics.json, one per held-out site, as evaluate.py writes them
# writes RUNS_ROOT/loso_<report>.md

parser = argparse.ArgumentParser()
parser.add_argument('runs_root', type=pathlib.Path) # folder with one subfolder per held-out site
parser.add_argument('--report', required=True) # name of the report folder inside each site folder, e.g. report_b1
args = parser.parse_args()

rows = []
for metrics_path in sorted(args.runs_root.glob(f"*/{args.report}/metrics.json")):
    metrics = json.loads(metrics_path.read_text())
    rows.append(metrics)
assert len(rows) > 0, f"no {args.runs_root}/*/{args.report}/metrics.json found"

b_names = list(rows[0]['holdout']['model_b']['classes'])
lines = [f"# Leave one site out: {args.report}", ""]
lines.append("macro F1 over the trash classes present (background excluded, tire not scored), every pixel of each held-out site")
lines.append("")
lines.append("| held-out site | macro F1 | baseline | trash vs background F1 | baseline |")
lines.append("|---|---:|---:|---:|---:|")
ours_macro = []
ours_binary = []
theirs_macro = []
for metrics in rows:
    site = metrics['site']
    macro = metrics['holdout']['pipeline']['macro_f1']
    binary = metrics['holdout']['pipeline']['binary']['f1']
    ours_macro.append(macro)
    ours_binary.append(binary)
    reference = BASELINE_LOSO.get(site)
    if reference is None:
        lines.append(f"| {site} | {macro:.4f} | - | {binary:.4f} | - |")
    else:
        theirs_macro.append(reference['macro_f1'])
        lines.append(f"| {site} | {macro:.4f} | {reference['macro_f1']:.4f} | {binary:.4f} | {reference['binary_f1']:.4f} |")
lines.append(f"| **mean over {len(rows)} sites** | **{np.mean(ours_macro):.4f}** | {np.mean(theirs_macro) if theirs_macro else float('nan'):.4f} | "
             f"{np.mean(ours_binary):.4f} | {BASELINE_LOSO_MEAN['binary_f1']:.4f} (all 4) |")
lines.append("")
if len(rows) < len(BASELINE_LOSO):
    lines.append(f"only {len(rows)} of the baseline's {len(BASELINE_LOSO)} sites are here, so compare the mean against the baseline's "
                 f"mean over the same sites (the baseline column), not its 4-site mean {BASELINE_LOSO_MEAN['macro_f1']:.3f}")
    lines.append("")

lines.append("## F1 per class on each held-out site (pipeline)")
lines.append("")
lines.append("| held-out site | " + " | ".join(b_names) + " |")
lines.append("|---|" + "---:|" * len(b_names))
for metrics in rows:
    cells = []
    for name in b_names:
        result = metrics['holdout']['pipeline']['classes'][name]
        cells.append(f"{result['f1']:.3f}" if result['in_macro_f1'] else "absent")
    lines.append(f"| {metrics['site']} | " + " | ".join(cells) + " |")
text = "\n".join(lines) + "\n"
print(text)
out_path = args.runs_root / f"loso_{args.report}.md"
out_path.write_text(text)
print(f"wrote {out_path}")
