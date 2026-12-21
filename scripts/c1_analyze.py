"""Aggregate completed runs and prepare reproducible analysis tables."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', default='results/c1')
    p.add_argument('--out', default='results/analysis')
    p.add_argument('--allow-incomplete', action='store_true')
    args = p.parse_args()
    runs, out = Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summaries = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(runs.glob('*/summary.json'))]
    if not summaries:
        raise SystemExit('No completed runs found')
    expected = {(w, l, s) for w in (64, 256) for l in (1, 4, 8) for s in (1, 2, 3)}
    keys = [(r['width'], r['layers'], r['seed']) for r in summaries]
    if len(set(keys)) != len(keys) or (not args.allow_incomplete and set(keys) != expected):
        raise SystemExit(f'Duplicate/missing/unexpected runs: missing={sorted(expected-set(keys))}, extra={sorted(set(keys)-expected)}')
    summaries.sort(key=lambda r: (r['width'], r['layers'], r['seed']))
    write_csv(out / 'runs.csv', summaries)
    groups = defaultdict(list)
    for row in summaries:
        groups[(row['width'], row['layers'])].append(row)
    metrics = ('val_loss', 'perplexity', 'distinct_1', 'distinct_2', 'repetition_2', 'total_seconds')
    aggregates = []
    for (width, layers), group in sorted(groups.items()):
        row = dict(width=width, layers=layers, parameters=group[0]['parameters'], seeds=len(group))
        for metric in metrics:
            values = [r[metric] for r in group if r.get(metric) is not None]
            row[metric+'_mean'] = statistics.mean(values) if values else None
            row[metric+'_sd'] = statistics.stdev(values) if len(values) > 1 else None
        aggregates.append(row)
    write_csv(out / 'aggregate.csv', aggregates)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for width in (64, 256):
        group = [r for r in aggregates if r['width'] == width]
        if group:
            ax.errorbar([r['layers'] for r in group], [r['val_loss_mean'] for r in group],
                        yerr=[r['val_loss_sd'] or 0 for r in group], marker='o', capsize=4, label=f'width {width}')
    ax.set(xlabel='Transformer layers', ylabel='Validation cross entropy (nats/token)', title='Validation loss: mean ± sample SD across seeds')
    ax.set_xticks([1, 4, 8]); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / 'validation_by_depth.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for width in (64, 256):
        group = [r for r in aggregates if r['width'] == width]
        if group:
            ax.errorbar([r['parameters']/1e6 for r in group], [r['perplexity_mean'] for r in group],
                        yerr=[r['perplexity_sd'] or 0 for r in group], marker='o', capsize=4, label=f'width {width}')
    ax.set(xlabel='Parameters (millions)', ylabel='Validation perplexity', title='Model size and perplexity: mean ± sample SD')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(out / 'perplexity_by_size.png', dpi=180); plt.close(fig)
    for width, layers, seed in keys:
        history = [json.loads(line) for line in (runs/f'w{width}_l{layers}_s{seed}'/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        if seed == 1:
            plt.plot([r['step'] for r in history], [r['val_loss'] for r in history], label=f'w{width}, l{layers}')
    plt.xlabel('Optimization steps'); plt.ylabel('Validation cross entropy (nats/token)'); plt.title('Validation loss by step, seed 1'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(out/'loss_curves.png', dpi=180); plt.close()
    print(f'Processed {len(summaries)} runs into {out}')


if __name__ == '__main__':
    main()
