"""Aggregate WikiText-2 control runs and make a compact plot."""
import argparse, csv, json, statistics
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--runs', default='results/wikitext2'); p.add_argument('--out', default='results/wikitext2_analysis'); args=p.parse_args()
    runs,out=Path(args.runs),Path(args.out); out.mkdir(parents=True,exist_ok=True)
    summaries=[json.loads(x.read_text(encoding='utf-8')) for x in sorted(runs.glob('*/summary.json'))]
    if not summaries: raise SystemExit('No WikiText-2 runs found')
    keys={(r['width'],r['layers'],r['seed']) for r in summaries}
    expected={(256,4,s) for s in (1,2,3)}
    if keys != expected: raise SystemExit(f'Expected WikiText seeds {sorted(expected)}, found {sorted(keys)}')
    summaries.sort(key=lambda r:r['seed'])
    with (out/'runs.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    metrics=('val_loss','perplexity','distinct_1','distinct_2','repetition_2','total_seconds')
    row={'dataset':'WikiText-2','width':256,'layers':4,'parameters':summaries[0]['parameters'],'seeds':3}
    for metric in metrics:
        values=[r[metric] for r in summaries if r.get(metric) is not None]
        row[metric+'_mean']=statistics.mean(values); row[metric+'_sd']=statistics.stdev(values)
    with (out/'aggregate.csv').open('w',encoding='utf-8-sig',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(row)); w.writeheader(); w.writerow(row)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.figure(figsize=(7,4.5)); plt.errorbar([1],[row['perplexity_mean']],yerr=[row['perplexity_sd']],fmt='o',capsize=5); plt.xticks([1],['WikiText-2 d256/L4']); plt.ylabel('Validation perplexity'); plt.title('WikiText-2 control: mean ± sample SD'); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(out/'perplexity.png',dpi=180); plt.close()
    print(f'Processed {len(summaries)} WikiText-2 runs into {out}')
if __name__=='__main__': main()
