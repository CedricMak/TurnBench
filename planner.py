"""Offline admission using observed peaks and decision drift."""
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(runs):
    rows = []
    for name in sorted({r['config'] for r in runs}):
        group = [r for r in runs if r['config']==name]
        rows.append(dict(config=name, peak=max(r['peak'] for r in group),
                         rss=median(r['peak'] for r in group),
                         p95=median(r['p95'] for r in group),
                         load=median(r['load_ms'] for r in group),
                         changes=max(sum(r['drift'].values()) for r in group)))
    return rows


def select(rows, budget, tolerance=0):
    eligible = [r for r in rows if r['peak'] <= budget and r['changes'] <= tolerance]
    return min(eligible, key=lambda r:(r['p95'],r['peak'],r['config']), default=None)


def evaluate(runs, budget, tolerance=0):
    rounds = sorted({r['round'] for r in runs})
    cut = len(rounds)//2
    train = [r for r in runs if r['round'] in rounds[:cut]]
    test = [r for r in runs if r['round'] in rounds[cut:]]
    rows = summarize(train)
    choice = select(rows,budget,tolerance)
    result = dict(training=rows, choice=choice)
    if choice:
        observed = [r for r in test if r['config']==choice['config']]
        result.update(holdout=summarize(observed)[0],
                      violations=sum(r['peak']>budget or sum(r['drift'].values())>tolerance
                                     for r in observed), trials=len(observed))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--budget', type=float, required=True)
    p.add_argument('--tolerance', type=int, default=0)
    p.add_argument('--input', type=Path, default=Path('comparison.json'))
    args = p.parse_args()
    print(json.dumps(evaluate(json.loads(args.input.read_text())['runs'],
                              args.budget,args.tolerance), indent=2))
