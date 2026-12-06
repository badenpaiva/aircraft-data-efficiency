"""Summary and seed-level tests for the 20261202 full study (main study plus its __wp-sN studies).

Prints mean validation (or test) mAP50 and per-class AP50 per arm and cell, and paired comparisons:
per cell (3 seeds) and pooled over the four model x fraction cells (12 seed-matched pairs), with a
paired t-test, a Wilcoxon signed-rank test and Holm correction over the comparisons of each table.
Image-level uncertainty comes from tools/paired_bootstrap.py; this script covers seed-to-seed noise.

Every difference also gets a 95% t confidence interval and an equivalence test (TOST) against
+-margin. "at most" is the upper end of the 90% interval: the one-sided 95% bound on how much A can
beat B ("A adds at most X"); "at least" is its lower end. TOST p < 0.05 means the difference is
inside +-margin (the two are equivalent within it); declare the margin before the final test run.
The pooled test treats the 12 seed x cell pairs as exchangeable.

Usage: python tools/full_study_summary.py [--study results/studies/20261202_sutdv4relabel_full] [--split val]
           [--margin 0.02] [--json OUT]
"""
import argparse
import glob
import json
from pathlib import Path
import statistics

from scipy import stats

ARMS = ['baseline_stdaug', 'classical_light', 'copypaste_0p5', 'hqgan_0p5']
COMPARISONS = [('hqgan_0p5', 'baseline_stdaug'), ('hqgan_0p5', 'classical_light'), ('hqgan_0p5', 'copypaste_0p5'),
               ('copypaste_0p5', 'baseline_stdaug'), ('classical_light', 'baseline_stdaug')]


def load(study, split):
    rows = {}
    for d in [study] + sorted(glob.glob(study + '__wp-s*')):
        for path in glob.glob(f'{d}/runs/*/{split}/metrics.json'):
            run = Path(path).parents[1].name
            subset, arm, model = run.split('__')
            m = json.loads(Path(path).read_text())
            seed, fraction = int(subset[4]), subset.split('_')[1]
            values = {'map50': m['map50'], 'map50_95': m['map50_95']}
            values.update({f"ap50_{c['name']}": c['ap50'] for c in m['per_class']})
            rows[(fraction, model, arm, seed)] = values
    return rows


def interval(d, margin):
    """Mean, 95% CI, 90% CI bounds ("at least"/"at most") and TOST p against +-margin, from t on n diffs."""
    n = len(d); mean = statistics.mean(d); se = statistics.stdev(d) / n ** 0.5; df = n - 1
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    p_tost = max(stats.t.sf((mean + margin) / se, df), stats.t.cdf((mean - margin) / se, df)) if se > 0 else float(abs(mean) >= margin)
    return {'ci95': [mean - t95 * se, mean + t95 * se], 'at_least': mean - t90 * se, 'at_most': mean + t90 * se,
            'margin': margin, 'p_tost': p_tost}


def comparisons(arms):
    """The fixed comparisons that exist, plus every HQGAN ratio against copy-paste at the same ratio."""
    pairs = [c for c in COMPARISONS if c[0] in arms and c[1] in arms]
    for a in sorted(arms):
        for prefix, other in (('hqgan_', 'copypaste_'), ('copypaste_', None), ('hqgan_', None)):
            if not a.startswith(prefix):
                continue
            targets = [other + a[len(prefix):]] if other else ['baseline_stdaug', 'classical_light']
            pairs += [(a, b) for b in targets if b in arms and (a, b) not in pairs]
    return pairs


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--study', default='results/studies/20261202_sutdv4relabel_full')
    p.add_argument('--split', default='val')
    p.add_argument('--margin', type=float, default=0.02, help='Equivalence margin in mAP50/AP50 (default 0.02)')
    p.add_argument('--json')
    args = p.parse_args()
    rows = load(args.study, args.split)
    cells = sorted({(f, m) for f, m, _, _ in rows}, key=lambda c: (c[0], c[1] != 'yolo26n'))
    seeds = sorted({s for *_, s in rows})
    arms = [a for a in ARMS if any(k[2] == a for k in rows)] + sorted({k[2] for k in rows} - set(ARMS))
    metrics = ['map50', 'ap50_missing-rivet', 'ap50_rust', 'ap50_scratch']
    print(f'== Mean {args.split} scores over seeds {seeds}')
    print(f'{"cell":20} {"arm":16} ' + ' '.join(f'{m:>18}' for m in metrics))
    for f, m in cells:
        for arm in arms:
            vals = [[rows[(f, m, arm, s)][k] for s in seeds if (f, m, arm, s) in rows] for k in metrics]
            print(f'{f + " " + m:20} {arm:16} ' + ' '.join(f'{statistics.mean(v):>18.3f}' for v in vals))
    out = []
    for metric in metrics:
        print(f'\n== Paired differences in {metric} (A - B); per cell n=3 seeds, pooled n=12')
        table = []
        for a, b in comparisons(arms):
            pooled = []
            for f, m in cells:
                d = [rows[(f, m, a, s)][metric] - rows[(f, m, b, s)][metric] for s in seeds]
                pooled += d
                table.append({'metric': metric, 'a': a, 'b': b, 'cell': f'{f} {m}', 'n': len(d), 'mean': statistics.mean(d),
                              'diffs': d, 'p_t': stats.ttest_1samp(d, 0).pvalue, 'p_w': None, **interval(d, args.margin)})
            table.append({'metric': metric, 'a': a, 'b': b, 'cell': 'pooled', 'n': len(pooled), 'mean': statistics.mean(pooled),
                          'diffs': pooled, 'p_t': stats.ttest_1samp(pooled, 0).pvalue, 'p_w': stats.wilcoxon(pooled).pvalue,
                          'positive': sum(x > 0 for x in pooled), **interval(pooled, args.margin)})
        pooled_rows = [r for r in table if r['cell'] == 'pooled']
        for r, ph in zip(pooled_rows, holm([r['p_t'] for r in pooled_rows])):
            r['p_t_holm'] = ph
        for r in table:
            extra = (f"  wilcoxon p={r['p_w']:.3f}  holm(t) p={r['p_t_holm']:.3f}  {r['positive']}/{r['n']} positive"
                     if r['cell'] == 'pooled' else '')
            print(f"{r['a']:16} - {r['b']:16} {r['cell']:16} {r['mean']:+.4f}  95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
                  f"  at most {r['at_most']:+.4f}  TOST(+-{args.margin}) p={r['p_tost']:.3f}  t p={r['p_t']:.3f}{extra}")
        out += table
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
