"""Paired seed-matched comparison against baseline across a main study and whole-patch HQGAN studies.

Usage: python tools/pair_studies.py MAIN_STUDY WHOLE_PATCH_GLOB
"""
import csv, glob, statistics, sys
from scipy import stats

main, wp = sys.argv[1], sys.argv[2]
rows = []
for f in [main + '/report/runs.csv', *glob.glob(wp + '/report/runs.csv')]:
    rows += [r for r in csv.DictReader(open(f)) if r['split'] == 'val']
for m in ['map50', 'map50_95', 'macro_f1']:
    v = {(r['arm'], r['seed']): float(r[m]) for r in rows}
    for arm in sorted({a for a, _ in v} - {'baseline'}):
        d = [v[arm, s] - v['baseline', s] for a, s in v if a == arm and ('baseline', s) in v]
        p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else float('nan')
        sd = statistics.stdev(d) if len(d) > 1 else float('nan')
        print(f'{m:9} {arm:16} n={len(d)} mean_diff={statistics.mean(d):+.4f} sd={sd:.4f} paired_t_p={p:.3f}')
