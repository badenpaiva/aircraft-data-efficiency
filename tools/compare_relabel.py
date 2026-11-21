"""Did a relabel help? Score two studies' saved predictions against both label versions.

OLD_STUDY trained on the earlier labels, NEW_STUDY on the relabelled ones, with the same split and
training images (see tools/plan_pinned_study.py). Every run is scored on both label versions of the
same evaluation images, matched by image SHA-256, with the study's own COCO evaluator.

Read the new-label column first: it asks whether models trained on the cleaned labels find the
cleaned defects better. The old-label column shows whether a gain survives the old definitions.

Usage: python tools/compare_relabel.py OLD_STUDY NEW_STUDY [--split val|test] [--csv FILE]
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from scipy import stats
from detection_pipeline import resolve
from study.metrics import coco_metrics


def load(study, split):
    plan = json.loads((resolve(study) / 'plan.json').read_text())
    rows = [r for r in plan['records'] if r['split'] == split]
    return plan, {r['image_sha256']: r for r in rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('old'); parser.add_argument('new')
    parser.add_argument('--split', default='val', choices=['val', 'test'])
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args(argv)
    plans, labels = {}, {}
    for version, study in (('old', args.old), ('new', args.new)):
        plans[version], labels[version] = load(study, args.split)
    if set(labels['old']) != set(labels['new']):
        raise SystemExit(f'The two studies evaluate different {args.split} images; this comparison needs the same split')
    if plans['old']['names'] != plans['new']['names']:
        raise SystemExit('Class order differs between the studies')
    names = plans['new']['names']
    max_det = plans['new']['config']['evaluation']['max_detections']
    shas = sorted(labels['new'])
    results = []
    for trained, study in (('old', args.old), ('new', args.new)):
        stem_sha = {r['export_stem']: r['image_sha256'] for r in labels[trained].values()}
        jobs = {j['id']: j for j in plans[trained]['jobs']}
        for run in sorted((resolve(study) / 'runs').glob('*')):
            file = run / args.split / 'predictions.json'
            if not file.exists() or run.name not in jobs:
                continue
            by_sha = {stem_sha[s]: p for s, p in json.loads(file.read_text()).items()}
            job = jobs[run.name]
            row = {'trained_on': trained, 'arm': job['arm'], 'model': job['model'],
                   'fraction': job['fraction'], 'seed': job['seed']}
            for scored in ('old', 'new'):
                records = [labels[scored][s] for s in shas]
                predictions = {labels[scored][s]['export_stem']: by_sha.get(s, []) for s in shas}
                m = coco_metrics(records, predictions, names, max_det)
                row[f'{scored}_labels_map50'] = m['map50']
                row[f'{scored}_labels_map50_95'] = m['map50_95']
                for c in m['per_class']:
                    row[f"{scored}_labels_ap50_{c['name']}"] = c['ap50']
            results.append(row)
            print(f"scored {trained}-label run {run.name}", file=sys.stderr)
    if not results:
        raise SystemExit(f'No {args.split} predictions found in either study')
    if args.csv:
        with args.csv.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return f'{statistics.mean(xs):.4f}' if xs else '-'
    cells = sorted({(r['model'], r['arm'], r['fraction']) for r in results})
    print(f'\n## Mean over seeds, {args.split} split (fractions, not percent)\n')
    print('| Model | Arm | Fraction | Trained on | Seeds | mAP50 on old labels | mAP50 on new labels | mAP50-95 on new labels | '
          + ' | '.join(f'AP50 {n} (new)' for n in names) + ' |')
    print('|---|---|---:|---|---:|---:|---:|---:|' + '---:|' * len(names))
    for model, arm, fraction in cells:
        for trained in ('old', 'new'):
            rs = [r for r in results if (r['model'], r['arm'], r['fraction'], r['trained_on']) == (model, arm, fraction, trained)]
            if not rs:
                continue
            print(f"| {model} | {arm} | {fraction:g} | {trained} | {len(rs)} | {mean(r['old_labels_map50'] for r in rs)} | "
                  f"{mean(r['new_labels_map50'] for r in rs)} | {mean(r['new_labels_map50_95'] for r in rs)} | "
                  + ' | '.join(mean(r[f'new_labels_ap50_{n}'] for r in rs) for n in names) + ' |')
    print('\n## Paired by seed: new-label model minus old-label model\n')
    print('| Model | Arm | Fraction | Scored on | Metric | Pairs | Mean diff | SD | Paired t p |')
    print('|---|---|---:|---|---|---:|---:|---:|---:|')
    for model, arm, fraction in cells:
        by = {(r['trained_on'], r['seed']): r for r in results if (r['model'], r['arm'], r['fraction']) == (model, arm, fraction)}
        seeds = sorted(s for t, s in by if t == 'new' and ('old', s) in by)
        if not seeds:
            continue
        for scored in ('new', 'old'):
            for metric in ('map50', 'map50_95'):
                key = f'{scored}_labels_{metric}'
                d = [by['new', s][key] - by['old', s][key] for s in seeds]
                sd = statistics.stdev(d) if len(d) > 1 else float('nan')
                p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else float('nan')
                print(f'| {model} | {arm} | {fraction:g} | {scored} labels | {metric} | {len(d)} | {statistics.mean(d):+.4f} | {sd:.4f} | {p:.3f} |')
    print('\nThree seeds give weak power; read the size and sign of the differences, not only p.')


if __name__ == '__main__':
    main()
