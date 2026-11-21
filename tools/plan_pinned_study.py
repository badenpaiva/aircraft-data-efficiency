"""Plan a study whose training subsets copy another study's images, matched by image SHA-256.

For a relabelled dataset version: the same seed and fraction train on the same images as in the
reference study, so the labels are the only difference. The study config names the reference
study folder in `subsets_from`. Run and report with scripts/detection_study.py as usual.

Usage: python tools/plan_pinned_study.py --config config/studies/<name>.yaml [--output DIR]
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import yaml
from detection_pipeline import resolve
import study.runner as runner
from study.data import identity


def pinned_sampler(reference_dir):
    reference = json.loads((resolve(reference_dir) / 'plan.json').read_text())
    sha = {r['export_stem']: r['image_sha256'] for r in reference['records'] if r['split'] == 'train'}

    def sample(records, fractions, seed, n_classes, min_instances=5):
        train = {r['image_sha256']: r for r in records if r['split'] == 'train'}
        if set(train) != set(sha.values()):
            raise ValueError('Training pool differs from the reference study; subsets cannot be pinned')
        subsets = {}
        for fraction in sorted(fractions):
            key = f'seed{seed}_f{round(fraction * 10000):05d}'
            if key not in reference['subsets']:
                raise ValueError(f'Reference study has no subset {key}')
            source = reference['subsets'][key]
            rows = sorted((train[sha[s]] for s in source['stems']), key=lambda r: r['export_stem'])
            counts = [sum(t[0] == c for r in rows for t in r['targets']) for c in range(n_classes)]
            if min(counts) < min_instances:
                raise ValueError(f'{key} has fewer than {min_instances} boxes of a class under the new labels')
            subsets[str(fraction)] = {
                'fraction': fraction, 'seed': seed, 'requested_images': source['requested_images'],
                'images': len(rows), 'actual_fraction': len(rows) / len(train),
                'groups': len({r['group'] for r in rows}), 'instances_per_class': counts,
                'stems': [r['export_stem'] for r in rows],
                'identity': identity([{k: r[k] for k in ('export_stem', 'image_sha256', 'export_label_sha256')} for r in rows]),
                'pinned_from': f'{reference_dir}:{key}', 'reference_identity': source['identity']}
        return subsets
    return sample


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', help='Default: results/studies/<config name>')
    args = parser.parse_args(argv)
    config = yaml.safe_load(resolve(args.config).read_text())
    if not config.get('subsets_from'):
        parser.error('The study config needs subsets_from: <reference study folder>')
    runner.nested_subsets = pinned_sampler(config['subsets_from'])
    output = args.output or f'results/studies/{Path(args.config).stem}'
    payload = runner.plan(args.config, output)
    print(f'Study folder: {output}')
    for key, s in payload['subsets'].items():
        print(f"  {key}: {s['images']} images, boxes per class {s['instances_per_class']} (pinned from {s['pinned_from']})")
    print(f"Planned {len(payload['jobs'])} detector cells.")


if __name__ == '__main__':
    main()
