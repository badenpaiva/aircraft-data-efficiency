"""Prepare a whole-patch HQGAN study with synthetic ratios the source study did not plan.

scripts/whole_patch_study.py prepare takes its HQGAN arms from the source study's plan. This
wrapper swaps those arms for one per requested ratio (hqgan_0p5, hqgan_1p0, ...) before calling
it, and leaves the source plan and whole_patch_study.py untouched (its hash is checked at run time).
Composites are made for the largest ratio; smaller ratios use nested prefixes of that pool.
The source study's baseline arms stay in the source study; compare across the two studies.

Usage: python tools/prepare_wp_ratios.py --source results/studies/<study> --seed 0 --ratios 0.5 1 2 [--output DIR]
Then:  python scripts/whole_patch_study.py run --study <source>__wp-s<seed>
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from detection_pipeline import resolve
import study.runner as runner
import whole_patch_study


def arm_name(ratio):
    return 'hqgan_' + f'{ratio:g}'.replace('.', 'p') + ('p0' if float(ratio).is_integer() else '')


def with_ratios(payload, ratios):
    arms = {arm_name(r): {'kind': 'hqgan', 'synthetic_ratio': float(r)} for r in ratios}
    config = dict(payload['config'])
    config['arms'] = {k: v for k, v in config['arms'].items() if v['kind'] != 'hqgan'} | arms
    template = {}
    for job in payload['jobs']:
        template.setdefault((job['subset'], job['model']), job)
    jobs = [j for j in payload['jobs'] if payload['config']['arms'][j['arm']]['kind'] != 'hqgan']
    for (subset, model), job in template.items():
        for arm in arms:
            jobs.append({**job, 'id': f'{subset}__{arm}__{model}', 'arm': arm})
    return {**payload, 'config': config, 'jobs': jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--ratios', type=float, nargs='+', required=True)
    parser.add_argument('--output')
    args = parser.parse_args()
    if any(r <= 0 for r in args.ratios) or len(set(map(arm_name, args.ratios))) != len(args.ratios):
        parser.error('Ratios must be positive and distinct')
    source = resolve(args.source)
    original = runner.load_plan

    def load_plan(directory, *rest, **kwargs):
        payload = original(directory, *rest, **kwargs)
        return with_ratios(payload, args.ratios) if resolve(directory) == source else payload

    runner.load_plan = load_plan
    try:
        whole_patch_study.prepare(args.source, args.output, args.seed)
    finally:
        runner.load_plan = original


if __name__ == '__main__':
    main()
