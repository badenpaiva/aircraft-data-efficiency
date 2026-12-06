"""Plan, train and report the detection study. Every step resumes after an interruption.

  plan            freeze a study folder from a config (subsets, arms, hypotheses, code and data hashes)
  gan             train, sample, screen and measure one GAN per subset and class
  composites      build the HQGAN and copy-paste composites and their review sheets (run builds them too)
  run             train and validate detector cells
  finalize-test   score the reserved test split once, with the analysis already fixed in the plan
  report          tables, declared comparisons with equivalence bounds, GAN quality and figures

See docs/pipeline.md for the full run order.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from study.runner import load_plan, plan, run, PASTED
from study.report import report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan'); p.add_argument('--config', default='config/detection_study.yaml')
    p.add_argument('--output', help='Default: results/studies/<config name>, or results/studies/smoke/<config name> with --smoke')
    p.add_argument('--smoke', action='store_true', help='Tiny CPU check: 9-image subsets, 1 epoch, 2 GAN steps')
    p.add_argument('--gan-steps', type=int)
    for command in ('run', 'finalize-test'):
        p = sub.add_parser(command); p.add_argument('--study', required=True); p.add_argument('--device', default='auto')
        p.add_argument('--models', nargs='+'); p.add_argument('--arms', nargs='+'); p.add_argument('--limit-jobs', type=int)
        p.add_argument('--retry-failed', action='store_true')
    p = sub.add_parser('gan'); p.add_argument('--study', required=True); p.add_argument('--device', default='auto')
    p.add_argument('--subset'); p.add_argument('--limit-subsets', type=int)
    p = sub.add_parser('composites'); p.add_argument('--study', required=True); p.add_argument('--subset')
    p = sub.add_parser('report'); p.add_argument('--study', required=True)
    args = parser.parse_args(argv)
    if args.command == 'plan':
        name = Path(args.config).stem
        output = args.output or f"results/studies/{'smoke/' if args.smoke else ''}{name}"
        payload = plan(args.config, output, args.smoke, args.gan_steps)
        print(f'Study folder: {output}')
        print(f"Planned {len(payload['jobs'])} detector cells, {len(payload['subsets'])} training subsets and "
              f"arms {sorted(payload['config']['arms'])}. Smoke={payload['smoke']}")
    elif args.command in ('run', 'finalize-test'):
        if args.limit_jobs is not None and args.limit_jobs < 1:
            parser.error('limit-jobs must be positive')
        states = run(args.study, args.device, args.models, args.arms, args.limit_jobs, args.retry_failed,
                     args.command == 'finalize-test')
        print(dict(Counter(s['status'] for s in states.values())))
        print(f'Report: {report(args.study)}')
        if any(s['status'] == 'failed' or s.get('test_status') == 'failed' for s in states.values()):
            return 1
    elif args.command == 'gan':
        from study.gan import train_gans
        train_gans(args.study, load_plan(args.study), args.device, args.subset, args.limit_subsets)
    elif args.command == 'composites':
        from study.composites import ensure_composites
        payload = load_plan(args.study)
        kinds = sorted({a['kind'] for a in payload['config']['arms'].values() if a['kind'] in PASTED})
        for key in payload['subsets']:
            if args.subset in (None, key):
                for kind in kinds:
                    ensure_composites(args.study, payload, key, kind)
    elif args.command == 'report':
        print(f'Report: {report(args.study)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
