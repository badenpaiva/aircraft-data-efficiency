"""Per-subset, per-class GAN training, sampling, screening and quality measurement.

For every training subset and class, in <study>/gan/<subset>/:
  patches/ or patches_<class>/   real training crops (a class with its own crop rule gets its own export)
  <class>/training/              GAN checkpoints, loss log and sample sheets (resumable)
  <class>/candidates/            candidates_per_class samples from the averaged generator
  <class>/screening.json         automatic screening; kept samples are the HQGAN arm's candidates
  <class>/quality.json           FID, KID and the memorisation check (study.quality)
Each GAN sees only crops from its own subset, so a 25% detector never receives information learned
from the other 75%.
"""
import copy
import json

import torch

from detection_pipeline import rel, resolve, sha256, write_json
from augmentation.hqgan.data import prepare_patches
from augmentation.hqgan.model import output_shape
from augmentation.hqgan.training import PatchDataset, train, save_samples, sampling_generator
from .backends import torch_device
from .screening import blur_threshold, screen, settings_for


def subset_gan_settings(plan, seed, class_name=None):
    """GAN settings for one subset and class; smoke plans shrink the model and accept small boxes.

    A class listed in gan_class_settings (config gan.class_configs) uses its own settings, for example
    the 4:1 strip generator for missing-rivet; every other class uses gan_settings.
    """
    base = plan.get('gan_class_settings', {}).get(class_name, plan['gan_settings'])
    settings = copy.deepcopy(base); settings['seed'] = seed
    if plan['smoke']:
        settings.update(resolution=64, width=1/32, batch_size=2, checkpoint_every=1)
        settings['crop'] = {**settings['crop'], 'min_box_side': min(8, settings['crop'].get('min_box_side', 8))}
    return settings


def class_patch_dir(plan, root, class_name):
    """Training crops for a class: patches/ for the shared crop rule, patches_<class>/ for its own."""
    return root / ('patches_' + class_name if class_name in plan.get('gan_class_settings', {}) else 'patches')


def ensure_patches(plan, root, subset, class_name):
    settings = subset_gan_settings(plan, subset['seed'], class_name)
    patch_dir = class_patch_dir(plan, root, class_name)
    if not (patch_dir / 'manifest.json').exists():
        if patch_dir.exists():  # an interrupted export: keep it for inspection, export again
            attempt = 1
            while patch_dir.with_name(f'{patch_dir.name}_incomplete_{attempt}').exists():
                attempt += 1
            patch_dir.rename(patch_dir.with_name(f'{patch_dir.name}_incomplete_{attempt}'))
        prepare_patches(plan['source_data'], plan['experiment'], patch_dir, subset['stems'], crop=settings['crop'])
    return patch_dir, settings


def real_crop_rows(patch_dir, class_name):
    return [r for r in json.loads((patch_dir / 'patches.json').read_text()) if r['class_name'] == class_name]


def train_gans(directory, plan, device='auto', subset=None, limit=None):
    directory = resolve(directory); device = torch_device(device); done = 0
    screening = settings_for(plan['config']['screening'])
    for key, s in plan['subsets'].items():
        if subset and key != subset:
            continue
        if limit is not None and done >= limit:
            break
        done += 1
        root = directory / 'gan' / key; root.mkdir(parents=True, exist_ok=True)
        for cid, name in enumerate(plan['names']):
            print(f'GAN {key} class {cid + 1}/{len(plan["names"])} ({name}): checking training crops...', flush=True)
            patch_dir, settings = ensure_patches(plan, root, s, name)
            dataset = PatchDataset(patch_dir, name, settings['resolution'], plan['experiment'], settings['crop'],
                                   settings.get('aspect', 1))
            output = root / name / 'training'; ckpt = output / 'last.pt'; completion = output / 'completion.json'
            if not completion.exists() or json.loads(completion.read_text())['status'] != 'complete':
                train(dataset, settings, output, plan['config']['gan']['steps'], device, plan['smoke'], resume=ckpt.exists())
            checkpoint = torch.load(ckpt, map_location='cpu', weights_only=True)
            if checkpoint['identity'] != dataset.identity or checkpoint['settings'] != settings:
                raise ValueError(f'{key} {name}: saved GAN differs from this subset or its settings')
            checkpoint_sha = sha256(ckpt)
            candidates = root / name / 'candidates'
            if not (candidates / 'samples.json').exists():
                candidates.mkdir(parents=True, exist_ok=True)
                generator = sampling_generator(checkpoint, device)
                samples = save_samples(generator, candidates, plan['config']['gan']['candidates_per_class'], s['seed'] + 1000, device)
                write_json(candidates / 'samples.json', {'checkpoint_sha256': checkpoint_sha, 'samples': samples})
            samples = json.loads((candidates / 'samples.json').read_text())
            if samples['checkpoint_sha256'] != checkpoint_sha:
                raise ValueError(f'{key} {name}: samples come from another checkpoint')
            real = [patch_dir / r['patch'] for r in real_crop_rows(patch_dir, name)]
            screened = root / name / 'screening.json'
            if not screened.exists():
                height, width = output_shape(settings['resolution'], settings.get('aspect', 1))
                blur = blur_threshold(real, (width, height), screening['blur_percentile'])
                rows = screen(samples['samples'], candidates, blur, screening)
                fallback = plan['smoke'] and not any(r['keep'] for r in rows)
                if fallback:  # a two-step smoke GAN makes noise; keep the plumbing testable
                    rows = [{**r, 'keep': True} for r in rows]
                write_json(screened, {'samples_sha256': sha256(candidates / 'samples.json'), 'settings': screening,
                                      'blur_threshold': blur, 'smoke_keep_all': fallback,
                                      'kept': sum(r['keep'] for r in rows), 'rows': rows})
            quality = root / name / 'quality.json'
            if not quality.exists():
                fakes = [candidates / r['image'] for r in samples['samples']]
                if len(real) < 4 or len(fakes) < 4:
                    result = {'skipped': f'needs at least four real crops and samples; have {len(real)} and {len(fakes)}'}
                else:
                    from .quality import measure
                    result = measure(fakes, real, device, s['seed'])
                write_json(quality, {'checkpoint_sha256': checkpoint_sha, **result})
            kept = json.loads(screened.read_text())['kept']; q = json.loads(quality.read_text())
            summary = (f"FID {q['fid']:.1f} (same-size real-vs-real {q['fid_floor']:.1f}, GAN {q['fid_gan_half']:.1f}), "
                       f"KIDx1000 {q['kid_x1000']:.1f}, near copies {q['memorisation']['near_copy_fraction']:.1%}"
                       if 'fid' in q else q['skipped'])
            print(f'GAN {key} {name}: kept {kept}/{len(samples["samples"])} samples; {summary}', flush=True)


def candidate_pool(directory, plan, key):
    """Screened-in GAN samples of every class for one subset: {id: row}."""
    root = resolve(directory) / 'gan' / key
    pool = {}
    for cid, name in enumerate(plan['names']):
        candidates = root / name / 'candidates'; screened = root / name / 'screening.json'
        if not screened.exists():
            raise FileNotFoundError(f'{rel(screened)} is missing; run detection_study.py gan first')
        bundle = json.loads(screened.read_text())
        if bundle['samples_sha256'] != sha256(candidates / 'samples.json'):
            raise ValueError(f'{rel(screened)} belongs to other samples')
        for i, row in enumerate(bundle['rows']):
            if not row['keep']:
                continue
            path = candidates / row['image']
            if sha256(path) != row['sha256']:
                raise ValueError(f'Generated sample changed: {rel(path)}')
            pool[f'{name}_{i:05d}'] = {'id': f'{name}_{i:05d}', 'path': rel(path), 'sha256': row['sha256'],
                                       'class_id': cid, 'class_name': name}
        if not any(r['class_id'] == cid for r in pool.values()):
            raise ValueError(f'{key} {name}: no generated sample passed screening')
    return pool


def real_crop_pool(directory, plan, key):
    """The real training crops of every class for one subset (the copy-paste control): {id: row}."""
    root = resolve(directory) / 'gan' / key
    s = plan['subsets'][key]; pool = {}
    for cid, name in enumerate(plan['names']):
        patch_dir, _ = ensure_patches(plan, root, s, name)
        manifest = json.loads((patch_dir / 'manifest.json').read_text())
        if sorted(m['export_stem'] for m in manifest['training_sources']) != sorted(s['stems']):
            raise ValueError(f'{name}: real crops come from another subset')
        for record in real_crop_rows(patch_dir, name):
            path = patch_dir / record['patch']
            if sha256(path) != record['sha256']:
                raise ValueError(f'Real crop changed: {rel(path)}')
            rid = f'real_{name}_{len(pool):06d}'
            pool[rid] = {'id': rid, 'path': rel(path), 'sha256': record['sha256'], 'class_id': cid, 'class_name': name}
        if not any(r['class_id'] == cid for r in pool.values()):
            raise ValueError(f'{key} {name}: no real crop to paste')
    return pool
