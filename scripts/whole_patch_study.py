"""Exploratory, pass-only composites labelled from the crop rule, without human review.

The label is the core of each pasted patch: the part the training crops filled with the annotated
box. A class whose GAN makes strips (crop rule strip_aspect, e.g. missing-rivet) is pasted as a run:
the box is cut into segments exactly as its training crops were (strip_segments), one patch per
segment, and the label is the whole run.

Each HQGAN arm names its candidate source: `candidates: gan` (the default: screened GAN samples) or
`candidates: real` (copy-paste control: the real training crops the GANs learned from). Both sources
fill the same placements (background, position, size), so arms of equal ratio differ only in the
pasted pixels.

Separate entry point preserves the original study's frozen implementation. No human approvals are
created. `run --finalize-test` evaluates the reserved test split once, after validation runs exist.
The previous version (v3, square patches only) is kept beside the study it produced:
results/studies/20261121_sutdv4relabel_long__wpskin-s0/whole_patch_study_v3_skin.py.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import cv2
import numpy as np
from PIL import Image
from augmentation.hqgan.data import crop_settings, margin_pixels, strip_segments
from augmentation.hqgan.model import output_shape
from detection_pipeline import rel, resolve, sha256, write_json
from study import runner
from study.augmentation import ReviewRequired, export_image, paste_patch
from study.data import identity
from study.gan import class_patch_dir, subset_gan_settings
from study.metrics import iou
from study.screening import require_screening

METHOD = 'exploratory_pass_only_patch_core_v4_strips_sources'
NOTE = ('Approximate boxes from the crop rule (the core of each pasted patch, or of a run of strip '
        'patches); screening-pass GAN candidates, or real training crops for the copy-paste control; '
        'automatic non-overlapping placements near a real box with a skin colour check; no human '
        'semantic, placement or composite review. Not manually annotated HQGAN results.')
SOURCES = ('gan', 'real')

# Placement near real boxes. Size is the square root of the area. On seed0_f10000, 73% of pairs of
# nearby real boxes pass the colour check against each other's surrounding skin. The looser dE 15 / 60%
# (90% of pairs) let cloud and tarmac through, and an anchor-only reach let small patches drift off the
# fuselage edge: 6 of 48 composites on the first review sheet were off the aircraft.
NEAR_SIZES = 1.5      # largest gap to the anchor box, in anchor box sizes and in patch sizes, whichever is smaller
SKIN_DELTA_E = 10.0   # CIE76 distance in Lab from the anchor's surrounding skin colour
SKIN_FRACTION = 0.7   # share of patch pixels that must be within SKIN_DELTA_E
ATTEMPTS = 500
# Screening flags a GAN sample as blurry below a fixed Laplacian variance (15). That threshold rejects
# 81% of real rivet strip crops and 53% of real scratch crops, so it kept only each GAN's sharpest
# outliers (50 of 400 rivet samples at 100% data). Instead, a sample flagged only for blur is used when
# it is at least as sharp as this percentile of the subset's own real crops of its class, measured the
# way screening measures samples (grey levels at the GAN's output size). Contrast, duplicate and
# integrity checks are unchanged.
BLUR_PERCENTILE = 5


def box_gap(a, b):
    """Edge-to-edge distance between two xyxy boxes; 0 when they touch or overlap."""
    dx = max(0, b[0] - a[2], a[0] - b[2])
    dy = max(0, b[1] - a[3], a[1] - b[3])
    return math.hypot(dx, dy)


def skin_reference(lab, anchor, boxes):
    """Median Lab colour of the band around the anchor box, leaving out every real box."""
    height, width = lab.shape[:2]
    pad = max(8, .5 * math.sqrt((anchor[2] - anchor[0]) * (anchor[3] - anchor[1])))
    mask = np.zeros((height, width), bool)
    mask[int(max(0, anchor[1] - pad)):int(min(height, anchor[3] + pad)),
         int(max(0, anchor[0] - pad)):int(min(width, anchor[2] + pad))] = True
    for b in boxes:
        mask[int(b[1]):math.ceil(b[3]), int(b[0]):math.ceil(b[2])] = False
    return np.median(lab[mask], 0) if mask.sum() >= 50 else None


def class_rules(payload, key):
    """Crop rule of each class's GAN for this subset, by class id."""
    seed = payload['subsets'][key]['seed']
    return {cid: crop_settings(subset_gan_settings(payload, seed, name)['crop'])
            for cid, name in enumerate(payload['names'])}


def layout(w, h, rule):
    """Pasted geometry of a w x h core under a crop rule, the inverse of the training crop.

    Returns (rect_w, rect_h, core_x, core_y, windows): the outer rectangle, the core's offset in it,
    and one window [x, y, w, h] per pasted patch (the segment plus its own margin, as cropped).
    None when the rule makes strips and the box is not one.
    """
    segments = strip_segments((0, 0, w, h), rule['strip_aspect']) if 'strip_aspect' in rule else [(0, 0, w, h)]
    if not segments:
        return None
    windows = []
    for sx1, sy1, sx2, sy2 in segments:
        mx, my = margin_pixels(sx2 - sx1, rule['margin']), margin_pixels(sy2 - sy1, rule['margin'])
        windows.append((sx1 - mx, sy1 - my, sx2 + mx, sy2 + my))
    ox, oy = -min(v[0] for v in windows), -min(v[1] for v in windows)
    rw, rh = max(v[2] for v in windows) + ox, max(v[3] for v in windows) + oy
    return rw, rh, ox, oy, [[v[0] + ox, v[1] + oy, v[2] - v[0], v[3] - v[1]] for v in windows]


def core_size(target, width, height, rule):
    """Pixel size of a real box used as a size exemplar; None if this class's GAN never trained on its shape."""
    w, h = round((target[3] - target[1]) * width), round((target[4] - target[2]) * height)
    if 'strip_aspect' in rule:
        return (w, h) if min(w, h) >= rule['min_box_side'] and layout(w, h, rule) else None
    return max(8, w), max(8, h)


def propose_skin_placements(records, rules, count, seed, lab_of=None):
    """Placements for count patches, classes in turn, each within NEAR_SIZES of a real box (an
    anchor) in its background, measured in the smaller of the anchor's and the patch's size, and
    on pixels matching the colour of the skin around that box. Sizes come from real boxes of the
    class that its GAN could have trained on. Independent of the candidates that will fill them.

    Images without boxes cannot anchor a patch. After ATTEMPTS failures the best near placement
    seen (most skin-coloured pixels) is used and counted as a fallback.
    Returns (placements, stats).
    """
    if lab_of is None:
        def lab_of(row):
            image = cv2.imread(str(resolve(row['image_path'])))
            return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    rng = np.random.default_rng(seed)
    anchored = [r for r in records if r['targets']]
    if not anchored:
        raise ReviewRequired('No background has a real box to place a patch near')
    classes = sorted(rules)
    exemplars = {c: [] for c in classes}
    for r in records:
        for t in r['targets']:
            if t[0] in rules and core_size(t, r['width'], r['height'], rules[t[0]]):
                exemplars[t[0]].append((t, r['width'], r['height']))
    if any(not v for v in exemplars.values()):
        raise ValueError('A class has no real box its GAN could have trained on')
    cache = {}
    stats = {'colour_rejections': 0, 'overlap_rejections': 0, 'distance_rejections': 0, 'size_rejections': 0,
             'fallbacks': 0, 'backgrounds_without_boxes': len(records) - len(anchored)}
    proposals = []
    for index in range(count):
        cid = classes[index % len(classes)]
        rule = rules[cid]
        found, best = None, None
        for _ in range(ATTEMPTS):
            background = anchored[int(rng.integers(len(anchored)))]
            width, height = background['width'], background['height']
            target, ew, eh = exemplars[cid][int(rng.integers(len(exemplars[cid])))]
            w, h = core_size(target, ew, eh, rule)
            rw, rh, ox, oy, windows = layout(w, h, rule)
            if rw > width - 4 or rh > height - 4:
                stats['size_rejections'] += 1
                continue
            boxes = [[t[1] * width, t[2] * height, t[3] * width, t[4] * height] for t in background['targets']]
            anchor_index = int(rng.integers(len(boxes)))
            anchor = boxes[anchor_index]
            reach = NEAR_SIZES * min(math.sqrt((anchor[2] - anchor[0]) * (anchor[3] - anchor[1])), math.sqrt(rw * rh))
            # Top-left corners whose rectangle can be within reach of the anchor, inside the frame.
            lo_x, hi_x = max(2, math.floor(anchor[0] - reach - rw)), min(width - rw - 2, math.ceil(anchor[2] + reach))
            lo_y, hi_y = max(2, math.floor(anchor[1] - reach - rh)), min(height - rh - 2, math.ceil(anchor[3] + reach))
            if lo_x > hi_x or lo_y > hi_y:
                stats['distance_rejections'] += 1
                continue
            x, y = int(rng.integers(lo_x, hi_x + 1)), int(rng.integers(lo_y, hi_y + 1))
            rect = [x, y, x + rw, y + rh]
            gap = box_gap(rect, anchor)
            if gap > reach:
                stats['distance_rejections'] += 1
                continue
            if any(iou(rect, b) > 0 for b in boxes):
                stats['overlap_rejections'] += 1
                continue
            stem = background['export_stem']
            if stem not in cache:
                cache[stem] = lab_of(background)
            lab = cache[stem]
            reference = skin_reference(lab, anchor, boxes)
            if reference is None:
                stats['colour_rejections'] += 1
                continue
            pixels = lab[y:y + rh, x:x + rw].reshape(-1, 3)
            skin = float((np.linalg.norm(pixels - reference, axis=1) < SKIN_DELTA_E).mean())
            placement = {'id': f'blend_{index:06d}', 'class_id': cid, 'background_stem': stem,
                         'background_sha256': background['image_sha256'],
                         'rectangle_xywh': [x, y, rw, rh], 'core_box_xywh': [x + ox, y + oy, w, h],
                         'segments_xywh': [[x + a, y + b, c, d] for a, b, c, d in windows],
                         'quarter_turn': bool(rule['canonical_orientation'] and h > w),
                         'anchor_box_index': anchor_index, 'anchor_gap_px': round(gap, 1),
                         'skin_fraction': round(skin, 3), 'fallback': False,
                         'approved': False, 'reviewer': '', 'placement_valid': False}
            if skin >= SKIN_FRACTION:
                found = placement
                break
            stats['colour_rejections'] += 1
            if best is None or skin > best['skin_fraction']:
                best = placement
        if found is None:
            if best is None:
                raise ReviewRequired('Cannot propose a placement near a real box; supply a reviewed placement manually')
            found = {**best, 'fallback': True}
            stats['fallbacks'] += 1
        proposals.append(found)
        if len(cache) > 64:
            cache.clear()
    return proposals, stats


def read(path):
    return json.loads(Path(path).read_text())


def sharpness(image):
    """Laplacian variance of the grey image, as study.screening computes it."""
    return float(cv2.Laplacian(np.asarray(image.convert('L')), cv2.CV_64F).var())


def blur_thresholds(source, payload, key):
    """Per class id: the BLUR_PERCENTILE of the subset's real training crops, resized as the GAN saw them."""
    seed, root, result = payload['subsets'][key]['seed'], source / 'gan' / key, {}
    for cid, name in enumerate(payload['names']):
        settings = subset_gan_settings(payload, seed, name)
        height, width = output_shape(settings['resolution'], settings.get('aspect', 1))
        directory = class_patch_dir(payload, root, name)
        values = []
        for record in read(directory / 'patches.json'):
            if record['class_id'] == cid:
                with Image.open(directory / record['patch']) as image:
                    values.append(sharpness(image.convert('RGB').resize((width, height), Image.Resampling.BILINEAR)))
        if not values:
            raise ValueError(f'{name}: no real crops to calibrate the blur check')
        result[cid] = float(np.percentile(values, BLUR_PERCENTILE))
    return result


def select_candidates(bundle, subset, names, blur=None):
    """Screening-pass candidates, plus (with blur thresholds) those flagged only as blurry that are
    as sharp as the class's real crops; those carry an automatic, recorded override reason."""
    if bundle['study_subset_identity'] != subset['identity'] or bundle.get('smoke'):
        raise ValueError('Candidate subset mismatch or smoke candidates')
    selected = {}
    hashes = {}
    for row in bundle['candidates']:
        receipt = row.get('screening', {})
        if receipt.get('outcome') != 'pass':
            cid = row.get('class_id')
            if not (blur is not None and receipt.get('outcome') == 'needs_review'
                    and receipt.get('reasons') == ['low_detail_or_blur'] and cid in blur
                    and receipt['metrics']['laplacian_variance'] >= blur[cid]):
                continue
            row = {**row, 'screening_override_reason': (
                f'automatic: Laplacian variance {receipt["metrics"]["laplacian_variance"]:.2f} >= {blur[cid]:.2f}, '
                f'the {BLUR_PERCENTILE}th percentile of the real {row["class_name"]} crops in this subset')}
        require_screening(row, 'candidates', subset['identity'])
        if row['id'] in selected:
            raise ValueError('Duplicate candidate ID')
        cid = row['class_id']
        if not isinstance(cid, int) or not 0 <= cid < len(names) or names[cid] != row['class_name']:
            raise ValueError('Invalid candidate class')
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Candidate image changed')
        checkpoint = row['checkpoint']
        if checkpoint not in hashes:
            hashes[checkpoint] = sha256(checkpoint)
        if hashes[checkpoint] != row['checkpoint_sha256']:
            raise ValueError('Candidate checkpoint changed')
        selected[row['id']] = row
    if {r['class_id'] for r in selected.values()} != set(range(len(names))):
        raise ValueError('Every class needs at least one screening-pass candidate')
    return selected


def real_crops(source, payload, key, rules):
    """The real training crops of every class for this subset (the copy-paste control's candidates)."""
    root = source / 'gan' / key
    selected = {}
    for cid, name in enumerate(payload['names']):
        directory = class_patch_dir(payload, root, name)
        manifest = read(directory / 'manifest.json')
        if crop_settings(manifest['crop']) != rules[cid]:
            raise ValueError(f'{name}: real crops were exported with another crop rule than its GAN')
        if manifest['training_sources'] and sorted(s['export_stem'] for s in manifest['training_sources']) != sorted(payload['subsets'][key]['stems']):
            raise ValueError(f'{name}: real crops come from another subset')
        for record in read(directory / 'patches.json'):
            if record['class_id'] != cid:
                continue
            path = directory / record['patch']
            row = {'id': f'real_{name}_{len(selected):06d}', 'path': rel(path), 'sha256': record['sha256'],
                   'class_id': cid, 'class_name': name, 'crop_record': record}
            if sha256(path) != row['sha256']:
                raise ValueError('Real crop changed: ' + row['path'])
            selected[row['id']] = row
    if {r['class_id'] for r in selected.values()} != set(range(len(payload['names']))):
        raise ValueError('Every class needs at least one real crop')
    return selected


def assign(placements, candidates, seed):
    """Candidate IDs for every pasted patch: each class's candidates in a seeded random order, cycled."""
    rng = np.random.default_rng(seed)
    pools = {}
    for cid in sorted({c['class_id'] for c in candidates.values()}):
        ids = sorted(k for k, c in candidates.items() if c['class_id'] == cid)
        pools[cid] = [ids[i] for i in rng.permutation(len(ids))]
    used = {cid: 0 for cid in pools}
    result = []
    for p in placements:
        ids = []
        for _ in p['segments_xywh']:
            pool = pools[p['class_id']]
            ids.append(pool[used[p['class_id']] % len(pool)])
            used[p['class_id']] += 1
        result.append(ids)
    return result


def verify_records(rows):
    for row in rows:
        if sha256(row['image_path']) != row['image_sha256'] or sha256(row['label_path']) != row['export_label_sha256']:
            raise ValueError('Image or label changed: ' + row['export_stem'])


def arm_source(arm):
    source = arm.get('candidates', 'gan')
    if source not in SOURCES:
        raise ValueError(f'Unknown candidate source {source!r}; use one of {SOURCES}')
    return source


def composite_counts(payload, n_real):
    counts = {}
    for arm in payload['config']['arms'].values():
        if arm['kind'] == 'hqgan':
            kind = arm_source(arm)
            counts[kind] = max(counts.get(kind, 0), math.ceil(n_real * arm['synthetic_ratio']))
    return counts


def make_composites(source, output, payload, key):
    """Placements once per subset, then one composite pool per candidate source used by an arm."""
    subset = payload['subsets'][key]
    real = runner.subset_records(payload, key)
    verify_records(real)
    rules = class_rules(payload, key)
    counts = composite_counts(payload, len(real))
    directory = output / 'whole_patch' / key
    placement_file = directory / 'placements.json'
    placement_inputs = {'method': METHOD, 'source_plan': payload['plan_identity'], 'subset_identity': subset['identity'],
                        'count': max(counts.values()), 'rules': {str(k): v for k, v in rules.items()},
                        'script_sha256': sha256(__file__)}
    if placement_file.exists() and read(placement_file)['inputs'] == placement_inputs:
        placements = read(placement_file)['placements']
    else:
        if placement_file.exists():
            raise ValueError('Placement inputs changed; use a new output directory')
        directory.mkdir(parents=True, exist_ok=True)
        placements, stats = propose_skin_placements(real, rules, placement_inputs['count'], subset['seed'])
        print(f'{key}: placements {stats}', flush=True)
        write_json(placement_file, {'inputs': placement_inputs, 'stats': stats, 'placements': placements})
    results = {}
    for kind, count in counts.items():
        if kind == 'gan':
            queue = source / 'gan' / key / 'candidates_review.json'
            blur = blur_thresholds(source, payload, key)
            candidates = select_candidates(read(queue), subset, payload['names'], blur)
            pool_hash = identity([sha256(queue), blur, sorted(candidates)])
        else:
            blur = None
            candidates = real_crops(source, payload, key, rules)
            pool_hash = identity(sorted((k, v['sha256']) for k, v in candidates.items()))
        manifest = directory / kind / 'manifest.json'
        inputs = {**placement_inputs, 'source': kind, 'count': count, 'pool_identity': pool_hash,
                  'placements_sha256': sha256(placement_file)}
        if manifest.exists():
            cached = read(manifest)
            if cached['inputs'] != inputs:
                raise ValueError('Preparation inputs changed; use a new output directory')
            verify_records(cached['records'])
            results[kind] = cached
            continue
        backgrounds = {r['export_stem']: r for r in real}
        chosen = assign(placements[:count], candidates, subset['seed'] + (0 if kind == 'gan' else 1))
        records = []
        for i, (placement, ids) in enumerate(zip(placements[:count], chosen)):
            bg = backgrounds[placement['background_stem']]
            x, y, w, h = placement['rectangle_xywh']
            cx, cy, cw, ch = placement['core_box_xywh']
            image = cv2.imread(str(resolve(bg['image_path'])))
            if image is None:
                raise ValueError('Unreadable background')
            for window, cand in zip(placement['segments_xywh'], ids):
                patch = cv2.imread(str(resolve(candidates[cand]['path'])))
                if patch is None:
                    raise ValueError('Unreadable candidate')
                image = paste_patch(image, patch, {'rectangle_xywh': window, 'quarter_turn': placement['quarter_turn']})
            box = [placement['class_id'], cx / bg['width'], cy / bg['height'],
                   (cx + cw) / bg['width'], (cy + ch) / bg['height']]
            provenance = {'method': METHOD, 'quality': NOTE, 'human_reviewed': False, 'candidate_source': kind,
                          'defect_box_xyxy': [(cx - x) / w, (cy - y) / h, (cx + cw - x) / w, (cy + ch - y) / h],
                          'candidates': [candidates[c] for c in ids],
                          'placement': placement, 'study_subset_identity': subset['identity']}
            stem = f'{kind}_patch_' + identity([inputs, placement['id'], ids])[:24]
            records.append(export_image(directory / kind, stem, image, bg['targets'] + [box], bg, provenance))
            if i % 50 == 0 or i + 1 == count:
                print(f'{key} {kind}: blended {i + 1}/{count}', flush=True)
        pool_by_class = {name: sum(c['class_id'] == cid for c in candidates.values()) for cid, name in enumerate(payload['names'])}
        print(f'{key} {kind}: candidate pool {pool_by_class}', flush=True)
        results[kind] = {'inputs': inputs, 'pool_size': len(candidates), 'pool_by_class': pool_by_class,
                         'blur_thresholds': {payload['names'][c]: t for c, t in blur.items()} if blur else None,
                         'records': records, 'quality': NOTE, 'human_reviewed': False}
        write_json(manifest, results[kind])
    return results


def prepare(source, output, seed):
    source = resolve(source)
    # Naming convention: a derived study is <parent>__wp-s<seed>, next to its parent.
    output = resolve(output) if output else source.with_name(f'{source.name}__wp-s{seed}')
    if source == output:
        raise ValueError('Use a separate exploratory output directory')
    payload = runner.load_plan(source)
    if payload['smoke']:
        raise ValueError('Cannot use smoke studies')
    keys = [k for k, s in payload['subsets'].items() if s['seed'] == seed]
    if not keys:
        raise ValueError('Seed not in source study')
    if (output / 'plan.json').exists():
        existing = runner.load_plan(output)
        validate_extension(output, existing)
        if existing['whole_patch']['source_plan_identity'] != payload['plan_identity'] or existing['config']['seeds'] != [seed]:
            raise ValueError('Existing exploratory study has different inputs')
        return
    arms = {k: v for k, v in payload['config']['arms'].items() if v['kind'] == 'hqgan'}
    if not arms:
        raise ValueError('The source study has no HQGAN arms')
    kinds = {arm_source(a) for a in arms.values()}
    # Check every candidate pool before creating any composites.
    for key in keys:
        if 'gan' in kinds:
            select_candidates(read(source / 'gan' / key / 'candidates_review.json'), payload['subsets'][key],
                              payload['names'], blur_thresholds(source, payload, key))
        if 'real' in kinds:
            real_crops(source, payload, key, class_rules(payload, key))
    manifests = {}
    for key in keys:
        make_composites(source, output, payload, key)
        for kind in sorted(kinds):
            manifests[f'{key}/{kind}'] = sha256(output / 'whole_patch' / key / kind / 'manifest.json')
    derived = copy.deepcopy(payload)
    derived.pop('plan_identity')
    derived['config']['seeds'] = [seed]
    derived['config']['arms'] = arms
    derived['subsets'] = {k: derived['subsets'][k] for k in keys}
    derived['jobs'] = [j for j in derived['jobs'] if j['subset'] in keys and j['arm'] in arms]
    derived['counts']['quality'] = NOTE
    derived['whole_patch'] = {'method': METHOD, 'note': NOTE, 'source_study': rel(source),
                             'source_plan_identity': payload['plan_identity'],
                             'script_sha256': sha256(__file__), 'manifest_hashes': manifests}
    derived['plan_identity'] = identity(derived)
    write_json(output / 'plan.json', derived)
    write_json(output / 'status.json', {j['id']: {'status': 'pending'} for j in derived['jobs']})
    (output / 'README.md').write_text('# Exploratory whole-patch study\n\n' + NOTE +
        '\n\nUse scripts/whole_patch_study.py run for this study. Original review approvals are unchanged.\n')
    print(f'Prepared {len(derived["jobs"])} exploratory detector jobs at {output}', flush=True)


def validate_extension(directory, payload):
    extension = payload.get('whole_patch', {})
    if extension.get('method') != METHOD or extension.get('script_sha256') != sha256(__file__):
        raise ValueError('Exploratory script changed or wrong study type')
    for name, expected in extension['manifest_hashes'].items():
        if sha256(directory / 'whole_patch' / name / 'manifest.json') != expected:
            raise ValueError('Exploratory composite manifest changed')


def whole_patch_records(directory, payload, job):
    """Real images plus the arm's composites: a prefix of a fixed, seeded order of placements, so a
    smaller ratio is nested in a larger one and GAN and real arms of equal ratio share placements."""
    validate_extension(directory, payload)
    arm = payload['config']['arms'][job['arm']]
    real = runner.subset_records(payload, job['subset'])
    records = read(directory / 'whole_patch' / job['subset'] / arm_source(arm) / 'manifest.json')['records']
    count = math.ceil(len(real) * arm['synthetic_ratio'])
    records = sorted(records, key=lambda r: identity([job['seed'], r['augmentation']['placement']['id']]))
    if len(records) < count:
        raise ValueError('Insufficient distinct composites for requested ratio')
    records = records[:count]
    verify_records(real + records)
    return real + records, len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--source', required=True)
    p.add_argument('--output', help='Default: <source>__wp-s<seed> next to the source study')
    p.add_argument('--seed', type=int, default=0)
    p = commands.add_parser('run')
    p.add_argument('--study', required=True)
    p.add_argument('--device', default='auto', help='auto (a CUDA GPU if PyTorch can use one, else the CPU), cpu, or cuda:0')
    p.add_argument('--models', nargs='+')
    p.add_argument('--arms', nargs='+')
    p.add_argument('--limit-jobs', type=int)
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--finalize-test', action='store_true',
                   help='Evaluate the reserved test split with the trained cells; once, after the analysis is fixed')
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.source, args.output, args.seed)
        return 0
    directory = resolve(args.study)
    payload = runner.load_plan(directory)
    validate_extension(directory, payload)
    if args.limit_jobs is not None and args.limit_jobs < 1:
        parser.error('--limit-jobs must be positive')
    for selected, available in [(args.models, payload['config']['models']), (args.arms, payload['config']['arms'])]:
        if selected and not set(selected) <= set(available):
            parser.error('Unknown model or arm')
    # Local process adapter only: reviewed study implementation stays untouched.
    original = runner.train_records
    try:
        runner.train_records = whole_patch_records
        states = runner.run(directory, args.device, args.models, args.arms, args.limit_jobs, args.retry_failed,
                            finalize=args.finalize_test)
    finally:
        runner.train_records = original
    from study.report import report
    print('Exploratory report:', report(directory), flush=True)
    return int(any(s['status'] == 'failed' for s in states.values()))


if __name__ == '__main__':
    raise SystemExit(main())
