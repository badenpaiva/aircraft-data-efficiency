"""HQGAN and copy-paste composites: patches pasted near real defects on aircraft skin, labelled by the crop rule.

The label is the core of each pasted patch: the part that the training crops filled with the annotated
box. A class whose GAN makes strips (crop rule strip_aspect, e.g. missing-rivet) is pasted as a run: the
box is cut into segments exactly as its training crops were (strip_segments), one patch per segment, and
the label is the whole run.

Arms of kind `hqgan` paste screened GAN samples; arms of kind `copypaste` paste the real training crops
the GANs learned from. Placements are proposed once per subset and shared, so an HQGAN arm and a
copy-paste arm of equal ratio differ only in the pasted pixels, and a smaller ratio uses the first part
of the same placement order. No human review: placements, candidates and labels are automatic.

In <study>/augmentation/<subset>/: placements.json, then <kind>/manifest.json with the composites
(sized for the largest ratio of that kind) and <kind>/sheet.jpg, a review sheet of 48 of them.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from detection_pipeline import rel, resolve, sha256, write_json
from augmentation.hqgan.data import crop_settings, margin_pixels, strip_segments
from .augmentation import export_image, paste_patch
from .data import identity, subset_records
from .gan import candidate_pool, real_crop_pool, subset_gan_settings
from .metrics import iou

METHOD = 'skin_placement_crop_rule_labels_v5'
NOTE = ('Automatic boxes from the crop rule (the core of each pasted patch, or of a run of strip patches); '
        'screened GAN samples, or real training crops for the copy-paste control; non-overlapping placements '
        'near a real box with a skin colour check; no human review.')
KINDS = ('hqgan', 'copypaste')

# Placement near real boxes. Size is the square root of the area. On seed0_f10000, 73% of pairs of nearby
# real boxes pass the colour check against each other's surrounding skin. The looser dE 15 / 60% (90% of
# pairs) let cloud and tarmac through, and an anchor-only reach let small patches drift off the fuselage
# edge: 6 of 48 composites on the first review sheet were off the aircraft.
NEAR_SIZES = 1.5      # largest gap to the anchor box, in anchor box sizes and in patch sizes, whichever is smaller
SKIN_DELTA_E = 10.0   # CIE76 distance in Lab from the anchor's surrounding skin colour
SKIN_FRACTION = 0.7   # share of patch pixels that must be within SKIN_DELTA_E
ATTEMPTS = 500


def box_gap(a, b):
    """Edge-to-edge distance between two xyxy boxes; 0 when they touch or overlap."""
    return math.hypot(max(0, b[0] - a[2], a[0] - b[2]), max(0, b[1] - a[3], a[1] - b[3]))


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


def class_rules(plan, key):
    """Crop rule of each class's GAN for this subset, by class id."""
    seed = plan['subsets'][key]['seed']
    return {cid: crop_settings(subset_gan_settings(plan, seed, name)['crop']) for cid, name in enumerate(plan['names'])}


def layout(w, h, rule):
    """Pasted geometry of a w x h core under a crop rule, the inverse of the training crop.

    Returns (rect_w, rect_h, core_x, core_y, windows): the outer rectangle, the core's offset in it, and
    one window [x, y, w, h] per pasted patch (the segment plus its own margin, as cropped). None when the
    rule makes strips and the box is not one.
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
    """Placements for count patches, classes in turn, each within NEAR_SIZES of a real box (an anchor) in
    its background, measured in the smaller of the anchor's and the patch's size, and on pixels matching
    the colour of the skin around that box. Sizes come from real boxes of the class that its GAN could
    have trained on. Independent of the candidates that will fill them.

    Images without boxes cannot anchor a patch. After ATTEMPTS failures the best near placement seen
    (most skin-coloured pixels) is used and counted as a fallback. Returns (placements, stats).
    """
    if lab_of is None:
        def lab_of(row):
            image = cv2.imread(str(resolve(row['image_path'])))
            return cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    rng = np.random.default_rng(seed)
    anchored = [r for r in records if r['targets']]
    if not anchored:
        raise ValueError('No background has a real box to place a patch near')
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
                         'skin_fraction': round(skin, 3), 'fallback': False}
            if skin >= SKIN_FRACTION:
                found = placement
                break
            stats['colour_rejections'] += 1
            if best is None or skin > best['skin_fraction']:
                best = placement
        if found is None:
            if best is None:
                raise ValueError('Cannot propose a placement near a real box')
            found = {**best, 'fallback': True}
            stats['fallbacks'] += 1
        proposals.append(found)
        if len(cache) > 64:
            cache.clear()
    return proposals, stats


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


def pool_sizes(plan, n_real):
    """Composites needed per kind: the largest ratio of that kind's arms, times the real images."""
    counts = {}
    for arm in plan['config']['arms'].values():
        if arm['kind'] in KINDS:
            counts[arm['kind']] = max(counts.get(arm['kind'], 0), math.ceil(n_real * arm['synthetic_ratio']))
    return counts


def placements_for(directory, plan, key):
    """The subset's shared placements, proposed once and then read back."""
    subset = plan['subsets'][key]
    real = subset_records(plan, key)
    rules = class_rules(plan, key)
    inputs = {'method': METHOD, 'plan_identity': plan['plan_identity'], 'subset_identity': subset['identity'],
              'count': max(pool_sizes(plan, len(real)).values()), 'rules': {str(k): v for k, v in rules.items()}}
    path = resolve(directory) / 'augmentation' / key / 'placements.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved['inputs'] != inputs:
            raise ValueError(f'{rel(path)} was made for other inputs')
        return saved['placements'], path
    verify_records(real)
    placements, stats = propose_skin_placements(real, rules, inputs['count'], subset['seed'])
    print(f'{key}: placements {stats}', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {'inputs': inputs, 'stats': stats, 'placements': placements})
    return placements, path


def ensure_composites(directory, plan, key, kind):
    """Composites of one kind for one subset, built once (deterministic) and verified on every read."""
    if kind not in KINDS:
        raise ValueError(f'Unknown composite kind {kind!r}')
    directory = resolve(directory)
    subset = plan['subsets'][key]
    real = subset_records(plan, key)
    count = pool_sizes(plan, len(real))[kind]
    placements, placement_file = placements_for(directory, plan, key)
    candidates = candidate_pool(directory, plan, key) if kind == 'hqgan' else real_crop_pool(directory, plan, key)
    inputs = {'method': METHOD, 'plan_identity': plan['plan_identity'], 'subset_identity': subset['identity'],
              'kind': kind, 'count': count, 'placements_sha256': sha256(placement_file),
              'pool_identity': identity(sorted((k, v['sha256']) for k, v in candidates.items()))}
    output = directory / 'augmentation' / key / kind
    manifest = output / 'manifest.json'
    if manifest.exists():
        cached = json.loads(manifest.read_text())
        if cached['inputs'] != inputs:
            raise ValueError(f'{rel(manifest)} was made for other inputs; plan a new study')
        verify_records(cached['records'])
        return cached
    if output.exists():  # an interrupted build: keep it for inspection and build again
        attempt = 1
        while output.with_name(f'{kind}_incomplete_{attempt}').exists():
            attempt += 1
        output.rename(output.with_name(f'{kind}_incomplete_{attempt}'))
    backgrounds = {r['export_stem']: r for r in real}
    chosen = assign(placements[:count], candidates, subset['seed'] + (0 if kind == 'hqgan' else 1))
    records = []
    for i, (placement, ids) in enumerate(zip(placements[:count], chosen)):
        bg = backgrounds[placement['background_stem']]
        x, y, w, h = placement['rectangle_xywh']
        cx, cy, cw, ch = placement['core_box_xywh']
        image = cv2.imread(str(resolve(bg['image_path'])))
        if image is None:
            raise ValueError('Unreadable background ' + bg['image_path'])
        for window, cand in zip(placement['segments_xywh'], ids):
            patch = cv2.imread(str(resolve(candidates[cand]['path'])))
            if patch is None:
                raise ValueError('Unreadable candidate ' + candidates[cand]['path'])
            image = paste_patch(image, patch, {'rectangle_xywh': window, 'quarter_turn': placement['quarter_turn']})
        box = [placement['class_id'], cx / bg['width'], cy / bg['height'], (cx + cw) / bg['width'], (cy + ch) / bg['height']]
        provenance = {'method': METHOD, 'note': NOTE, 'kind': kind,
                      'candidates': [candidates[c] for c in ids], 'placement': placement,
                      'study_subset_identity': subset['identity']}
        stem = f'{kind}_' + identity([inputs, placement['id'], ids])[:24]
        records.append(export_image(output, stem, image, bg['targets'] + [box], bg, provenance))
        if i % 100 == 0 or i + 1 == count:
            print(f'{key} {kind}: pasted {i + 1}/{count}', flush=True)
    pool_by_class = {name: sum(c['class_id'] == cid for c in candidates.values()) for cid, name in enumerate(plan['names'])}
    result = {'inputs': inputs, 'pool_by_class': pool_by_class, 'note': NOTE, 'records': records}
    write_sheet(records, plan['names'], output / 'sheet.jpg', subset['seed'])
    write_json(manifest, result)
    print(f'{key} {kind}: {count} composites from candidate pool {pool_by_class}; review sheet {rel(output / "sheet.jpg")}', flush=True)
    return result


def composite_records(directory, plan, job):
    """Real images plus the arm's composites: a prefix of a fixed, seeded order of placements, so a
    smaller ratio is nested in a larger one and HQGAN and copy-paste arms of equal ratio share placements."""
    arm = plan['config']['arms'][job['arm']]
    real = subset_records(plan, job['subset'])
    records = ensure_composites(directory, plan, job['subset'], arm['kind'])['records']
    count = math.ceil(len(real) * arm['synthetic_ratio'])
    records = sorted(records, key=lambda r: identity([job['seed'], r['augmentation']['placement']['id']]))
    if len(records) < count:
        raise ValueError('Fewer composites than the arm needs')
    verify_records(real)
    return real + records[:count], count


def write_sheet(records, names, path, seed, count=48, columns=8, tile=160):
    """A grid of zoomed views around randomly chosen pasted boxes, outlined in red, for a quick look."""
    rng = np.random.default_rng(seed)
    chosen = [records[i] for i in rng.choice(len(records), min(count, len(records)), replace=False)]
    rows = math.ceil(len(chosen) / columns)
    sheet = Image.new('RGB', (columns * tile, rows * (tile + 14)), 'white')
    draw_sheet = ImageDraw.Draw(sheet)
    for i, r in enumerate(chosen):
        c, x1, y1, x2, y2 = r['targets'][-1]
        with Image.open(resolve(r['image_path'])) as image:
            image = image.convert('RGB')
        W, H = image.size
        bx1, by1, bx2, by2 = x1 * W, y1 * H, x2 * W, y2 * H
        side = max(bx2 - bx1, by2 - by1) * 3 + 20
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        window = [max(0, cx - side / 2), max(0, cy - side / 2), min(W, cx + side / 2), min(H, cy + side / 2)]
        view = image.crop(tuple(int(v) for v in window))
        scale = tile / max(view.size)
        view = view.resize((max(1, int(view.width * scale)), max(1, int(view.height * scale))))
        ImageDraw.Draw(view).rectangle([(bx1 - window[0]) * scale, (by1 - window[1]) * scale,
                                        (bx2 - window[0]) * scale, (by2 - window[1]) * scale], outline='red', width=2)
        ox, oy = (i % columns) * tile, (i // columns) * (tile + 14)
        sheet.paste(view, (ox, oy))
        draw_sheet.text((ox + 2, oy + tile), names[int(c)], fill='black')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)
