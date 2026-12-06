"""Paired image bootstrap of AP50 differences between detector runs scored on the same images.

Each run's saved predictions are matched to ground truth once, COCO style (score order, best unmatched
box at IoU >= 0.5, 300 detections per image and class, 101 recall points), which reproduces pycocotools
AP50 (checked against metrics.json). Images are then resampled with replacement, the same draw for every
run, and AP50 is recomputed from the fixed matches. Pooled comparisons average the differences of several
run pairs (for example over seeds) within each draw. This captures image-sampling noise only, not
run-to-run training noise; the seed-level tests in study.report cover that.
"""
import json

import numpy as np

from detection_pipeline import resolve

REC = np.linspace(0, 1, 101)


def box_iou(a, b):
    """IoU matrix between xyxy arrays a (n,4) and b (m,4)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: np.clip(z[:, 2] - z[:, 0], 0, None) * np.clip(z[:, 3] - z[:, 1], 0, None)
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def match(records, predictions, n_classes, threshold=0.5, max_det=300):
    """Per class: detections sorted by score with their image index and TP flag, and GT counts per image."""
    out = []
    for c in range(n_classes):
        scores, tps, images, gt_counts = [], [], [], np.zeros(len(records))
        for i, r in enumerate(records):
            w, h = r['width'], r['height']
            gt = np.array([[t[1] * w, t[2] * h, t[3] * w, t[4] * h] for t in r['targets'] if t[0] == c]).reshape(-1, 4)
            dt = [d for d in predictions.get(r['export_stem'], []) if int(d[0]) == c]
            dt.sort(key=lambda d: -d[1])
            dt = dt[:max_det]
            gt_counts[i] = len(gt)
            if not dt:
                continue
            boxes = np.array([[d[2] * w, d[3] * h, d[4] * w, d[5] * h] for d in dt])
            used = np.zeros(len(gt), bool)
            ious = box_iou(boxes, gt) if len(gt) else np.zeros((len(dt), 0))
            for k, d in enumerate(dt):
                best, m = min(threshold, 1 - 1e-10), -1
                for g in range(len(gt)):
                    if used[g] or ious[k, g] < best:
                        continue
                    best, m = ious[k, g], g
                if m >= 0:
                    used[m] = True
                scores.append(d[1]); tps.append(m >= 0); images.append(i)
        order = np.argsort(-np.array(scores, float), kind='mergesort')
        out.append({'tp': np.array(tps, float)[order], 'image': np.array(images, int)[order], 'gt': gt_counts})
    return out


def ap_from_weights(m, weights):
    """AP50 for each row of image weights (B, n_images); NaN where the class has no ground truth."""
    n_gt = weights @ m['gt']
    result = np.full(len(weights), np.nan)
    if len(m['tp']) == 0:
        return np.where(n_gt > 0, 0.0, np.nan)
    w = weights[:, m['image']]
    tp = np.cumsum(w * m['tp'], axis=1); fp = np.cumsum(w * (1 - m['tp']), axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        recall = tp / n_gt[:, None]
        precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
    precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    for b in range(len(weights)):
        if n_gt[b] <= 0:
            continue
        idx = np.searchsorted(recall[b], REC, side='left')
        q = np.zeros(len(REC)); ok = idx < recall.shape[1]
        q[ok] = precision[b, idx[ok]]
        result[b] = q.mean()
    return result


def class_aps(matches, weights):
    return np.stack([ap_from_weights(m, weights) for m in matches], axis=1)  # (B, classes)


def run_matches(run, records, n_classes, split):
    """Matches of one run directory's saved predictions, checked against its metrics.json."""
    predictions = json.loads((resolve(run) / split / 'predictions.json').read_text())
    if set(predictions) - {r['export_stem'] for r in records}:
        raise ValueError(f'{run}: predictions for images outside the {split} set')
    matches = match(records, predictions, n_classes)
    point = class_aps(matches, np.ones((1, len(records))))[0]
    saved = json.loads((resolve(run) / split / 'metrics.json').read_text())['per_class']
    for value, row in zip(point, saved):
        if row['ap50'] is not None and abs(value - row['ap50']) > 0.002:
            raise ValueError(f'{run}: AP50 {value:.4f} for {row["name"]} differs from metrics.json {row["ap50"]:.4f}')
    return matches


class Bootstrap:
    """One fixed set of image resamples, shared by every run so that differences are paired."""

    def __init__(self, records, n_classes, split, samples=2000, seed=1234):
        self.records, self.n_classes, self.split = records, n_classes, split
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(len(records), np.full(len(records), 1 / len(records)), size=samples).astype(float)
        self.cache = {}

    def class_aps(self, run):
        """(point estimate per class, bootstrap draws x classes) for one run directory."""
        if run not in self.cache:
            matches = run_matches(run, self.records, self.n_classes, self.split)
            self.cache[run] = (class_aps(matches, np.ones((1, len(self.records))))[0], class_aps(matches, self.weights))
        return self.cache[run]

    def compare(self, pairs):
        """Mean AP50 difference b - a over (a, b) run pairs: point, 95% interval and two-sided p, for mAP50
        and each class (class index -> values)."""
        point = np.mean([self.class_aps(b)[0] - self.class_aps(a)[0] for a, b in pairs], axis=0)
        draws = np.mean([self.class_aps(b)[1] - self.class_aps(a)[1] for a, b in pairs], axis=0)
        out = {}
        for key, value, dist in [('map50', float(np.nanmean(point)), np.nanmean(draws, axis=1))] +                 [(i, float(point[i]), draws[:, i]) for i in range(self.n_classes)]:
            lo, hi = np.nanpercentile(dist, [2.5, 97.5])
            out[key] = {'difference': value, 'ci95': [float(lo), float(hi)],
                        'p_two_sided': float(min(1.0, 2 * min(np.mean(dist <= 0), np.mean(dist >= 0))))}
        return out
