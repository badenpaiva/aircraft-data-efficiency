"""Re-score saved validation predictions at looser IoU thresholds and class-agnostically.

Usage: python tools/rescore_iou.py STUDY_DIR [STUDY_DIR ...]
Mirrors study.metrics.coco_metrics (pycocotools, maxDets 300, original-resolution boxes).
"""
import contextlib, io, json, sys
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

THRESHOLDS = [0.1, 0.3, 0.5]


def evaluate(records, predictions, names, agnostic):
    data = {'info': {}, 'images': [], 'annotations': [],
            'categories': [{'id': i + 1, 'name': n} for i, n in enumerate(names)]}
    dets, aid = [], 1
    for iid, r in enumerate(records, 1):
        w, h = r['width'], r['height']
        data['images'].append({'id': iid, 'width': w, 'height': h})
        for c, x1, y1, x2, y2 in r['targets']:
            b = [x1 * w, y1 * h, (x2 - x1) * w, (y2 - y1) * h]
            data['annotations'].append({'id': aid, 'image_id': iid, 'category_id': c + 1, 'bbox': b,
                                        'area': b[2] * b[3], 'iscrowd': 0}); aid += 1
        for c, s, x1, y1, x2, y2 in predictions[r['export_stem']]:
            dets.append({'image_id': iid, 'category_id': int(c) + 1, 'score': s,
                         'bbox': [x1 * w, y1 * h, max(0, x2 - x1) * w, max(0, y2 - y1) * h]})
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(); gt.dataset = data; gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(dets), 'bbox')
        ev.params.iouThrs = np.array(THRESHOLDS); ev.params.maxDets = [1, 10, 300]
        ev.params.useCats = 0 if agnostic else 1
        ev.evaluate(); ev.accumulate()
    p, rc = ev.eval['precision'], ev.eval['recall']  # [iou, recall, class, area, maxdet]
    valid = lambda x: float(x[x >= 0].mean()) if (x >= 0).any() else float('nan')
    out = {'AP': [valid(p[t, :, :, 0, -1]) for t in range(len(THRESHOLDS))],
           'AR': [valid(rc[t, :, 0, -1]) for t in range(len(THRESHOLDS))]}
    if not agnostic:
        out['class'] = {n: [valid(p[t, :, i, 0, -1]) for t in range(len(THRESHOLDS))] for i, n in enumerate(names)}
    return out


for study in map(Path, sys.argv[1:]):
    plan = json.loads((study / 'plan.json').read_text())
    val = [r for r in plan['records'] if r['split'] == 'val']
    for run in sorted((study / 'runs').iterdir()):
        pred_file = run / 'val' / 'predictions.json'
        if not pred_file.exists():
            continue
        preds = json.loads(pred_file.read_text())
        cls, agn = evaluate(val, preds, plan['names'], False), evaluate(val, preds, plan['names'], True)
        fmt = lambda v: ' '.join(f'{x:.3f}' for x in v)
        print(f'{study.name}/{run.name}')
        print(f'  mAP  @IoU {THRESHOLDS}: {fmt(cls["AP"])}   | AR: {fmt(cls["AR"])}')
        print(f'  class-agnostic AP:        {fmt(agn["AP"])}')
        for n, v in cls['class'].items():
            print(f'    {n:14} AP: {fmt(v)}')
