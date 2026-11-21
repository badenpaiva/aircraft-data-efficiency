#!/usr/bin/env python3
"""Real-label cleanup through CVAT (see docs/labeling_guide.md).

export: split the raw COCO source into CVAT batches by capture unit, preloaded with
        the existing boxes and automatic flags. Raw data is never modified.
merge:  read the CVAT for images 1.1 exports back and write a new, versioned COCO
        source (Roboflow layout) under data/raw for tools/prepare_detection.py.
"""
import argparse
import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZIP_DEFLATED

import yaml

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('train', 'valid', 'test')
CLASSES = ('missing-rivet', 'rust', 'scratch')
STATUSES = ('todo', 'done', 'unsure', 'discard')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def unit_of(name, patterns):
    for pattern in patterns:
        m = re.match(pattern, name)
        if m:
            return m.group('unit') or 'series'
    raise ValueError(f'No capture-unit pattern matches {name}')


def iou(a, b):
    ix = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def load_source(config_path, source):
    config = yaml.safe_load((ROOT / config_path).read_text())
    spec = config['datasets']['sources'][source]
    folder = ROOT / spec['path']
    images = []
    for split in SPLITS:
        data = json.loads((folder / split / '_annotations.coco.json').read_text(encoding='utf-8-sig'))
        cats = {c['id']: spec['class_map'].get(c['name']) for c in data['categories']}
        boxes = defaultdict(list)
        for a in data['annotations']:
            if cats[a['category_id']] not in CLASSES:
                raise ValueError(f'Unmapped class in {split}: {a}')
            boxes[a['image_id']].append((cats[a['category_id']], a['bbox']))
        for im in data['images']:
            images.append({'split': split, 'file': im['file_name'], 'path': folder / split / im['file_name'],
                           'width': im['width'], 'height': im['height'], 'boxes': boxes[im['id']],
                           'unit': unit_of(im['file_name'], spec['capture_unit_patterns'])})
    return images


def add_flags(units):
    for frames in units.values():
        previous = None
        for im in frames:
            flags = []
            long = sum(c == 'missing-rivet' and max(b[2:]) > 4 * min(b[2:]) for c, b in im['boxes'])
            tiny = sum(min(b[2:]) < 16 for _, b in im['boxes'])
            overlap = sum(c1 != c2 and iou(b1, b2) > 0.3
                          for i, (c1, b1) in enumerate(im['boxes']) for c2, b2 in im['boxes'][i + 1:])
            if long: flags.append(f'{long} long missing-rivet box(es)')
            if tiny: flags.append(f'{tiny} box(es) under 16 px')
            if overlap: flags.append(f'{overlap} cross-class overlap(s)')
            if previous:
                before = Counter(c for c, _ in previous['boxes']); now = Counter(c for c, _ in im['boxes'])
                gone = [c for c in CLASSES if before[c] >= 2 and now[c] == 0]
                if gone: flags.append('vs previous frame: no ' + ', '.join(gone))
            im['flags'] = '; '.join(flags)
            previous = im


def label_schema():
    tag_attributes = [
        {'name': 'status', 'input_type': 'select', 'mutable': False, 'values': list(STATUSES), 'default_value': 'todo'},
        {'name': 'flags', 'input_type': 'text', 'mutable': False, 'values': [''], 'default_value': ''},
        {'name': 'note', 'input_type': 'text', 'mutable': False, 'values': [''], 'default_value': ''}]
    return ([{'name': c, 'type': 'rectangle', 'attributes': []} for c in (*CLASSES, 'ignore')]
            + [{'name': 'image_review', 'type': 'tag', 'attributes': tag_attributes}])


def export(args):
    images = load_source(args.config, args.source)
    units = defaultdict(list)
    for im in images: units[im['unit']].append(im)
    for frames in units.values(): frames.sort(key=lambda im: frame_key(im['file']))
    add_flags(units)
    batches, current = [], []
    for unit in sorted(units, key=frame_key):
        if current and len(current) + len(units[unit]) > args.max_images:
            batches.append(current); current = []
        current = current + units[unit]
    if current: batches.append(current)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for n, batch in enumerate(batches, 1):
        folder = out / f'batch{n:02d}'; folder.mkdir()
        root = ET.Element('annotations'); ET.SubElement(root, 'version').text = '1.1'
        items = []
        with ZipFile(folder / 'images.zip', 'x', compression=ZIP_DEFLATED) as archive:
            for k, im in enumerate(batch):
                name = f'{k:04d}__{im["file"]}'
                archive.write(im['path'], name)
                node = ET.SubElement(root, 'image', id=str(k), name=name, width=str(im['width']), height=str(im['height']))
                for cls, (x, y, w, h) in im['boxes']:
                    ET.SubElement(node, 'box', label=cls, occluded='0', source='manual', z_order='0',
                                  xtl=f'{x:.2f}', ytl=f'{y:.2f}', xbr=f'{x + w:.2f}', ybr=f'{y + h:.2f}')
                tag = ET.SubElement(node, 'tag', label='image_review', source='manual')
                for key, value in (('status', 'todo'), ('flags', im['flags']), ('note', '')):
                    ET.SubElement(tag, 'attribute', name=key).text = value
                items.append({'name': name, 'file': im['file'], 'split': im['split'], 'unit': im['unit'],
                              'width': im['width'], 'height': im['height'], 'sha256': sha256(im['path']),
                              'original_boxes': len(im['boxes'])})
        ET.indent(root); ET.ElementTree(root).write(folder / 'annotations.xml', encoding='utf-8', xml_declaration=True)
        (folder / 'labels.json').write_text(json.dumps(label_schema(), indent=2))
        (folder / 'manifest.json').write_text(json.dumps({'source': args.source, 'config': str(args.config),
                                                          'units': sorted({i['unit'] for i in items}, key=frame_key),
                                                          'items': items}, indent=1))
        print(f'{folder.name}: {len(batch)} images, units {", ".join(sorted({i["unit"] for i in batch}, key=frame_key))}, '
              f'{sum(bool(i["flags"]) for i in batch)} flagged')


def read_cvat(path):
    with ZipFile(path) as archive:
        names = [n for n in archive.namelist() if PurePosixPath(n).name == 'annotations.xml']
        if len(names) != 1: raise ValueError(f'{path}: expected one annotations.xml (export as CVAT for images 1.1)')
        text = archive.read(names[0]).decode('utf-8-sig')
    if '<!DOCTYPE' in text.upper() or '<!ENTITY' in text.upper(): raise ValueError('XML entities are not allowed')
    root = ET.fromstring(text)
    if root.tag != 'annotations' or root.findtext('version') != '1.1' or root.findall('track'):
        raise ValueError(f'{path}: use the CVAT for images 1.1 format, with no tracks')
    return {node.get('name'): node for node in root.findall('image')}


def merge(args):
    out = Path(args.output).resolve()
    if not out.is_relative_to((ROOT / 'data' / 'raw').resolve()): raise ValueError('Output must be inside data/raw')
    if out.exists(): raise ValueError(f'{out} exists; use a new version name')
    folders = sorted(p.parent for p in Path(args.batches).glob('batch*/manifest.json'))
    if not folders: raise ValueError('No batch folders found')
    coco = {s: {'images': [], 'annotations': [], 'categories': [{'id': i, 'name': c} for i, c in enumerate(CLASSES)]} for s in SPLITS}
    ignore, log, counts, problems = [], [], Counter(), []
    copies = []
    for folder in folders:
        manifest = json.loads((folder / 'manifest.json').read_text())
        export_zip = folder / 'cvat_export.zip'
        if not export_zip.exists(): problems.append(f'{folder.name}: missing cvat_export.zip'); continue
        nodes = read_cvat(export_zip)
        if set(nodes) != {i['name'] for i in manifest['items']}:
            problems.append(f'{folder.name}: CVAT export does not contain exactly the batch images'); continue
        raw = ROOT / yaml.safe_load((ROOT / manifest['config']).read_text())['datasets']['sources'][manifest['source']]['path']
        for item in manifest['items']:
            node = nodes[item['name']]
            tags = [t for t in node.findall('tag') if t.get('label') == 'image_review']
            attrs = {a.get('name'): (a.text or '') for a in tags[0].findall('attribute')} if len(tags) == 1 else {}
            status = attrs.get('status', 'todo')
            if len(tags) != 1 or status not in STATUSES:
                problems.append(f'{folder.name}/{item["name"]}: needs exactly one image_review tag'); continue
            if status == 'todo' and not args.allow_todo:
                problems.append(f'{folder.name}/{item["name"]}: still todo'); continue
            source = raw / item['split'] / item['file']
            if sha256(source) != item['sha256']: problems.append(f'{item["file"]}: raw image changed'); continue
            log.append({'file': item['file'], 'split': item['split'], 'unit': item['unit'], 'batch': folder.name,
                        'status': status, 'note': attrs.get('note', ''), 'flags': attrs.get('flags', ''),
                        'original_boxes': item['original_boxes']})
            counts[status] += 1
            if status == 'discard': continue
            split = coco[item['split']]; image_id = len(split['images'])
            split['images'].append({'id': image_id, 'file_name': item['file'], 'width': item['width'], 'height': item['height']})
            copies.append((source, item['split'], item['file']))
            for shape in node:
                if shape.tag == 'tag': continue
                if shape.tag != 'box' or float(shape.get('rotation', '0')) != 0:
                    problems.append(f'{item["file"]}: only axis-aligned rectangles are allowed'); continue
                x1, y1, x2, y2 = (float(shape.get(k)) for k in ('xtl', 'ytl', 'xbr', 'ybr'))
                x1, y1 = max(0.0, x1), max(0.0, y1); x2, y2 = min(item['width'], x2), min(item['height'], y2)
                if x2 - x1 < 1 or y2 - y1 < 1: problems.append(f'{item["file"]}: degenerate box'); continue
                bbox = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
                label = shape.get('label')
                if label == 'ignore':
                    ignore.append({'split': item['split'], 'file': item['file'], 'bbox': bbox}); continue
                if label not in CLASSES: problems.append(f'{item["file"]}: unknown label {label}'); continue
                counts[label] += 1
                split['annotations'].append({'id': len(split['annotations']), 'image_id': image_id,
                                             'category_id': CLASSES.index(label), 'bbox': bbox,
                                             'area': round(bbox[2] * bbox[3], 2), 'iscrowd': 0})
    if problems:
        print('\n'.join(problems[:50])); print(f'{len(problems)} problem(s); nothing written.'); raise SystemExit(1)
    for split in SPLITS: (out / split).mkdir(parents=True)
    for source, split, name in copies: shutil.copy2(source, out / split / name)
    for split in SPLITS:
        (out / split / '_annotations.coco.json').write_text(json.dumps(coco[split]))
    (out / 'ignore_regions.json').write_text(json.dumps(ignore, indent=1))
    (out / 'relabel_log.json').write_text(json.dumps(log, indent=1))
    (out / 'README.relabel.txt').write_text(
        'Relabelled SUTD aircraft_AI1 v4 following docs/labeling_guide.md.\n'
        'Images are byte-identical copies of the raw v4 export; only boxes changed.\n'
        f'Batches: {", ".join(f.name for f in folders)}\nCounts: {dict(counts)}\n')
    print(f'Wrote {out}: {dict(counts)}; {len(ignore)} ignore regions')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export'); e.add_argument('--config', default='config/experiment.yaml')
    e.add_argument('--source', default='sutd_v4'); e.add_argument('--output', required=True)
    e.add_argument('--max-images', type=int, default=120)
    m = sub.add_parser('merge'); m.add_argument('--batches', required=True); m.add_argument('--output', required=True)
    m.add_argument('--allow-todo', action='store_true', help='keep unreviewed images with their original boxes')
    args = parser.parse_args()
    export(args) if args.command == 'export' else merge(args)


if __name__ == '__main__':
    main()
