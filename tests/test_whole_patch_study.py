import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

SPEC = importlib.util.spec_from_file_location('whole_patch_study', Path(__file__).resolve().parents[1] / 'scripts/whole_patch_study.py')
w = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(w)
from study.screening import fingerprint, settings_for

SQUARE = {'margin': .25, 'min_box_side': 8, 'canonical_orientation': True}
STRIP = {'margin': .125, 'min_box_side': 4, 'canonical_orientation': True, 'strip_aspect': 4}


def candidate(root, name, cid, crop, size=(32, 32)):
    checkpoint = root / f'{name}.pt'
    checkpoint.write_bytes(b'test checkpoint ' + name.encode())
    image = root / f'{name}.png'
    cv2.imwrite(str(image), np.random.default_rng(cid).integers(0, 255, (*size, 3), dtype=np.uint8))
    row = {'id': f'{name}_0', 'path': str(image), 'sha256': w.sha256(image),
           'checkpoint': str(checkpoint), 'checkpoint_sha256': w.sha256(checkpoint),
           'class_id': cid, 'class_name': name, 'gan_identity': {'crop': crop},
           'approved': False, 'reviewer': '', 'defect_box_xyxy': None}
    settings = settings_for()
    row['screening'] = {'version': 1, 'stage': 'candidates', 'settings': settings,
                        'outcome': 'pass', 'fingerprint': fingerprint(row, 'candidates', 'subset', settings)}
    return row


def real_export(directory, cid, name, crop, stems, size=(20, 20)):
    """A patch export like augmentation.hqgan.data.prepare_patches writes, with one crop."""
    (directory / 'patches').mkdir(parents=True)
    crop_file = directory / 'patches' / f'{name}.png'
    cv2.imwrite(str(crop_file), np.full((*size, 3), 30 + cid, dtype=np.uint8))
    w.write_json(directory / 'manifest.json', {'crop': crop, 'training_sources': [{'export_stem': s} for s in stems]})
    w.write_json(directory / 'patches.json', [{'class_id': cid, 'class_name': name, 'patch': f'patches/{name}.png',
                                              'sha256': w.sha256(crop_file)}])


class WholePatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (Path(__file__).resolve().parents[1] / 'tmp').mkdir(exist_ok=True)

    def fixture(self, root, arms, targets, strip_rivets=False):
        names = ['rivet', 'defect']
        rows = [candidate(root, 'rivet', 0, STRIP if strip_rivets else SQUARE, (32, 128) if strip_rivets else (32, 32)),
                candidate(root, 'defect', 1, SQUARE)]
        subset = {'identity': 'subset', 'seed': 0, 'stems': ['real']}
        source = root / 'source'
        queue = source / 'gan' / 'key' / 'candidates_review.json'
        queue.parent.mkdir(parents=True)
        w.write_json(queue, {'study_subset_identity': 'subset', 'smoke': False, 'candidates': rows})
        if strip_rivets:
            real_export(source / 'gan' / 'key' / 'patches_rivet', 0, 'rivet', STRIP, ['real'], (8, 40))
        else:
            real_export(source / 'gan' / 'key' / 'patches', 0, 'rivet', SQUARE, ['real'])
        real_export(source / 'gan' / 'key' / ('patches' if strip_rivets else 'patches_defect_unused'), 1, 'defect', SQUARE, ['real'])
        if not strip_rivets:  # both classes share patches/: add the second crop to the same export
            records = w.read(source / 'gan/key/patches/patches.json') + w.read(source / 'gan/key/patches_defect_unused/patches.json')
            for r in records[1:]:
                (source / 'gan/key/patches/patches' / Path(r['patch']).name).write_bytes(
                    (source / 'gan/key/patches_defect_unused' / r['patch']).read_bytes())
            w.write_json(source / 'gan/key/patches/patches.json', records)
        bg, label = root / 'bg.png', root / 'bg.txt'
        cv2.imwrite(str(bg), np.full((200, 200, 3), 120, dtype=np.uint8))
        label.write_text('placeholder\n')
        real = {'export_stem': 'real', 'image_path': str(bg), 'label_path': str(label),
                'image_sha256': w.sha256(bg), 'export_label_sha256': w.sha256(label),
                'targets': targets, 'width': 200, 'height': 200, 'split': 'train'}
        payload = {'subsets': {'key': subset}, 'records': [real], 'names': names, 'smoke': False,
                   'plan_identity': 'plan', 'config': {'arms': arms},
                   'gan_settings': {'crop': SQUARE, 'resolution': 64},
                   'gan_class_settings': {'rivet': {'crop': STRIP, 'aspect': 4, 'resolution': 64}} if strip_rivets else {}}
        return source, payload, real

    def test_gan_and_real_sources_fill_the_same_placements(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'tmp') as tmp:
            root = Path(tmp)
            arms = {'hqgan_2p0': {'kind': 'hqgan', 'synthetic_ratio': 2},
                    'copy_1p0': {'kind': 'hqgan', 'synthetic_ratio': 1, 'candidates': 'real'}}
            source, payload, real = self.fixture(root, arms, [[0, .1, .1, .2, .2], [1, .6, .6, .7, .75]])
            queue = source / 'gan/key/candidates_review.json'
            queue_hash = w.sha256(queue)
            result = w.make_composites(source, root / 'out', payload, 'key')
            self.assertEqual((len(result['gan']['records']), len(result['real']['records'])), (2, 1))
            self.assertEqual(w.sha256(queue), queue_hash)
            gan, real_copy = result['gan']['records'], result['real']['records']
            self.assertEqual(real_copy[0]['augmentation']['placement'], gan[0]['augmentation']['placement'])
            self.assertEqual([r['augmentation']['placement']['class_id'] for r in gan], [0, 1])  # classes in turn
            self.assertTrue(real_copy[0]['augmentation']['candidates'][0]['id'].startswith('real_rivet'))
            self.assertEqual(gan[0]['augmentation']['candidates'][0]['class_name'], 'rivet')
            for r in gan + real_copy:
                p = r['augmentation']['placement']
                x, y, width, height = p['rectangle_xywh']
                cx, cy, cw, ch = p['core_box_xywh']
                self.assertEqual(r['targets'][:2], real['targets'])
                self.assertEqual(r['targets'][2], [p['class_id'], cx/200, cy/200, (cx+cw)/200, (cy+ch)/200])
                self.assertEqual(p['segments_xywh'], [p['rectangle_xywh']])  # square: one patch fills it
                self.assertFalse(r['augmentation']['human_reviewed'])
                self.assertEqual(r['augmentation']['method'], w.METHOD)
            # The 20x20 rivet and 20x30 defect boxes set the cores; the margin is a quarter of each side.
            self.assertEqual([r['augmentation']['placement']['core_box_xywh'][2:] for r in gan], [[20, 20], [20, 30]])
            self.assertEqual([r['augmentation']['placement']['rectangle_xywh'][2:] for r in gan], [[30, 30], [30, 46]])
            self.assertTrue(gan[1]['augmentation']['placement']['quarter_turn'])
            self.assertEqual(w.make_composites(source, root / 'out', payload, 'key'), result)
            Path(gan[0]['label_path']).write_text('changed')
            with self.assertRaises(ValueError):
                w.make_composites(source, root / 'out', payload, 'key')

    def test_strip_class_is_pasted_as_a_run_labelled_as_one_box(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'tmp') as tmp:
            root = Path(tmp)
            arms = {'hqgan_2p0': {'kind': 'hqgan', 'synthetic_ratio': 2},
                    'copy_2p0': {'kind': 'hqgan', 'synthetic_ratio': 2, 'candidates': 'real'}}
            # Rivet run 80x10 px (8:1) at the top left; a square defect elsewhere.
            source, payload, _ = self.fixture(root, arms, [[0, .05, .05, .45, .1], [1, .6, .6, .7, .7]], strip_rivets=True)
            result = w.make_composites(source, root / 'out', payload, 'key')
            for kind in ('gan', 'real'):
                rivet = result[kind]['records'][0]
                p = rivet['augmentation']['placement']
                self.assertEqual(p['class_id'], 0)
                self.assertEqual(p['core_box_xywh'][2:], [80, 10])
                cx, cy = p['core_box_xywh'][:2]
                # Two 40x10 segments, each with its own 12.5% margin (5 px along, 1 px across).
                self.assertEqual(p['segments_xywh'], [[cx - 5, cy - 1, 50, 12], [cx + 35, cy - 1, 50, 12]])
                self.assertEqual(p['rectangle_xywh'], [cx - 5, cy - 1, 90, 12])
                self.assertFalse(p['quarter_turn'])
                self.assertEqual(len(rivet['augmentation']['candidates']), 2)
                self.assertEqual(rivet['targets'][-1], [0, cx/200, cy/200, (cx+80)/200, (cy+10)/200])
            self.assertEqual(w.make_composites(source, root / 'out', payload, 'key')['gan'], result['gan'])

    def test_blur_flag_is_calibrated_to_the_class_real_crops(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'tmp') as tmp:
            root = Path(tmp)
            sharp = candidate(root, 'rivet', 0, SQUARE)
            soft = copy.deepcopy(sharp); soft['id'] = 'soft'
            soft['screening'].update(outcome='needs_review', reasons=['low_detail_or_blur'], metrics={'laplacian_variance': 8.0})
            soft['screening']['fingerprint'] = fingerprint(soft, 'candidates', 'subset', soft['screening']['settings'])
            dim = copy.deepcopy(soft); dim['id'] = 'dim'
            dim['screening']['reasons'] = ['low_contrast_or_blank', 'low_detail_or_blur']
            dim['screening']['fingerprint'] = fingerprint(dim, 'candidates', 'subset', dim['screening']['settings'])
            bundle = {'study_subset_identity': 'subset', 'smoke': False, 'candidates': [sharp, soft, dim]}
            subset = {'identity': 'subset'}
            self.assertEqual(list(w.select_candidates(bundle, subset, ['rivet'])), ['rivet_0'])
            self.assertEqual(list(w.select_candidates(bundle, subset, ['rivet'], {0: 10.0})), ['rivet_0'])
            chosen = w.select_candidates(bundle, subset, ['rivet'], {0: 5.0})
            self.assertEqual(list(chosen), ['rivet_0', 'soft'])  # a dim image stays out whatever its sharpness
            self.assertIn('automatic', chosen['soft']['screening_override_reason'])
            self.assertNotIn('screening_override_reason', bundle['candidates'][1])  # the queue is not edited

    def test_layout_inverts_the_training_crop(self):
        self.assertEqual(w.layout(10, 20, SQUARE), (16, 30, 3, 5, [[0, 0, 16, 30]]))
        self.assertIsNone(w.layout(15, 10, STRIP))  # 1.5:1 is not a strip
        rw, rh, ox, oy, windows = w.layout(10, 170, STRIP)  # a vertical run: four segments
        self.assertEqual(len(windows), 4)
        self.assertEqual((rw, ox), (10 + 2, 1))
        self.assertEqual(windows[0][1], 0)
        self.assertEqual(w.core_size([0, 0, 0, .01, .1], 640, 640, STRIP), (6, 64))  # one hole wide is still a strip
        self.assertIsNone(w.core_size([0, 0, 0, .003, .1], 640, 640, STRIP))  # 2 px is under the minimum side
        self.assertIsNone(w.core_size([0, 0, 0, .1, .1], 640, 640, STRIP))
        self.assertEqual(w.core_size([0, 0, 0, .005, .005], 640, 640, SQUARE), (8, 8))

    def test_placements_stay_near_real_boxes_on_skin_coloured_pixels(self):
        image = np.full((200, 200, 3), 128, dtype=np.uint8)
        image[:, 100:] = (200, 120, 40)  # right half: a blue "sky" in BGR
        lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
        with_box = {'export_stem': 'skin', 'image_sha256': 'h', 'width': 200, 'height': 200,
                    'targets': [[0, .35, .40, .45, .50]]}
        empty = {'export_stem': 'empty', 'image_sha256': 'e', 'width': 200, 'height': 200, 'targets': []}
        rules = {0: w.crop_settings({'margin': 0.0, 'min_box_side': 8, 'canonical_orientation': False})}
        placements, stats = w.propose_skin_placements([with_box, empty], rules, 40, 0, lab_of=lambda r: lab)
        self.assertEqual(stats['backgrounds_without_boxes'], 1)
        self.assertGreater(stats['colour_rejections'], 0)
        self.assertEqual(stats['fallbacks'], 0)
        anchor = [70, 80, 90, 100]
        for p in placements:
            x, y, width, height = p['rectangle_xywh']
            rect = [x, y, x + width, y + height]
            self.assertEqual(p['background_stem'], 'skin')
            self.assertLessEqual(w.box_gap(rect, anchor), 1.5 * min(20, (width * height) ** .5))
            self.assertEqual(w.iou(rect, anchor), 0)
            self.assertGreaterEqual(p['skin_fraction'], w.SKIN_FRACTION)
            self.assertGreaterEqual((min(rect[2], 100) - rect[0]) / width, w.SKIN_FRACTION)
        self.assertEqual(placements, w.propose_skin_placements([with_box, empty], rules, 40, 0, lab_of=lambda r: lab)[0])
        strip_only = {0: w.crop_settings(STRIP)}
        with self.assertRaisesRegex(ValueError, 'could have trained on'):
            w.propose_skin_placements([with_box], strip_only, 1, 0, lab_of=lambda r: lab)

    def test_nested_ratios_shared_placements_and_insufficient_quota(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / 'tmp') as tmp:
            directory = Path(tmp)
            for kind in ('gan', 'real'):
                records = [{'export_stem': f'{kind}{i}', 'augmentation': {'placement': {'id': f'blend_{i:06d}'}}} for i in range(4)]
                (directory / 'whole_patch' / 'key' / kind).mkdir(parents=True)
                w.write_json(directory / 'whole_patch' / 'key' / kind / 'manifest.json', {'records': records})
            payload = {'config': {'arms': {'half': {'synthetic_ratio': .5}, 'double': {'synthetic_ratio': 2},
                                           'copy': {'synthetic_ratio': .5, 'candidates': 'real'}}}}
            with patch.object(w, 'validate_extension'), patch.object(w, 'verify_records'), patch.object(w.runner, 'subset_records', return_value=[{}, {}]):
                low, nlow = w.whole_patch_records(directory, payload, {'subset': 'key', 'arm': 'half', 'seed': 0})
                high, nhigh = w.whole_patch_records(directory, payload, {'subset': 'key', 'arm': 'double', 'seed': 0})
                copy_rows, _ = w.whole_patch_records(directory, payload, {'subset': 'key', 'arm': 'copy', 'seed': 0})
                self.assertEqual((nlow, nhigh), (1, 4))
                self.assertEqual(low[2:], high[2:3])
                self.assertEqual(copy_rows[2]['augmentation']['placement'], low[2]['augmentation']['placement'])
                self.assertTrue(copy_rows[2]['export_stem'].startswith('real'))
                payload['config']['arms']['double']['synthetic_ratio'] = 3
                with self.assertRaises(ValueError):
                    w.whole_patch_records(directory, payload, {'subset': 'key', 'arm': 'double', 'seed': 0})
                payload['config']['arms']['bad'] = {'synthetic_ratio': 1, 'candidates': 'diffusion'}
                with self.assertRaisesRegex(ValueError, 'candidate source'):
                    w.whole_patch_records(directory, payload, {'subset': 'key', 'arm': 'bad', 'seed': 0})


if __name__ == '__main__':
    unittest.main()
