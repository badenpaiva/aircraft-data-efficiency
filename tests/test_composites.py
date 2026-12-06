from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from detection_pipeline import sha256, write_json
import study.composites as c

SQUARE = {'margin': .25, 'min_box_side': 8, 'canonical_orientation': True}
STRIP = {'margin': .125, 'min_box_side': 4, 'canonical_orientation': True, 'strip_aspect': 4}


def gan_samples(root, name, cid, size):
    """A GAN folder after detection_study.py gan: one sample that passed screening."""
    candidates = root / name / 'candidates'; candidates.mkdir(parents=True)
    image = candidates / 'sample_0000.png'
    cv2.imwrite(str(image), np.random.default_rng(cid).integers(0, 255, (*size, 3), dtype=np.uint8))
    write_json(candidates / 'samples.json', {'checkpoint_sha256': 'x', 'samples': [{'image': image.name, 'sha256': sha256(image)}]})
    write_json(root / name / 'screening.json', {'samples_sha256': sha256(candidates / 'samples.json'),
                                                'rows': [{'image': image.name, 'sha256': sha256(image), 'keep': True}]})


def real_export(directory, crops, crop):
    """A patch export as augmentation.hqgan.data.prepare_patches writes it: (class id, name, size) per crop."""
    (directory / 'patches').mkdir(parents=True)
    records = []
    for i, (cid, name, size) in enumerate(crops):
        path = directory / 'patches' / f'{name}_{i}.png'
        cv2.imwrite(str(path), np.full((*size, 3), 30 + cid, dtype=np.uint8))
        records.append({'class_id': cid, 'class_name': name, 'patch': f'patches/{path.name}', 'sha256': sha256(path)})
    write_json(directory / 'manifest.json', {'crop': crop, 'training_sources': [{'export_stem': 'real'}]})
    write_json(directory / 'patches.json', records)


class CompositeTests(unittest.TestCase):
    def fixture(self, root, arms, targets, strip_rivets=False):
        gan = root / 'gan' / 'key'
        gan_samples(gan, 'rivet', 0, (32, 128) if strip_rivets else (32, 32))
        gan_samples(gan, 'defect', 1, (32, 32))
        if strip_rivets:
            real_export(gan / 'patches_rivet', [(0, 'rivet', (8, 40))], STRIP)
            real_export(gan / 'patches', [(1, 'defect', (20, 20))], SQUARE)
        else:
            real_export(gan / 'patches', [(0, 'rivet', (20, 20)), (1, 'defect', (20, 20))], SQUARE)
        bg, label = root / 'bg.png', root / 'bg.txt'
        cv2.imwrite(str(bg), np.full((200, 200, 3), 120, dtype=np.uint8))
        label.write_text('placeholder\n')
        real = {'export_stem': 'real', 'image_path': str(bg), 'label_path': str(label),
                'image_sha256': sha256(bg), 'export_label_sha256': sha256(label),
                'targets': targets, 'width': 200, 'height': 200, 'split': 'train'}
        plan = {'subsets': {'key': {'identity': 'subset', 'seed': 0, 'stems': ['real']}}, 'records': [real],
                'names': ['rivet', 'defect'], 'smoke': False, 'plan_identity': 'plan', 'config': {'arms': arms},
                'gan_settings': {'crop': SQUARE, 'resolution': 64},
                'gan_class_settings': {'rivet': {'crop': STRIP, 'aspect': 4, 'resolution': 64}} if strip_rivets else {}}
        return plan, real

    def test_gan_and_real_sources_fill_the_same_placements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arms = {'hqgan_2p0': {'kind': 'hqgan', 'synthetic_ratio': 2.0},
                    'copypaste_1p0': {'kind': 'copypaste', 'synthetic_ratio': 1.0}}
            plan, real = self.fixture(root, arms, [[0, .1, .1, .2, .2], [1, .6, .6, .7, .75]])
            gan = c.ensure_composites(root, plan, 'key', 'hqgan')['records']
            copy = c.ensure_composites(root, plan, 'key', 'copypaste')['records']
            self.assertEqual((len(gan), len(copy)), (2, 1))
            self.assertEqual(copy[0]['augmentation']['placement'], gan[0]['augmentation']['placement'])
            self.assertEqual([r['augmentation']['placement']['class_id'] for r in gan], [0, 1])  # classes in turn
            self.assertTrue(copy[0]['augmentation']['candidates'][0]['id'].startswith('real_rivet'))
            self.assertEqual(gan[0]['augmentation']['candidates'][0]['id'], 'rivet_00000')
            for r in gan + copy:
                p = r['augmentation']['placement']
                cx, cy, cw, ch = p['core_box_xywh']
                self.assertEqual(r['targets'][:2], real['targets'])
                self.assertEqual(r['targets'][2], [p['class_id'], cx / 200, cy / 200, (cx + cw) / 200, (cy + ch) / 200])
                self.assertEqual(p['segments_xywh'], [p['rectangle_xywh']])  # square: one patch fills it
            # The 20x20 rivet and 20x30 defect boxes set the cores; the margin is a quarter of each side.
            self.assertEqual([r['augmentation']['placement']['core_box_xywh'][2:] for r in gan], [[20, 20], [20, 30]])
            self.assertEqual([r['augmentation']['placement']['rectangle_xywh'][2:] for r in gan], [[30, 30], [30, 46]])
            self.assertTrue(gan[1]['augmentation']['placement']['quarter_turn'])
            self.assertTrue((root / 'augmentation/key/hqgan/sheet.jpg').exists())
            self.assertEqual(c.ensure_composites(root, plan, 'key', 'hqgan')['records'], gan)  # read back, not rebuilt
            Path(gan[0]['label_path']).write_text('changed')
            with self.assertRaises(ValueError):
                c.ensure_composites(root, plan, 'key', 'hqgan')

    def test_strip_class_is_pasted_as_a_run_labelled_as_one_box(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arms = {'hqgan_2p0': {'kind': 'hqgan', 'synthetic_ratio': 2.0},
                    'copypaste_2p0': {'kind': 'copypaste', 'synthetic_ratio': 2.0}}
            # Rivet run 80x10 px (8:1) at the top left; a square defect elsewhere.
            plan, _ = self.fixture(root, arms, [[0, .05, .05, .45, .1], [1, .6, .6, .7, .7]], strip_rivets=True)
            for kind in ('hqgan', 'copypaste'):
                rivet = c.ensure_composites(root, plan, 'key', kind)['records'][0]
                p = rivet['augmentation']['placement']
                self.assertEqual((p['class_id'], p['core_box_xywh'][2:]), (0, [80, 10]))
                cx, cy = p['core_box_xywh'][:2]
                # Two 40x10 segments, each with its own 12.5% margin (5 px along, 1 px across).
                self.assertEqual(p['segments_xywh'], [[cx - 5, cy - 1, 50, 12], [cx + 35, cy - 1, 50, 12]])
                self.assertEqual(p['rectangle_xywh'], [cx - 5, cy - 1, 90, 12])
                self.assertFalse(p['quarter_turn'])
                self.assertEqual(len(rivet['augmentation']['candidates']), 2)
                self.assertEqual(rivet['targets'][-1], [0, cx / 200, cy / 200, (cx + 80) / 200, (cy + 10) / 200])

    def test_ratios_are_nested_and_share_placements_across_kinds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arms = {'hqgan_0p5': {'kind': 'hqgan', 'synthetic_ratio': .5}, 'hqgan_4p0': {'kind': 'hqgan', 'synthetic_ratio': 4.0},
                    'copypaste_0p5': {'kind': 'copypaste', 'synthetic_ratio': .5}}
            plan, real = self.fixture(root, arms, [[0, .1, .1, .2, .2], [1, .6, .6, .7, .75]])
            job = lambda arm: {'subset': 'key', 'arm': arm, 'seed': 0}
            low, nlow = c.composite_records(root, plan, job('hqgan_0p5'))
            high, nhigh = c.composite_records(root, plan, job('hqgan_4p0'))
            copy, _ = c.composite_records(root, plan, job('copypaste_0p5'))
            self.assertEqual((nlow, nhigh), (1, 4))
            self.assertEqual(low[0], real)
            self.assertEqual(low[1:], high[1:2])  # the smaller ratio is a prefix of the larger
            self.assertEqual(copy[1]['augmentation']['placement'], low[1]['augmentation']['placement'])
            self.assertEqual(copy[1]['augmentation']['kind'], 'copypaste')
            plan['config']['arms']['hqgan_4p0']['synthetic_ratio'] = 5.0  # a different plan cannot reuse them
            with self.assertRaisesRegex(ValueError, 'other inputs'):
                c.composite_records(root, plan, job('hqgan_4p0'))

    def test_missing_screening_stops_hqgan_but_not_copypaste(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arms = {'hqgan_1p0': {'kind': 'hqgan', 'synthetic_ratio': 1.0}, 'copypaste_1p0': {'kind': 'copypaste', 'synthetic_ratio': 1.0}}
            plan, _ = self.fixture(root, arms, [[0, .1, .1, .2, .2], [1, .6, .6, .7, .75]])
            (root / 'gan/key/defect/screening.json').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'run detection_study.py gan'):
                c.ensure_composites(root, plan, 'key', 'hqgan')
            self.assertEqual(len(c.ensure_composites(root, plan, 'key', 'copypaste')['records']), 1)

    def test_layout_inverts_the_training_crop(self):
        self.assertEqual(c.layout(10, 20, SQUARE), (16, 30, 3, 5, [[0, 0, 16, 30]]))
        self.assertIsNone(c.layout(15, 10, STRIP))  # 1.5:1 is not a strip
        rw, rh, ox, oy, windows = c.layout(10, 170, STRIP)  # a vertical run: four segments
        self.assertEqual(len(windows), 4)
        self.assertEqual((rw, ox), (10 + 2, 1))
        self.assertEqual(windows[0][1], 0)
        self.assertEqual(c.core_size([0, 0, 0, .01, .1], 640, 640, STRIP), (6, 64))  # one hole wide is still a strip
        self.assertIsNone(c.core_size([0, 0, 0, .003, .1], 640, 640, STRIP))  # 2 px is under the minimum side
        self.assertIsNone(c.core_size([0, 0, 0, .1, .1], 640, 640, STRIP))
        self.assertEqual(c.core_size([0, 0, 0, .005, .005], 640, 640, SQUARE), (8, 8))

    def test_placements_stay_near_real_boxes_on_skin_coloured_pixels(self):
        image = np.full((200, 200, 3), 128, dtype=np.uint8)
        image[:, 100:] = (200, 120, 40)  # right half: a blue "sky" in BGR
        lab = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
        with_box = {'export_stem': 'skin', 'image_sha256': 'h', 'width': 200, 'height': 200, 'targets': [[0, .35, .40, .45, .50]]}
        empty = {'export_stem': 'empty', 'image_sha256': 'e', 'width': 200, 'height': 200, 'targets': []}
        rules = {0: c.crop_settings({'margin': 0.0, 'min_box_side': 8, 'canonical_orientation': False})}
        placements, stats = c.propose_skin_placements([with_box, empty], rules, 40, 0, lab_of=lambda r: lab)
        self.assertEqual(stats['backgrounds_without_boxes'], 1)
        self.assertGreater(stats['colour_rejections'], 0)
        self.assertEqual(stats['fallbacks'], 0)
        anchor = [70, 80, 90, 100]
        for p in placements:
            x, y, width, height = p['rectangle_xywh']
            rect = [x, y, x + width, y + height]
            self.assertEqual(p['background_stem'], 'skin')
            self.assertLessEqual(c.box_gap(rect, anchor), 1.5 * min(20, (width * height) ** .5))
            self.assertEqual(c.iou(rect, anchor), 0)
            self.assertGreaterEqual(p['skin_fraction'], c.SKIN_FRACTION)
            self.assertGreaterEqual((min(rect[2], 100) - rect[0]) / width, c.SKIN_FRACTION)
        self.assertEqual(placements, c.propose_skin_placements([with_box, empty], rules, 40, 0, lab_of=lambda r: lab)[0])
        with self.assertRaisesRegex(ValueError, 'could have trained on'):
            c.propose_skin_placements([with_box], {0: c.crop_settings(STRIP)}, 1, 0, lab_of=lambda r: lab)


if __name__ == '__main__':
    unittest.main()
