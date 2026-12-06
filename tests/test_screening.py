from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from detection_pipeline import sha256
from study.data import gan_smoke_sample
from study.screening import blur_threshold, screen, settings_for, sharpness


def save(path, array):
    Image.fromarray(array.astype(np.uint8)).save(path)
    return {'image': path.name, 'sha256': sha256(path)}


class ScreeningTests(unittest.TestCase):
    def test_flags_blur_contrast_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); rng = np.random.default_rng(0)
            sharp = rng.integers(0, 255, (32, 32, 3))
            samples = [save(root / 'sharp.png', sharp),
                       save(root / 'copy.png', sharp),                                    # exact duplicate
                       save(root / 'flat.png', np.full((32, 32, 3), 128)),                 # no contrast
                       save(root / 'soft.png', cv2.GaussianBlur(rng.integers(0, 255, (32, 32, 3)).astype(np.uint8), (0, 0), 3)),
                       save(root / 'tiny.png', rng.integers(0, 255, (8, 8, 3)))]
            blur = 200.0
            rows = {r['image']: r for r in screen(samples, root, blur, {})}
            self.assertTrue(rows['sharp.png']['keep'])
            self.assertEqual(rows['copy.png']['flags'], ['exact_duplicate_of:sharp.png'])
            self.assertIn('low_contrast', rows['flat.png']['flags'])
            self.assertIn('blurrier_than_real_crops', rows['soft.png']['flags'])
            self.assertIn('small_image', rows['tiny.png']['flags'])
            self.assertTrue(rows['soft.png']['metrics']['laplacian_variance'] < blur)
            # A lower threshold, as calibrated from soft real crops, keeps the soft sample.
            self.assertNotIn('blurrier_than_real_crops', {r['image']: r for r in screen(samples, root, 1.0, {})}['soft.png']['flags'])
            (root / 'sharp.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                screen(samples, root, blur, {})

    def test_near_duplicate_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = cv2.GaussianBlur(np.random.default_rng(2).integers(0, 255, (64, 64, 3)).astype(np.uint8), (0, 0), 1.5)
            nudged = base.copy(); nudged[0, 0] = (base[0, 0].astype(int) + 9) % 256  # one pixel changed
            rows = screen([save(root / 'a.png', base), save(root / 'b.png', nudged)], root, 0.0, {})
            self.assertTrue(rows[0]['keep'])
            self.assertEqual(rows[1]['flags'], ['near_duplicate_of:a.png'])

    def test_blur_threshold_is_a_percentile_of_resized_real_crops(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); rng = np.random.default_rng(1)
            paths = []
            for i, sigma in enumerate((0.5, 1, 2, 4)):
                image = cv2.GaussianBlur(rng.integers(0, 255, (40, 80, 3)).astype(np.uint8), (0, 0), sigma)
                Image.fromarray(image).save(root / f'{i}.png'); paths.append(root / f'{i}.png')
            values = [sharpness(Image.open(p).convert('RGB').resize((64, 64), Image.Resampling.BILINEAR)) for p in paths]
            self.assertAlmostEqual(blur_threshold(paths, (64, 64), 50), float(np.percentile(values, 50)))
            with self.assertRaises(ValueError):
                blur_threshold([], (64, 64), 5)

    def test_settings_fail_closed(self):
        self.assertEqual(settings_for()['blur_percentile'], 5.0)
        for bad in ({'min_laplacian_variance': 15}, {'min_side': 0}, {'near_duplicate_hamming': 65},
                    {'blur_percentile': 101}, {'min_gray_std': True}):
            with self.assertRaises(ValueError):
                settings_for(bad)

    def test_gan_smoke_sample_keeps_two_usable_rare_class_patches(self):
        rows = [{'export_stem': f'{i:02d}', 'width': 100, 'height': 100,
                 'targets': [[0, .1, .1, .5, .5]] + ([[1, .1, .1, .5, .5]] if i in (7, 9) else [])} for i in range(12)]
        chosen = gan_smoke_sample(rows, 9, 2)
        self.assertEqual(len(chosen), 9)
        self.assertEqual(sum(any(t[0] == 1 for t in r['targets']) for r in chosen), 2)


if __name__ == '__main__':
    unittest.main()
