"""Automatic technical screening of GAN samples before they are pasted.

A sample is kept only if it has no flag. Flags: smaller than min_side, low contrast (grey standard
deviation under min_gray_std), blurrier than the class's own real crops (Laplacian variance under the
blur_percentile of the subset's real crops, measured at the generator's output size), an exact pixel
duplicate, or a near duplicate (perceptual-hash distance at most near_duplicate_hamming) of an earlier
sample. Passing says nothing about whether a sample shows a defect.
"""
import hashlib
import math

import cv2
import imagehash
import numpy as np
from PIL import Image

from detection_pipeline import resolve, sha256

DEFAULTS = {'min_side': 16, 'min_gray_std': 5.0, 'blur_percentile': 5.0, 'near_duplicate_hamming': 2}


def settings_for(settings=None):
    result = {**DEFAULTS, **(settings or {})}
    if set(result) != set(DEFAULTS):
        raise ValueError(f'Unknown screening setting; allowed: {sorted(DEFAULTS)}')
    for key, value in result.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Invalid screening setting: {key}')
    if not isinstance(result['min_side'], int) or result['min_side'] < 1:
        raise ValueError('min_side must be a positive integer')
    if not isinstance(result['near_duplicate_hamming'], int) or result['near_duplicate_hamming'] > 64:
        raise ValueError('near_duplicate_hamming must be an integer in [0,64]')
    if result['blur_percentile'] > 100:
        raise ValueError('blur_percentile must be in [0,100]')
    return result


def sharpness(image):
    """Laplacian variance of the grey image."""
    return float(cv2.Laplacian(np.asarray(image.convert('L')), cv2.CV_64F).var())


def blur_threshold(real_paths, size, percentile):
    """The percentile of the real crops' sharpness, each resized to size=(w,h) as the GAN saw it."""
    values = []
    for path in real_paths:
        with Image.open(resolve(path)) as image:
            values.append(sharpness(image.convert('RGB').resize(size, Image.Resampling.BILINEAR)))
    if not values:
        raise ValueError('No real crops to calibrate the blur check')
    return float(np.percentile(values, percentile))


def screen(samples, directory, blur, settings):
    """One row per sample ({'image', 'sha256'} relative to directory): keep, flags and metrics."""
    settings = settings_for(settings)
    rows, pixels_seen, hashes_seen = [], {}, []
    for sample in samples:
        path = directory / sample['image']
        if sha256(path) != sample['sha256']:
            raise ValueError(f'Generated sample changed: {path}')
        with Image.open(path) as source:
            picture = source.convert('RGB')
        gray = np.asarray(picture.convert('L'))
        metrics = {'width': picture.width, 'height': picture.height, 'gray_std': float(gray.std()),
                   'laplacian_variance': float(cv2.Laplacian(gray, cv2.CV_64F).var())}
        flags = []
        if min(picture.size) < settings['min_side']:
            flags.append('small_image')
        if metrics['gray_std'] < settings['min_gray_std']:
            flags.append('low_contrast')
        if metrics['laplacian_variance'] < blur:
            flags.append('blurrier_than_real_crops')
        pixel_hash = hashlib.sha256(picture.tobytes()).hexdigest()
        phash = int(str(imagehash.phash(picture)), 16)
        if pixel_hash in pixels_seen:
            flags.append('exact_duplicate_of:' + pixels_seen[pixel_hash])
        else:
            near = next((other for h, other in hashes_seen if (phash ^ h).bit_count() <= settings['near_duplicate_hamming']), None)
            if near:
                flags.append('near_duplicate_of:' + near)
            pixels_seen[pixel_hash] = sample['image']
            hashes_seen.append((phash, sample['image']))
        rows.append({**sample, 'keep': not flags, 'flags': flags, 'metrics': metrics})
    return rows
