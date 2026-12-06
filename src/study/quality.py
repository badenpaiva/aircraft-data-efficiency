"""Generation quality of one GAN: FID, KID and a nearest-crop memorisation check.

Generated samples are compared with the real training crops of the same subset and class, resized to
the generator's output shape as in training. Features are the standard FID Inception-v3 pool features
(pytorch-fid, pt_inception-2015-12-05; the weights download on first use).

- fid: all samples against all real crops. Biased upward at small n (a 25% subset has 100-700 crops).
- kid_x1000: unbiased KID, cubic polynomial kernel, mean and std over random subsets of 100.
- fid_floor / fid_gan_half: the real crops are split into random halves A and B; fid_floor = FID(B, A),
  fid_gan_half = FID(|B| samples, A). Same set sizes, so the two compare directly.
- kid_floor_x1000: KID(B, A).
- memorisation: each sample's distance to its nearest real crop, against each real crop's distance to
  its nearest other real crop. near_copy_fraction is the share of samples closer to a real crop than
  the 5th percentile of the real-real distances. Neighbouring segments of one rivet row are close to
  each other, which makes that reference strict for strip crops.
"""
import numpy as np
from PIL import Image
from scipy import linalg
import torch

from detection_pipeline import resolve

_MODEL = {}


def inception(device):
    if device not in _MODEL:
        from pytorch_fid.inception import InceptionV3
        _MODEL[device] = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    return _MODEL[device]


def load_images(paths, size=None):
    """Float tensor (n,3,h,w) in [0,1]; size=(w,h) resizes bilinearly, as PatchDataset does."""
    out = []
    for p in paths:
        with Image.open(resolve(p)) as im:
            im = im.convert('RGB')
            if size is not None and im.size != size:
                im = im.resize(size, Image.Resampling.BILINEAR)
            out.append(np.asarray(im, dtype=np.float32) / 255.0)
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2)


@torch.no_grad()
def features(images, device, batch=100):
    model = inception(device)
    feats = [model(images[i:i + batch].to(device))[0].flatten(1).double().cpu() for i in range(0, len(images), batch)]
    return torch.cat(feats).numpy()


def fid(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(len(s1)) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean.real))


def kid(a, b, rng, subsets=100, subset_size=100):
    """Unbiased MMD^2 with k(x,y) = (x.y/d + 1)^3 over random subsets (Binkowski et al. 2018)."""
    d = a.shape[1]; m = min(subset_size, len(a), len(b))
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]; y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))


def nearest(a, b, exclude_self=False):
    """Euclidean distance from each row of a to its nearest row of b."""
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    if exclude_self:
        np.fill_diagonal(d2, np.inf)
    return np.sqrt(np.maximum(d2.min(1), 0))


def measure(fake_paths, real_paths, device, seed=0):
    """Quality numbers for one GAN; fake images set the size the real crops are resized to."""
    if len(real_paths) < 4 or len(fake_paths) < 4:
        raise ValueError('Quality needs at least four real crops and four samples')
    with Image.open(resolve(fake_paths[0])) as im:
        size = im.size
    rng = np.random.default_rng(seed)
    fr = features(load_images(real_paths, size), device)
    ff = features(load_images(fake_paths), device)
    order = rng.permutation(len(fr)); half = len(fr) // 2
    ra, rb = fr[order[:half]], fr[order[half:2 * half]]
    fg = ff[rng.choice(len(ff), min(half, len(ff)), replace=False)]
    k, ks = kid(ff, fr, rng); kf, kfs = kid(rb, ra, rng)
    fake_nn, real_nn = nearest(ff, fr), nearest(fr, fr, exclude_self=True)
    cutoff = float(np.percentile(real_nn, 5))
    return {'shape_wh': list(size), 'n_fake': len(ff), 'n_real': len(fr),
            'fid': fid(ff, fr), 'kid_x1000': 1000 * k, 'kid_std_x1000': 1000 * ks,
            'fid_gan_half': fid(fg, ra), 'fid_floor': fid(rb, ra),
            'kid_floor_x1000': 1000 * kf, 'kid_floor_std_x1000': 1000 * kfs,
            'memorisation': {'median_fake_to_real': float(np.median(fake_nn)),
                             'median_real_to_real': float(np.median(real_nn)),
                             'real_to_real_p5': cutoff, 'near_copy_fraction': float((fake_nn < cutoff).mean())},
            'features': 'pytorch-fid InceptionV3 pool3 (pt_inception-2015-12-05)', 'seed': seed}
