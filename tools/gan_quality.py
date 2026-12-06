"""FID and KID of each GAN's saved candidates against the real training crops it learned from.

For every <study>/gan/<subset>/<class>/candidates/ folder, the generated samples (the exact images
the study pasted) are compared with the real crops of that subset and class: patches_<class>/ when
the class had its own crop rule (the rivet strips), otherwise patches/. Real crops are resized to the
generator's output shape first, as in training, so both sides have the same resolution.

Features are the standard FID Inception-v3 pool features (pytorch-fid, pt_inception-2015-12-05).

Reported per GAN:
  fid           all candidates against all real crops (comparable in spirit to HQGAN's Table I,
                but FID is biased upward at small n: 25% subsets have only 107-268 real crops).
  kid           unbiased KID (cubic polynomial kernel), mean and std over random subsets; x1000.
                Prefer it for comparisons across subsets, because it is unbiased in n.
  fid_floor / fid_gan_half
                the real crops are split into random halves A and B. fid_floor = FID(B, A) is the
                score two real samples of this size get; fid_gan_half = FID(GAN subsample of |B|, A)
                uses the same set sizes, so the two are directly comparable.
  kid_floor     KID(B, A), the same reference for KID.

Writes <study>/report/gan_quality.json and .csv.

Usage:
  python tools/gan_quality.py --study results/studies/20261202_sutdv4relabel_full [--device auto]
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import linalg
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_images(paths, size=None):
    """Float tensor (n,3,h,w) in [0,1]; size=(w,h) resizes bilinearly, as PatchDataset does."""
    out = []
    for p in paths:
        with Image.open(p) as im:
            im = im.convert('RGB')
            if size is not None and im.size != size:
                im = im.resize(size, Image.Resampling.BILINEAR)
            out.append(np.asarray(im, dtype=np.float32) / 255.0)
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2)


@torch.no_grad()
def features(model, images, device, batch=100):
    feats = []
    for i in range(0, len(images), batch):
        f = model(images[i:i + batch].to(device))[0]
        feats.append(f.squeeze(-1).squeeze(-1).double().cpu())
    return torch.cat(feats).numpy()


def fid(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1 @ s2, disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(len(s1)) * 1e-6
        covmean = linalg.sqrtm((s1 + eps) @ (s2 + eps))
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def kid(a, b, rng, subsets=100, subset_size=100):
    """Unbiased MMD^2 with k(x,y) = (x.y/d + 1)^3, averaged over random subsets (Binkowski et al.)."""
    d = a.shape[1]; m = min(subset_size, len(a), len(b))
    vals = []
    for _ in range(subsets):
        x = a[rng.choice(len(a), m, replace=False)]; y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    vals = np.array(vals)
    return float(vals.mean()), float(vals.std())


def gan_folders(study):
    for subset in sorted(p for p in (study / 'gan').iterdir() if p.is_dir()):
        for cand in sorted(subset.glob('*/candidates')):
            if (cand / 'samples.json').exists():
                yield subset, cand.parent.name, cand


def real_crops(subset, class_name):
    own = subset / f'patches_{class_name}'
    patch_dir = own if (own / 'patches.json').exists() else subset / 'patches'
    rows = [r for r in json.loads((patch_dir / 'patches.json').read_text()) if r['class_name'] == class_name]
    return patch_dir, [patch_dir / r['patch'] for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    from pytorch_fid.inception import InceptionV3
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
    study = (ROOT / args.study).resolve() if not Path(args.study).is_absolute() else Path(args.study)

    rows = []
    for subset, class_name, cand in gan_folders(study):
        rng = np.random.default_rng(args.seed)
        fake_paths = [cand / r['image'] for r in json.loads((cand / 'samples.json').read_text())]
        with Image.open(fake_paths[0]) as im:
            size = im.size
        patch_dir, real_paths = real_crops(subset, class_name)
        fr = features(model, load_images(real_paths, size), device)
        ff = features(model, load_images(fake_paths), device)
        order = rng.permutation(len(fr)); half = len(fr) // 2
        ra, rb = fr[order[:half]], fr[order[half:2 * half]]
        fg = ff[rng.choice(len(ff), min(half, len(ff)), replace=False)]
        k, ks = kid(ff, fr, rng); kf, kfs = kid(rb, ra, rng)
        row = {'subset': subset.name, 'class': class_name, 'shape_wh': f'{size[0]}x{size[1]}',
               'n_fake': len(ff), 'n_real': len(fr), 'real_dir': patch_dir.relative_to(ROOT).as_posix(),
               'fid': fid(ff, fr), 'kid_x1000': 1000 * k, 'kid_std_x1000': 1000 * ks,
               'fid_gan_half': fid(fg, ra), 'fid_floor': fid(rb, ra),
               'kid_floor_x1000': 1000 * kf, 'kid_floor_std_x1000': 1000 * kfs}
        rows.append(row)
        print(f"{row['subset']:14s} {class_name:14s} n_real={len(fr):5d}  FID={row['fid']:7.1f}  "
              f"KIDx1000={row['kid_x1000']:6.1f}±{row['kid_std_x1000']:4.1f}  "
              f"half: GAN {row['fid_gan_half']:7.1f} vs real-real {row['fid_floor']:7.1f}  "
              f"KID floor {row['kid_floor_x1000']:5.1f}", flush=True)

    out = study / 'report'; out.mkdir(exist_ok=True)
    meta = {'features': 'pytorch-fid InceptionV3 pool3 (pt_inception-2015-12-05)', 'kid_kernel': '(x.y/d+1)^3',
            'kid_subsets': 100, 'kid_subset_size': 100, 'seed': args.seed}
    (out / 'gan_quality.json').write_text(json.dumps({'meta': meta, 'rows': rows}, indent=1))
    with open(out / 'gan_quality.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f'Wrote {out / "gan_quality.json"} and .csv')
    return 0


if __name__ == '__main__':
    sys.exit(main())
