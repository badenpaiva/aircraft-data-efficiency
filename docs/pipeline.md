# Study pipeline

One config, one study folder, one command per step: `scripts/detection_study.py`. Every step resumes
after an interruption: rerun the same command. Dataset definitions are in
[dataset preparation](prepare_detection.md), and the GAN is described in [HQGAN design](hqgan.md).

## The final study

`config/detection_study.yaml`:

| Setting | Value |
|---|---|
| Dataset | SUTD aircraft_AI1 v4, relabel v1, split by capture unit (`config/experiment.yaml`) |
| Classes | missing-rivet, rust, scratch |
| Real training fractions | 25%, 50%, 100%: nested, whole capture groups |
| Seeds | 0, 1, 2 (each seed draws its own subsets) |
| Detectors | YOLO26n (2.6M parameters) and YOLO26m (21.9M) |
| Arms | `baseline`; `classical`; `hqgan_0p5/1p0/2p0`; `copypaste_0p5/1p0/2p0` |
| GANs | 27 (one per class and subset); 62,500 steps at batch 16 = 1,000 kimg; 1,000 samples each |
| Detectors | 144 cells; 100 epochs for baseline, step-matched for the rest; 640 px, batch 8, AdamW, lr 0.001 |
| Scoring | Last epoch on the validation split; the test split once at the end |
| Analysis | Declared in the config: HQGAN vs baseline at each ratio is primary, with an equivalence margin of 0.02 mAP50 |

**Arms.**
- `classical` adds one rotated, flipped and noised copy of each real image.
- `hqgan_<r>` adds r composites per real image: each composite is a real training image with screened GAN
  samples pasted near a real defect on skin-coloured pixels.
- `copypaste_<r>` pastes the subset's real training crops into the same placements, so the two differ only
  in the pasted pixels.
- Smaller ratios use the first part of the same composite order.

**Step matching.** With `training.step_matched`, each arm trains for
`round(100 / (1 + added images per real image))` epochs: 50 for classical, 67 / 50 / 33 for ratios
0.5 / 1 / 2. Every arm then takes about the same number of optimizer steps.

**Rough GPU time on an RTX 2070:**
- GANs: about 3.1 h each, about 84 h in all.
- Detector cells: about 20 min each, about 48 h in all.

## Setup on the training machine

From the repository root in PowerShell:

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-study.txt
# NVIDIA GPU: replace the CPU-only PyTorch with the CUDA build of the same version.
& $python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
& $python scripts/setup_detection_study.py
& $python -m pytest -q
```

- **Data is not in git.** Copy `data/processed/sutd_v4_relabel_v1_units` from the machine that prepared it.
- **Setup output.** Setup fetches the detector weights and ends with one line saying whether PyTorch can
  use a GPU.
- **Device.** Every command takes `--device` (default `auto`: the first CUDA GPU). A resumed GAN must use
  the device it started on.
- **Memory.** YOLO26m peaks at about 4.5 GiB at batch 8 on the 8 GiB RTX 2070.

## Run order

```powershell
# 0. Optional gate: the whole pipeline on 9-image subsets, 1 epoch, 2 GAN steps, on the CPU (~15 min).
& $python scripts/detection_study.py plan --smoke
$smoke = 'results/studies/smoke/detection_study'
& $python scripts/detection_study.py gan --study $smoke --device cpu
& $python scripts/detection_study.py run --study $smoke --device cpu

# 1. Freeze the study: subsets, expanded arms, epochs, hypotheses, code, data and weight hashes.
& $python scripts/detection_study.py plan
$study = 'results/studies/detection_study'

# 2. Baseline and classical cells need no GAN; they can run first.
& $python scripts/detection_study.py run --study $study --arms baseline classical

# 3. GANs. Pilot one subset first; look at its sheets and quality.json before the rest.
& $python scripts/detection_study.py gan --study $study --subset seed0_f10000
& $python scripts/detection_study.py gan --study $study

# 4. Composites and their review sheets (run builds them too, but look first).
& $python scripts/detection_study.py composites --study $study

# 5. The remaining cells, then the report on validation.
& $python scripts/detection_study.py run --study $study
& $python scripts/detection_study.py report --study $study

# 6. Once, at the end: the reserved test split.
& $python scripts/detection_study.py finalize-test --study $study
```

`run` and `finalize-test` take `--models`, `--arms`, `--limit-jobs` and `--retry-failed`. Completed cells are
skipped, and an interrupted detector resumes from its last checkpoint. If that checkpoint is truncated, the
cell starts again and the broken folder is kept as `<run>_unreadable_N`.

**Frozen code.** The plan records a hash of `src/study`, `src/augmentation/hqgan`, `src/detection_pipeline.py`
and `src/training_progress.py`. Editing any of them makes every command refuse the study, so finish the code
first and plan last. Analysis-only scripts in `tools/` are outside the hash.

## What to check between steps

- **After each GAN:** look at
  - `gan/<subset>/<class>/training/sheets/step_*.png`: the samples should look like defects, not texture
    or copies;
  - `losses.jsonl`: the diffusion horizon should stay well below 500;
  - `quality.json`: FID and KID next to the same-size real-vs-real reference, and the near-copy fraction.
- **After composites:** check `augmentation/<subset>/<kind>/sheet.jpg` (48 zoomed composites, pasted boxes in
  red) and the `stats` in `placements.json`, especially `fallbacks`.
- **Screening.** Screening keeps a GAN sample only if it has none of these problems:
  - it is too small;
  - it has too little contrast;
  - it is blurrier than the 5th percentile of the subset's real crops of that class;
  - it duplicates an earlier sample, exactly or nearly.

  Results are in `gan/<subset>/<class>/screening.json`.

## Study folder

| Path | Contents |
|---|---|
| `plan.json`, `status.json` | Frozen plan; state of each detector cell |
| `subsets/<subset>/` | Real training images of each subset |
| `gan/<subset>/patches*/` | Real training crops (the GAN's data and the copy-paste candidates) |
| `gan/<subset>/<class>/` | `training/`, `candidates/`, `screening.json`, `quality.json` |
| `augmentation/<subset>/classical/` | Classical copies |
| `augmentation/<subset>/placements.json`, `hqgan/`, `copypaste/` | Shared placements and composites |
| `runs/<job>/` | `job.json`, `training/`, `val/` and `test/` metrics, predictions and previews |
| `report/` | Tables, `declared_comparisons.csv`, `gan_quality.csv`, `results.md`, figures |
| `test_lock.json` | Written by `finalize-test`, with the analysis it was run under |

A job such as `seed0_f02500__hqgan_0p5__yolo26m` means seed 0, 25% real training data, HQGAN at ratio 0.5,
and YOLO26m. Scores are fractions: 0.164 means 16.4% mAP50.

## Reading the report

`report/results.md` lists the declared comparisons, pooled over models, fractions and seeds. Each row gives:
- the mean difference and its 95% interval over seeds;
- **at most**: the one-sided 95% upper bound on the gain;
- the TOST p for equivalence within ±0.02;
- the t-test p, Holm-corrected within its family;
- an image-bootstrap interval.

Per cell, per fraction and per class rows are in `declared_comparisons.csv`. Only the primary family's pooled
rows are confirmatory; everything else is descriptive. A null result with a small "at most" bound is a
finding: HQGAN adds no more than that bound.

## Single-class GAN pilots outside a study

```powershell
& $python scripts/prepare_hqgan.py --output data/interim/sutd_v4_relabel_v1_units_gan_patches
& $python scripts/train_hqgan.py --config config/hqgan_sutd_projected_b16.yaml --class-name rust --steps 62500 --name pilot_rust
```
