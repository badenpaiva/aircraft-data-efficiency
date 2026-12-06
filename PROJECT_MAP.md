# Project map

Start with [README](README.md) for the question and [pipeline](docs/pipeline.md) for commands.

| Folder or file | What it contains |
|---|---|
| `config/` | `detection_study.yaml` (the study), `experiment.yaml` (relabel v1 data), `experiment_sutd_v4.yaml` (original labels), GAN configs, `reviews/` (relabel review records) |
| `data/raw/` | Original dataset downloads; keep unchanged |
| `data/interim/` | Derived working data such as standalone GAN training crops |
| `data/processed/` | Prepared detector datasets, labels, split and group manifests |
| `results/studies/` | Study folders: plan, subsets, GANs, composites, detector runs, metrics, report |
| `results/hqgan/` | Standalone GAN pilots |
| `scripts/` | `detection_study.py` (the study), `setup_detection_study.py`, and `prepare_hqgan.py` / `train_hqgan.py` for GAN pilots |
| `src/study/` | Planning and subsets (`runner`, `data`), GANs (`gan`, `screening`, `quality`), augmentation (`augmentation`, `composites`), detectors (`backends`), evaluation (`metrics`, `bootstrap`) and reporting (`report`) |
| `src/augmentation/hqgan/` | GAN crops, generator and discriminator, training |
| `src/detection_pipeline.py` | Paths, hashing, configuration and dataset checks |
| `src/training_progress.py` | Progress and ETA reporting |
| `tools/` | Dataset preparation (`prepare_detection.py`, `relabel_cvat.py`), annotation geometry and dataset audits |
| `tests/` | Regression tests (`python -m pytest -q`) |
| `paper/` | Paper drafts (not tracked) |
| `tmp/` | Disposable previews and test scratch |
| `.ultralytics/` | Ultralytics settings |
| Root `*.pt` files | Pretrained detector weights; plans record their hashes |

## What must be kept

Raw data, prepared datasets, study folders and pretrained weights. Plans and manifests refer to their
paths and hashes, and moving or deleting them stops resume and verification. `tmp/` can be deleted at any
time. Do not delete `*.tmp` files inside a running study: they are atomic-write intermediates.

Studies are bound to the code that planned them (`code_identity` in `plan.json`). To work with an older
study, check out the tag or commit it was made with.
