# Aircraft data efficiency

Does HQGAN-style generative augmentation still help aircraft skin defect detection as labelled data
shrinks? The data is **SUTD aircraft_AI1 v4** (relabel v1), with three classes: `missing-rivet`, `rust`
and `scratch`.

For every nested real-data subset (25%, 50%, 100%; seeds 0–2), the pipeline:
1. trains one GAN per class on that subset's crops only;
2. screens the samples;
3. pastes them near real defects on aircraft skin;
4. trains YOLO26n and YOLO26m detectors.

The detectors are compared with real-only training, classical augmentation and a copy-paste control that
pastes the real crops into the same places. The analysis, including an equivalence margin, is fixed in the
config before any run.

| Document | Purpose |
|---|---|
| [Pipeline](docs/pipeline.md) | Setup, the run order of the final study, what to check, and how to read the report |
| [Final study plan](docs/final_study_plan.md) | Why the code was cleaned up, the decisions made, and what remains |
| [Next steps](docs/next_steps.md) | Status and history of the earlier studies |
| [Dataset preparation](docs/prepare_detection.md) | SUTD source, class mapping, splits and provenance |
| [Labelling guide](docs/labeling_guide.md) | The convention behind relabel v1 |
| [HQGAN design](docs/hqgan.md) | Model settings, reconstruction choices and limitations |
| [Project map](PROJECT_MAP.md) | What each folder contains and what must be kept |

Configuration: `config/detection_study.yaml` (the study), `config/experiment.yaml` (the dataset), and
`config/hqgan_sutd_projected_b16.yaml` with `config/hqgan_sutd_rivet_strips_b16.yaml` (the GANs).

Earlier studies in `results/studies/` are records of earlier code. Each plan names the code it needs:
`results/studies/20261202_sutdv4relabel_full` and its `__wp-s*` studies need tag `full-study-20261202`.
