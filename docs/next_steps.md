# Status and history

## Now (6 December 2026)

The code was cleaned up for one final study; see [final study plan](final_study_plan.md) and
[pipeline](pipeline.md). No study has been run with the new code yet. Next:

1. On the GPU machine: `python -m pytest -q`, then the CPU smoke study.
2. The analysis in `config/detection_study.yaml` (`statistics`) is confirmed as written (6 December):
   - primary family: HQGAN − baseline at ratios 0.5, 1 and 2;
   - secondary family: HQGAN − copy-paste and HQGAN − classical at each ratio, plus copy-paste and
     classical against baseline;
   - equivalence margin: ±0.02 mAP50.

   `plan` freezes it.
3. Plan and run the final study in the order in [pipeline](pipeline.md#run-order).
4. Before the GPU machine goes, copy off `results/`, `data/interim/` and `data/processed/`, which are not
   in git.

## History

Each study is bound to the code that planned it. The details of each step are in the git history of this
file.

- **First study (November 2026).** The first study used a leaky similarity split and GAN method v1. The
  GAN memorised small subsets and produced texture on large ones. 60 HQGAN detector runs showed no
  benefit. Audit: 46% of validation frames sat within one sampling step of a training frame, and 32% of
  boxes in consecutive frames had no matching box.
- **Data fixes (10–21 November).** The split was redone by capture unit (683/106/194 images). The relabel
  to a written convention (v1) beat the old labels in all four cells, by +0.069 to +0.087 mAP50 at 100%.
- **GAN v2 (11–22 November).** Changes: train-mode fakes, diffusion noise on the input image, averaged
  weights, a frozen EfficientNet-B0 discriminator backbone and DiffAugment. Samples became recognisable
  defects.
- **Long study `20261121_sutdv4relabel_long`.** 1,000-kimg GANs, 100 epochs. HQGAN was 0.02–0.03 mAP50
  worse at 100%, all of it from missing-rivet. Causes: square rivet patches squeezed into thin boxes,
  unequal optimizer steps, last-epoch scoring and placements off the aircraft.
- **Full study `20261202_sutdv4relabel_full` (tag `full-study-20261202`).**
  - **Changes:** a 32×128 strip generator for rivets, skin placement, step-matched epochs and a copy-paste
    control.
  - **Validation:** HQGAN − baseline was +0.005 mAP50 pooled (95% CI −0.006 to +0.015; at most +0.013;
    equivalent within ±0.02, TOST p = 0.004). HQGAN − copy-paste was +0.004 (at most +0.013). The rivet
    loss mostly went (−0.015 at 100%).
  - **Exploratory:** +0.015 at 25% data, and a gain on rust.
  - **GAN quality:** FID 33–77 and KID×1000 1.7–7.8. At 25% data the GANs were as close to the real crops
    as two random halves of the real crops; at 100% they were measurably further.
  - **Not done:** the test split was not scored.
