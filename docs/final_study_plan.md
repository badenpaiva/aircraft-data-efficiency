# Final study: cleanup plan

Written 6 December 2026. Goal: one clean code path, then one final run that trains every GAN and every
detector cell in a single study folder. No GPU runs until the cleanup is done and a CPU smoke study passes.

**Status (6 December):** steps 0–10 are done on branch `final-study-cleanup`. The open choices below were
kept as they are, as recommended.
- **Step 0:** the commit is tagged `full-study-20261202`.
- **Tests:** `python -m pytest -q` passes.
- **Smoke study:** see the pipeline doc.

Changes beyond the plan:
- `gan.candidates_per_class` went from 400 to 1,000, because ratio 2 needs about 1,400 composites at 100% data.
- The blur check now uses only the calibrated percentile. The old version used the lower of a fixed 15
  and the percentile.
- `crack_recall`, a leftover from an older dataset, was removed.

## Decisions already made

- **Grid:** fractions 25%, 50% and 100%; seeds 0–2; yolo26n and yolo26m.
- **Arms:** baseline, classical, HQGAN at ratios 0.5 / 1 / 2, and copy-paste at the same three ratios
  (8 arms).
- **GANs are trained fresh** for every subset and class.
- **Scoring:** each detector is scored at its last epoch. Validation is never used for selection.
- **Legacy code is deleted.** Git history keeps it.
- **Analysis:** the primary and secondary comparisons and the equivalence margin are declared in the
  config before the run. The report includes 95% confidence intervals and a TOST equivalence test.
  `tools/full_study_summary.py --margin` already does this.

**GPU estimate:** about 132 h of uninterrupted GPU time.
- 27 GANs at about 3.1 h each: about 84 h.
- 144 detector cells at about 20 min each: about 48 h.

The lab PC extension covers the gap. If time runs short, the 50% fraction is the first thing to drop.

## What is wrong now

1. **There are two HQGAN pipelines.** The planned one in `src/study` waits for human review and never
   ran. The one actually used is `scripts/whole_patch_study.py`. It swaps out `runner.train_records`
   while running and writes three extra study folders (`__wp-s0/1/2`). Results end up spread over
   four folders, and the main study shows its HQGAN cells as `pending` forever.
2. **Three tools work by replacing study functions at run time:**
   - `whole_patch_study.py` replaces `train_records`.
   - `tools/prepare_wp_ratios.py` replaces `load_plan` to add ratio arms.
   - `tools/plan_pinned_study.py` replaces `nested_subsets`.
3. **Step-matched epochs are worked out by hand** in the config (50, 67). Adding ratios 1 and 2 would
   need more hand-set numbers.
4. **The blur check is calibrated in two places.** Screening applies a fixed threshold, and
   `whole_patch_study.py` then overrides it per class.
5. **GAN imports between studies.** `imports.json` and `import-gan` let one study use another study's
   GANs. A fresh run doesn't need this.
6. **FID and KID are a separate tool** (`tools/gan_quality.py`), not part of the GAN step.
7. **A failure during `finalize-test` drops the cell's link to its validation metrics** in
   `status.json`.
8. **The analysis tools have study names and arm lists written into them**
   (`full_study_summary.py`, `paired_bootstrap.py` usage).
9. **The tests can't run.** pytest isn't installed in `.venv`, and `test_run_detection_pipeline` was
   already failing at HEAD.
10. **Legacy code:** the YOLOX backend and its config, the human-review/CVAT queue flow, the v1
    pipeline scripts, and one-off tools.

## Steps

0. **Record the current state.** Commit the uncommitted work as the record of
   `20261202_sutdv4relabel_full` and tag it. Studies made with that code stay readable only from that
   commit.
1. **One HQGAN path in `src/study`.**
   - Move skin placement, strip runs, GAN and real sources, and per-class blur calibration into
     `src/study/augmentation.py`.
   - `train_records` builds HQGAN and copy-paste training sets directly.
   - Composites are prepared per subset by `detection_study.py composites` (or automatically on
     `run`), inside the one study folder.
   - Delete `scripts/whole_patch_study.py`, `tools/prepare_wp_ratios.py`, the review-gated
     `propose_placements`, `blend` and `approved_composites`, and `ReviewRequired`.
2. **Arms come from the config.**
   - Arm kinds: `baseline`, `classical`, `hqgan`, `copypaste`. HQGAN and copy-paste take a
     `ratios: [0.5, 1, 2]` list that expands to one arm per ratio.
   - Smaller ratios use the first part of the same composite pool, and an HQGAN arm and a copy-paste
     arm with the same ratio share placements.
   - Step-matched epochs are computed from the arm: epochs = base / (1 + added images per real image).
     Hand-set epochs are removed.
3. **Subsets.** Use the built-in nested sampler for 25/50/100. Delete `tools/plan_pinned_study.py` and
   `subsets_from`, since a fresh run doesn't need to match old studies. Check the 50% class balance
   when planning.
4. **Screening.** Each class's blur threshold is a percentile of that subset's real crops (config
   `screening.blur_percentile: 5`), set inside screening itself.
5. **GANs.**
   - Keep the per-class configs (rivet strips at 32×128; square 64 px for rust and scratch).
   - Remove `imports.json` and `import-gan`.
   - After each GAN, write FID, KID, the real-vs-real reference and a nearest-crop memorisation check
     to `gan/<subset>/<class>/quality.json`. These are reported, not used as a gate.
6. **Runner.**
   - A failed `finalize-test` keeps the cell's validation link.
   - `finalize-test` refuses to run unless the config declares its hypotheses and margin
     (`statistics.primary`, `secondary`, `equivalence_margin`), and records them in `test_lock.json`.
   - Keep the fallback for a truncated `last.pt`.
7. **Analysis.** Merge `full_study_summary.py` and `paired_bootstrap.py` into `detection_study.py report`:
   - arms found from the plan;
   - per-cell and pooled differences;
   - seed-level t-tests with 95% confidence intervals, TOST and Holm correction;
   - an image bootstrap;
   - a per-class table;
   - GAN quality.
8. **Delete legacy code.**
   - The YOLOX backend, its `yolox:` config block and `scripts/verify_yolox.py`.
   - `src/study/cvat.py` and the `review`, `screen`, `cvat-export`, `cvat-import`,
     `propose-placements` and `blend` commands, with `tests/test_cvat.py`.
   - v1 pipeline scripts and one-off tools that the final study doesn't use. Each file is checked
     with grep before it goes; dataset preparation (`tools/prepare_detection.py`) stays.
9. **Tests.**
   - Add pytest to `requirements-study.txt` and install it.
   - Fix or delete the failing pipeline test.
   - Add tests for arm expansion, epoch matching, nested ratio pools and shared placements.
   - Pass gate: a smoke study (`plan --smoke`) runs every arm end to end on the CPU.
10. **Docs and config.** One config, `config/studies/<date>_sutdv4relabel_final.yaml`. Rewrite
    `docs/next_steps.md` and `docs/pipeline.md` for the single path.

## Open choices: settle before the plan is frozen

Recommendation for all three: keep them as they are, and list them as deviations in the paper.
- **Classes in composites.** Composites rotate through the classes equally rather than following
  class frequency.
- **Rust and scratch resolution.** Their GANs run at 64 px; HQGAN uses 128 px for skin damage.
- **Classical augmentation.** The recipe has no scaling; HQGAN's includes 80–120% scaling.

## Final run order

`plan` → `gan` (27 GANs, inspect sheets and `quality.json`) → `composites` → `run` (144 cells) →
`report` on validation → declare and commit the hypotheses → `finalize-test` once.
