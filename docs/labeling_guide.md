# Labelling guide: SUTD aircraft_AI1 v4

This guide is the rulebook for re-checking the real labels before the main study. The aim is **consistency**: two people looking at the same image should draw the same boxes. Where a rule seems arbitrary, follow it anyway. A consistent rule teaches the detector more than each person's best guess.

The examples are crops from the raw v4 export, shown with the labels it ships with (red = missing-rivet, orange = rust, blue = scratch). **DO** panels show labels to keep or copy. **DON'T** panels show labels to fix. The CVAT workflow is at the end.

> **Team decision before batch 1:** the missing-rivet run rule (section 2.1) and the 16 px minimum size (section 3) are proposals. Agree on them in the calibration session, write the final numbers here, and do not change them once labelling starts.

## 1. Golden rules

1. **One defect, one box, one class.** Never stack two classes on the same patch of skin.
2. **Tight boxes.** Each box edge touches the outermost pixel of the defect, with at most 2–3 px of slack.
3. **Label everything you can recognise.** An unlabelled defect teaches the model that it is background.
4. **Only the aircraft.** Never box sky, ground, vegetation, vehicles or stairs.
5. **Unsure? Use `ignore`, not a guess.** Draw an `ignore` box and add a note.
6. **Check the neighbouring frames.** Frames from the same video show the same defects, so their labels should agree (section 5).

## 2. Classes

### 2.1 missing-rivet

**What it is:** fastener holes with no rivet head, seen as dark empty holes on a fastener line, often with a dark ring or smudge around them.

**How to box it:**
- One box per **run** of missing rivets on **one** fastener line.
- Split a run where at least two intact rivets interrupt it, where the line meets a panel joint or another seam, or after about 10 holes.
- **Diagonal seams:** a long axis-aligned box over a diagonal line is mostly clean skin, so split the run into short boxes along the seam. Each box should be mostly seam.
- Do not join two parallel fastener lines in one box.
- Holes are often only 3–6 px wide, so do **not** box individual holes.

![missing-rivet examples](img/labeling_guide/missing_rivet.png)

### 2.2 rust

**What it is:** corrosion, meaning brown, orange or dark-brown deposits **and** the run-off streaks that come from a specific source (a fastener, seam, fitting or drain).

**How to box it:**
- Box the source together with its streaks as one region.
- A small, clear drip stain is still rust. Keep the box tight.
- Broad grey or black weathering streaks across a whole panel, with no corrosion source, are **not** rust. Leave them unlabelled. If you cannot tell, mark the region `ignore`.

![rust examples](img/labeling_guide/rust.png)

### 2.3 scratch

**What it is:** mechanical paint damage, such as linear scratches, scrapes, scuffs, gouges and chipped paint. These have sharp edges and usually show a lighter or darker line than the surrounding paint.

**How to box it:**
- One box per mark. A tight cluster of scuffs counts as one patch and gets one box.
- An L-shaped or curved scratch gets one box if it is one continuous mark.
- **Not scratch:** soft-edged dirt, smudges or water marks; panel lines and seams; shadows; decals; antennas and other structure.

![scratch examples](img/labeling_guide/scratch.png)

### 2.4 Overlaps between classes

The most common double label in v4 is a row of empty rivet holes with dark smudges, boxed as **missing-rivet** inside a **scratch** or **rust** box. Those smudges belong to the missing-rivet defect, so keep only the missing-rivet box.

Boxes of two classes may overlap only when they are **separate defects**, for example a real scratch that crosses a rivet line, or corrosion streaks running below a row of empty holes.

![overlap examples](img/labeling_guide/overlap.png)

## 3. Size, edges and visibility

| Situation | Rule |
|---|---|
| Defect under ~16 px on its short side | Label it if you can name the class at 100–200% zoom. If you need more zoom to decide, use `ignore`. |
| Defect cut off by the image border | Label the visible part if at least about a third of it is recognisable. Otherwise use `ignore`. |
| Partly hidden (stairs, shadow) | Box only the visible part. |
| Motion blur or glare | Label it if you can still name the class. Otherwise use `ignore`. |
| Image unusable (not the aircraft, totally blurred) | Set the image status to `discard`. |

The images are stretched to 640×640 from their original aspect ratio, so defects look squashed. Box what you see. Do not try to correct the stretch.

## 4. The `ignore` label

Use `ignore` for real but ambiguous regions: the class is unclear, the defect is too small to judge, or it is mostly cut off. Ignore boxes are kept separately in `ignore_regions.json` and do **not** become training labels. Do not use `ignore` to skip work on defects you can recognise.

## 5. Consistency across frames

Images are frames sampled every 20 frames from drone videos. They appear in frame order in each CVAT job, so neighbouring images usually show the same skin.

- If a defect is labelled in one frame and still visible in the next, it must be labelled there too.
- Split long runs at the same places in neighbouring frames.
- The `flags` field on each image lists automatic warnings, such as "vs previous frame: no missing-rivet". Treat these as places to look, not as verdicts.

![missing labels between neighbouring frames](img/labeling_guide/missing_labels_pair.png)

*Frames 561 and 581 of drone video `sceneadd7`. The same rivet lines are visible in both, but the second frame has no missing-rivet labels.*

## 6. Image status

Every image has an `image_review` tag with a `status`:

| status | Meaning |
|---|---|
| `todo` | Not reviewed yet (the default). The merge step refuses batches that still contain it. |
| `done` | Every box follows this guide and nothing recognisable is missing. |
| `unsure` | Reviewed, but you want a second opinion. Write the reason in `note`. |
| `discard` | The image is unusable and will be left out of the new dataset version. Write the reason in `note`. |

## 7. CVAT workflow

The helper `tools/relabel_cvat.py` handles conversion both ways. It never modifies `data/raw`.

```powershell
# 1. Make batches (whole drone videos/photo series, about 120 images each)
.\.venv\Scripts\python.exe tools/relabel_cvat.py export --output tmp/relabel/batches

# 2. In CVAT, per batch: create a task from labels.json and images.zip, upload annotations.xml
#    as "CVAT for images 1.1", review, then export as "CVAT for images 1.1" and save the zip
#    as tmp/relabel/batches/batchNN/cvat_export.zip

# 3. Merge every batch into a new versioned source
.\.venv\Scripts\python.exe tools/relabel_cvat.py merge --batches tmp/relabel/batches --output data/raw/sutd_v4_relabel_v1
```

The merge only writes when every batch passes its checks: every image present, no `todo` status, rectangles only, known labels, and raw images unchanged. The output uses the same layout as the Roboflow export and also contains `relabel_log.json` (per-image status, notes and flags) and `ignore_regions.json`. To use it, copy `config/experiment.yaml` to a new config, point the source `path` at the new folder, set `class_map` to `missing-rivet`, `rust` and `scratch` mapping to themselves, and prepare a new export as described in [SUTD dataset preparation](prepare_detection.md). Never overwrite the active export or edit `data/raw` in place.

## 8. Quality control

- **Calibration (before batch 1):** everyone labels the same 10 images, then compares and settles disagreements. Update this guide with whatever you decide.
- **Agreement check:** two people independently label the same ~50 images, spread across videos. Report the box F1 at IoU 0.5 between them, per class.
- **Spot check:** a second person reviews 10–20% of each finished batch and sets anything doubtful to `unsure`.
- **Log rule changes** in the table below. If a rule changes mid-way, re-check the batches already finished.

| Date | Rule change | Batches re-checked |
|---|---|---|
| | | |
