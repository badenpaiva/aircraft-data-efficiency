# Detection study results

**Provisional dataset and HQGAN reconstruction: not a certified paper reproduction.**

Plan: `e313ff5d214e8363550ada86124153ed20fc706248ec2e77a88a1c54087a1b05`
Code: `6ba8b2b357462a1aed64d388b053ba685c9ae653d1625f0d6772d9138bdbc340`
Planned detector cells: 144. Status: {'complete': 144}.
Completed validation metrics: 144; test metrics: 144.

## Measured results

| Split | Model | Arm | Fraction | Seeds | mAP50 mean | mAP50-95 mean |
|---|---|---|---:|---:|---:|---:|
| test | yolo26m | baseline | 0.25 | 3 | 0.1472 | 0.0460 |
| test | yolo26m | baseline | 0.5 | 3 | 0.1906 | 0.0610 |
| test | yolo26m | baseline | 1 | 3 | 0.2041 | 0.0652 |
| test | yolo26m | classical | 0.25 | 3 | 0.1627 | 0.0524 |
| test | yolo26m | classical | 0.5 | 3 | 0.1841 | 0.0601 |
| test | yolo26m | classical | 1 | 3 | 0.1957 | 0.0642 |
| test | yolo26m | copypaste_0p5 | 0.25 | 3 | 0.1589 | 0.0489 |
| test | yolo26m | copypaste_0p5 | 0.5 | 3 | 0.1815 | 0.0577 |
| test | yolo26m | copypaste_0p5 | 1 | 3 | 0.2050 | 0.0641 |
| test | yolo26m | copypaste_1p0 | 0.25 | 3 | 0.1512 | 0.0465 |
| test | yolo26m | copypaste_1p0 | 0.5 | 3 | 0.1880 | 0.0606 |
| test | yolo26m | copypaste_1p0 | 1 | 3 | 0.2066 | 0.0659 |
| test | yolo26m | copypaste_2p0 | 0.25 | 3 | 0.1675 | 0.0505 |
| test | yolo26m | copypaste_2p0 | 0.5 | 3 | 0.1847 | 0.0603 |
| test | yolo26m | copypaste_2p0 | 1 | 3 | 0.1909 | 0.0613 |
| test | yolo26m | hqgan_0p5 | 0.25 | 3 | 0.1572 | 0.0484 |
| test | yolo26m | hqgan_0p5 | 0.5 | 3 | 0.1931 | 0.0592 |
| test | yolo26m | hqgan_0p5 | 1 | 3 | 0.1948 | 0.0639 |
| test | yolo26m | hqgan_1p0 | 0.25 | 3 | 0.1629 | 0.0519 |
| test | yolo26m | hqgan_1p0 | 0.5 | 3 | 0.1818 | 0.0575 |
| test | yolo26m | hqgan_1p0 | 1 | 3 | 0.1945 | 0.0647 |
| test | yolo26m | hqgan_2p0 | 0.25 | 3 | 0.1586 | 0.0504 |
| test | yolo26m | hqgan_2p0 | 0.5 | 3 | 0.1833 | 0.0589 |
| test | yolo26m | hqgan_2p0 | 1 | 3 | 0.1953 | 0.0611 |
| test | yolo26n | baseline | 0.25 | 3 | 0.1997 | 0.0639 |
| test | yolo26n | baseline | 0.5 | 3 | 0.2260 | 0.0767 |
| test | yolo26n | baseline | 1 | 3 | 0.2341 | 0.0816 |
| test | yolo26n | classical | 0.25 | 3 | 0.1843 | 0.0607 |
| test | yolo26n | classical | 0.5 | 3 | 0.2195 | 0.0707 |
| test | yolo26n | classical | 1 | 3 | 0.2187 | 0.0749 |
| test | yolo26n | copypaste_0p5 | 0.25 | 3 | 0.1891 | 0.0625 |
| test | yolo26n | copypaste_0p5 | 0.5 | 3 | 0.2231 | 0.0748 |
| test | yolo26n | copypaste_0p5 | 1 | 3 | 0.2302 | 0.0788 |
| test | yolo26n | copypaste_1p0 | 0.25 | 3 | 0.1871 | 0.0602 |
| test | yolo26n | copypaste_1p0 | 0.5 | 3 | 0.2243 | 0.0703 |
| test | yolo26n | copypaste_1p0 | 1 | 3 | 0.2246 | 0.0745 |
| test | yolo26n | copypaste_2p0 | 0.25 | 3 | 0.1953 | 0.0636 |
| test | yolo26n | copypaste_2p0 | 0.5 | 3 | 0.2191 | 0.0721 |
| test | yolo26n | copypaste_2p0 | 1 | 3 | 0.2205 | 0.0743 |
| test | yolo26n | hqgan_0p5 | 0.25 | 3 | 0.1889 | 0.0615 |
| test | yolo26n | hqgan_0p5 | 0.5 | 3 | 0.2261 | 0.0745 |
| test | yolo26n | hqgan_0p5 | 1 | 3 | 0.2278 | 0.0801 |
| test | yolo26n | hqgan_1p0 | 0.25 | 3 | 0.2020 | 0.0654 |
| test | yolo26n | hqgan_1p0 | 0.5 | 3 | 0.2154 | 0.0700 |
| test | yolo26n | hqgan_1p0 | 1 | 3 | 0.2174 | 0.0737 |
| test | yolo26n | hqgan_2p0 | 0.25 | 3 | 0.1882 | 0.0591 |
| test | yolo26n | hqgan_2p0 | 0.5 | 3 | 0.2211 | 0.0741 |
| test | yolo26n | hqgan_2p0 | 1 | 3 | 0.2214 | 0.0759 |
| val | yolo26m | baseline | 0.25 | 3 | 0.0993 | 0.0354 |
| val | yolo26m | baseline | 0.5 | 3 | 0.1561 | 0.0574 |
| val | yolo26m | baseline | 1 | 3 | 0.1719 | 0.0644 |
| val | yolo26m | classical | 0.25 | 3 | 0.1004 | 0.0381 |
| val | yolo26m | classical | 0.5 | 3 | 0.1590 | 0.0613 |
| val | yolo26m | classical | 1 | 3 | 0.1689 | 0.0651 |
| val | yolo26m | copypaste_0p5 | 0.25 | 3 | 0.0956 | 0.0321 |
| val | yolo26m | copypaste_0p5 | 0.5 | 3 | 0.1544 | 0.0614 |
| val | yolo26m | copypaste_0p5 | 1 | 3 | 0.1600 | 0.0584 |
| val | yolo26m | copypaste_1p0 | 0.25 | 3 | 0.1171 | 0.0397 |
| val | yolo26m | copypaste_1p0 | 0.5 | 3 | 0.1636 | 0.0631 |
| val | yolo26m | copypaste_1p0 | 1 | 3 | 0.1665 | 0.0636 |
| val | yolo26m | copypaste_2p0 | 0.25 | 3 | 0.1078 | 0.0406 |
| val | yolo26m | copypaste_2p0 | 0.5 | 3 | 0.1642 | 0.0604 |
| val | yolo26m | copypaste_2p0 | 1 | 3 | 0.1661 | 0.0612 |
| val | yolo26m | hqgan_0p5 | 0.25 | 3 | 0.0991 | 0.0356 |
| val | yolo26m | hqgan_0p5 | 0.5 | 3 | 0.1687 | 0.0645 |
| val | yolo26m | hqgan_0p5 | 1 | 3 | 0.1683 | 0.0636 |
| val | yolo26m | hqgan_1p0 | 0.25 | 3 | 0.1122 | 0.0386 |
| val | yolo26m | hqgan_1p0 | 0.5 | 3 | 0.1599 | 0.0628 |
| val | yolo26m | hqgan_1p0 | 1 | 3 | 0.1603 | 0.0618 |
| val | yolo26m | hqgan_2p0 | 0.25 | 3 | 0.0952 | 0.0334 |
| val | yolo26m | hqgan_2p0 | 0.5 | 3 | 0.1658 | 0.0621 |
| val | yolo26m | hqgan_2p0 | 1 | 3 | 0.1641 | 0.0594 |
| val | yolo26n | baseline | 0.25 | 3 | 0.0967 | 0.0345 |
| val | yolo26n | baseline | 0.5 | 3 | 0.1833 | 0.0635 |
| val | yolo26n | baseline | 1 | 3 | 0.1847 | 0.0665 |
| val | yolo26n | classical | 0.25 | 3 | 0.0983 | 0.0348 |
| val | yolo26n | classical | 0.5 | 3 | 0.1550 | 0.0508 |
| val | yolo26n | classical | 1 | 3 | 0.1748 | 0.0643 |
| val | yolo26n | copypaste_0p5 | 0.25 | 3 | 0.1063 | 0.0360 |
| val | yolo26n | copypaste_0p5 | 0.5 | 3 | 0.1635 | 0.0588 |
| val | yolo26n | copypaste_0p5 | 1 | 3 | 0.1755 | 0.0621 |
| val | yolo26n | copypaste_1p0 | 0.25 | 3 | 0.1057 | 0.0366 |
| val | yolo26n | copypaste_1p0 | 0.5 | 3 | 0.1532 | 0.0546 |
| val | yolo26n | copypaste_1p0 | 1 | 3 | 0.1828 | 0.0632 |
| val | yolo26n | copypaste_2p0 | 0.25 | 3 | 0.1115 | 0.0400 |
| val | yolo26n | copypaste_2p0 | 0.5 | 3 | 0.1647 | 0.0576 |
| val | yolo26n | copypaste_2p0 | 1 | 3 | 0.1770 | 0.0654 |
| val | yolo26n | hqgan_0p5 | 0.25 | 3 | 0.1152 | 0.0404 |
| val | yolo26n | hqgan_0p5 | 0.5 | 3 | 0.1703 | 0.0606 |
| val | yolo26n | hqgan_0p5 | 1 | 3 | 0.1633 | 0.0597 |
| val | yolo26n | hqgan_1p0 | 0.25 | 3 | 0.1168 | 0.0409 |
| val | yolo26n | hqgan_1p0 | 0.5 | 3 | 0.1662 | 0.0600 |
| val | yolo26n | hqgan_1p0 | 1 | 3 | 0.1764 | 0.0641 |
| val | yolo26n | hqgan_2p0 | 0.25 | 3 | 0.1068 | 0.0362 |
| val | yolo26n | hqgan_2p0 | 0.5 | 3 | 0.1621 | 0.0609 |
| val | yolo26n | hqgan_2p0 | 1 | 3 | 0.1703 | 0.0628 |

## Declared comparisons (fixed in the plan)

Pooled over models, fractions and seeds; map50; a - b. 'At most' is the one-sided 95% upper bound on the gain. TOST p < 0.05: equivalent within +-0.02. Confirmatory rows are the primary family, Holm-corrected.

| Split | Family | a - b | Pairs | Mean | 95% CI | At most | TOST p | t p (Holm) | Image bootstrap 95% CI |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| test | primary | hqgan_0p5 - baseline | 18 | -0.0023 | [-0.0097, +0.0050] | +0.0037 | 0.000 | 0.514 (0.760) | [-0.0075, +0.0024] |
| test | primary | hqgan_1p0 - baseline | 18 | -0.0046 | [-0.0145, +0.0052] | +0.0034 | 0.002 | 0.332 (0.760) | [-0.0107, +0.0010] |
| test | primary | hqgan_2p0 - baseline | 18 | -0.0057 | [-0.0157, +0.0044] | +0.0027 | 0.004 | 0.253 (0.760) | [-0.0128, +0.0007] |
| test | secondary | hqgan_0p5 - copypaste_0p5 | 18 | +0.0000 | [-0.0075, +0.0075] | +0.0062 | 0.000 | 0.998 (1.000) | [-0.0042, +0.0048] |
| test | secondary | hqgan_1p0 - copypaste_1p0 | 18 | -0.0013 | [-0.0096, +0.0070] | +0.0055 | 0.000 | 0.746 (1.000) | [-0.0051, +0.0025] |
| test | secondary | hqgan_2p0 - copypaste_2p0 | 18 | -0.0017 | [-0.0079, +0.0046] | +0.0035 | 0.000 | 0.584 (1.000) | [-0.0057, +0.0027] |
| test | secondary | hqgan_0p5 - classical | 18 | +0.0038 | [-0.0036, +0.0112] | +0.0099 | 0.000 | 0.291 (1.000) | [-0.0032, +0.0105] |
| test | secondary | hqgan_1p0 - classical | 18 | +0.0015 | [-0.0068, +0.0098] | +0.0084 | 0.000 | 0.708 (1.000) | [-0.0056, +0.0086] |
| test | secondary | hqgan_2p0 - classical | 18 | +0.0005 | [-0.0065, +0.0074] | +0.0062 | 0.000 | 0.883 (1.000) | [-0.0075, +0.0084] |
| test | secondary | copypaste_0p5 - baseline | 18 | -0.0023 | [-0.0120, +0.0074] | +0.0057 | 0.001 | 0.617 (1.000) | [-0.0082, +0.0022] |
| test | secondary | copypaste_1p0 - baseline | 18 | -0.0034 | [-0.0117, +0.0050] | +0.0036 | 0.000 | 0.411 (1.000) | [-0.0081, +0.0014] |
| test | secondary | copypaste_2p0 - baseline | 18 | -0.0040 | [-0.0124, +0.0044] | +0.0029 | 0.000 | 0.327 (1.000) | [-0.0108, +0.0021] |
| test | secondary | classical - baseline | 18 | -0.0061 | [-0.0148, +0.0025] | +0.0009 | 0.002 | 0.150 (1.000) | [-0.0121, -0.0007] |
| val | primary | hqgan_0p5 - baseline | 18 | -0.0012 | [-0.0127, +0.0104] | +0.0084 | 0.002 | 0.833 (1.000) | [-0.0075, +0.0040] |
| val | primary | hqgan_1p0 - baseline | 18 | -0.0000 | [-0.0105, +0.0104] | +0.0086 | 0.000 | 0.997 (1.000) | [-0.0077, +0.0081] |
| val | primary | hqgan_2p0 - baseline | 18 | -0.0046 | [-0.0147, +0.0054] | +0.0037 | 0.003 | 0.346 (1.000) | [-0.0129, +0.0033] |
| val | secondary | hqgan_0p5 - copypaste_0p5 | 18 | +0.0049 | [-0.0026, +0.0125] | +0.0112 | 0.000 | 0.185 (1.000) | [-0.0008, +0.0101] |
| val | secondary | hqgan_1p0 - copypaste_1p0 | 18 | +0.0005 | [-0.0058, +0.0069] | +0.0057 | 0.000 | 0.869 (1.000) | [-0.0031, +0.0053] |
| val | secondary | hqgan_2p0 - copypaste_2p0 | 18 | -0.0045 | [-0.0113, +0.0023] | +0.0011 | 0.000 | 0.178 (1.000) | [-0.0101, +0.0012] |
| val | secondary | hqgan_0p5 - classical | 18 | +0.0047 | [-0.0055, +0.0150] | +0.0132 | 0.003 | 0.344 (1.000) | [-0.0021, +0.0113] |
| val | secondary | hqgan_1p0 - classical | 18 | +0.0059 | [-0.0044, +0.0162] | +0.0144 | 0.005 | 0.245 (1.000) | [-0.0024, +0.0155] |
| val | secondary | hqgan_2p0 - classical | 18 | +0.0013 | [-0.0088, +0.0114] | +0.0096 | 0.001 | 0.791 (1.000) | [-0.0075, +0.0098] |
| val | secondary | copypaste_0p5 - baseline | 18 | -0.0061 | [-0.0165, +0.0042] | +0.0024 | 0.006 | 0.230 (1.000) | [-0.0128, +0.0003] |
| val | secondary | copypaste_1p0 - baseline | 18 | -0.0005 | [-0.0111, +0.0101] | +0.0082 | 0.001 | 0.919 (1.000) | [-0.0079, +0.0060] |
| val | secondary | copypaste_2p0 - baseline | 18 | -0.0001 | [-0.0100, +0.0098] | +0.0080 | 0.000 | 0.983 (1.000) | [-0.0107, +0.0092] |
| val | secondary | classical - baseline | 18 | -0.0059 | [-0.0159, +0.0041] | +0.0023 | 0.004 | 0.229 (1.000) | [-0.0121, -0.0001] |

## GAN quality

| Subset | Class | Kept | FID | Same-size FID: GAN / real-real | KID x1000 | Near copies |
|---|---|---:|---:|---|---:|---:|
| seed0_f02500 | missing-rivet | 934/1000 | 33.3 | 50.1 / 48.9 | 3.4 | 3.7% |
| seed0_f02500 | rust | 795/1000 | 56.7 | 87.5 / 87.7 | 2.9 | 2.3% |
| seed0_f02500 | scratch | 805/1000 | 70.4 | 107.2 / 110.3 | 5.0 | 5.9% |
| seed0_f05000 | missing-rivet | 933/1000 | 30.7 | 42.2 / 34.6 | 4.0 | 4.8% |
| seed0_f05000 | rust | 844/1000 | 53.8 | 89.8 / 79.6 | 4.1 | 1.2% |
| seed0_f05000 | scratch | 759/1000 | 56.8 | 89.3 / 78.1 | 7.2 | 3.3% |
| seed0_f10000 | missing-rivet | 978/1000 | 21.6 | 24.1 / 13.5 | 3.7 | 3.3% |
| seed0_f10000 | rust | 835/1000 | 43.7 | 65.8 / 55.6 | 3.3 | 1.3% |
| seed0_f10000 | scratch | 685/1000 | 38.2 | 54.6 / 44.5 | 3.4 | 1.0% |
| seed1_f02500 | missing-rivet | 977/1000 | 37.5 | 55.0 / 55.4 | 3.1 | 3.4% |
| seed1_f02500 | rust | 800/1000 | 59.1 | 92.3 / 100.2 | 1.1 | 4.6% |
| seed1_f02500 | scratch | 838/1000 | 68.1 | 108.0 / 99.3 | 7.1 | 7.2% |
| seed1_f05000 | missing-rivet | 918/1000 | 29.7 | 42.6 / 35.6 | 3.4 | 2.1% |
| seed1_f05000 | rust | 856/1000 | 53.3 | 81.5 / 77.9 | 2.7 | 1.4% |
| seed1_f05000 | scratch | 774/1000 | 59.5 | 89.2 / 81.6 | 8.1 | 3.5% |
| seed1_f10000 | missing-rivet | 962/1000 | 24.6 | 26.4 / 13.5 | 6.8 | 1.8% |
| seed1_f10000 | rust | 811/1000 | 45.6 | 68.4 / 54.8 | 3.9 | 2.6% |
| seed1_f10000 | scratch | 671/1000 | 37.0 | 53.9 / 40.5 | 3.2 | 0.7% |
| seed2_f02500 | missing-rivet | 931/1000 | 33.7 | 54.8 / 49.0 | 3.3 | 4.1% |
| seed2_f02500 | rust | 735/1000 | 63.1 | 98.0 / 103.3 | 6.2 | 8.4% |
| seed2_f02500 | scratch | 848/1000 | 68.6 | 104.9 / 112.6 | 2.3 | 7.5% |
| seed2_f05000 | missing-rivet | 920/1000 | 28.9 | 40.6 / 34.5 | 3.9 | 3.0% |
| seed2_f05000 | rust | 863/1000 | 51.4 | 83.3 / 80.4 | 3.4 | 0.7% |
| seed2_f05000 | scratch | 762/1000 | 59.2 | 93.2 / 82.9 | 5.5 | 0.9% |
| seed2_f10000 | missing-rivet | 953/1000 | 21.4 | 23.7 / 13.5 | 4.0 | 2.6% |
| seed2_f10000 | rust | 840/1000 | 44.2 | 68.0 / 56.8 | 3.1 | 1.4% |
| seed2_f10000 | scratch | 666/1000 | 36.4 | 50.3 / 42.3 | 3.8 | 0.8% |

## Reporting notes

- AP uses the same pycocotools evaluator and original image area bins for all models. Scores are fractions, not percentages.
- summary.csv uses Student-t intervals over seeds. No interval is claimed from a single seed. Intervals are not clipped to [0,1].
- Per-run fixed-point precision/recall/F1 intervals resample related-image groups. These are not AP confidence intervals.
- Paired tests match model, fraction, split and seed; Holm correction spans all available contrasts per test type. Missing pairs are reported, not imputed.
- Fewer than all planned seeds/cells means an incomplete comparison. Three seeds have weak inferential power.
- Classical augmentation is offline with transformed boxes; its image count and optimizer exposure differ from baseline. Compare cost as well as accuracy.
- With training.step_matched, augmented arms train for fewer epochs so every arm takes about the same optimizer steps; scores come from the last epoch.
- Latency uses batch one wall time including preprocessing after warmup; compare only on the same device/environment.
- HQGAN and copy-paste composites are automatic: screened candidates, skin-checked placements and crop-rule labels, with no human review.
- Image-bootstrap intervals capture image-sampling noise only; the t intervals over seeds capture training noise.

Artifacts: runs.csv, per_class.csv, per_image_counts.csv, summary.csv, paired_comparisons.csv, declared_comparisons.csv, gan_quality.csv, coverage.csv, dataset_inventory.csv, subsets.csv, all_metrics.json and figures/.
