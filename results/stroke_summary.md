# Acute-stroke MI-EEG (Liu et al. 2024): summary

Single-patient chance threshold: 26/40 correct = 65.0% (exact binomial, one-sided 5 %). Chance level is 50 %.

## cross_subject

| pipeline                  |   mean_acc |    std | patients_above_chance   |   wilcoxon_vs_0.5_p |
|:--------------------------|-----------:|-------:|:------------------------|--------------------:|
| ShallowConvNet-final-full |     0.5810 | 0.1664 | 7/50                    |              0.0003 |
| MSCANet-final-full        |     0.5485 | 0.1329 | 8/50                    |              0.0728 |
| EEGNet-final-full         |     0.5325 | 0.1056 | 7/50                    |              0.0544 |
| CSP+LDA                   |     0.4950 | 0.0479 | 0/50                    |              0.5082 |
| FBCSP+LDA                 |     0.4870 | 0.0600 | 1/50                    |              0.1321 |

### Paired Wilcoxon (cross_subject, uncorrected)

| A                  | B                         |   mean_diff |      p |   n |
|:-------------------|:--------------------------|------------:|-------:|----:|
| CSP+LDA            | ShallowConvNet-final-full |     -0.0860 | 0.0011 |  50 |
| FBCSP+LDA          | ShallowConvNet-final-full |     -0.0940 | 0.0016 |  50 |
| EEGNet-final-full  | ShallowConvNet-final-full |     -0.0485 | 0.0021 |  50 |
| MSCANet-final-full | ShallowConvNet-final-full |     -0.0325 | 0.0156 |  50 |
| FBCSP+LDA          | MSCANet-final-full        |     -0.0615 | 0.0259 |  50 |
| CSP+LDA            | MSCANet-final-full        |     -0.0535 | 0.0370 |  50 |
| EEGNet-final-full  | FBCSP+LDA                 |      0.0455 | 0.0809 |  50 |
| CSP+LDA            | EEGNet-final-full         |     -0.0375 | 0.0953 |  50 |
| EEGNet-final-full  | MSCANet-final-full        |     -0.0160 | 0.3110 |  50 |
| CSP+LDA            | FBCSP+LDA                 |      0.0080 | 0.5987 |  50 |

## within_session

| pipeline                  |   mean_acc |    std | patients_above_chance   |   wilcoxon_vs_0.5_p |
|:--------------------------|-----------:|-------:|:------------------------|--------------------:|
| FBCSP+LDA                 |     0.5580 | 0.1347 | 9/50                    |              0.0073 |
| ShallowConvNet-final-full |     0.5535 | 0.1524 | 15/50                   |              0.0867 |
| MSCANet-final-full        |     0.5525 | 0.1577 | 14/50                   |              0.1660 |
| EEGNet-final-full         |     0.5010 | 0.0460 | 1/50                    |              0.9168 |
| CSP+LDA                   |     0.4980 | 0.1249 | 8/50                    |              0.7123 |

### Paired Wilcoxon (within_session, uncorrected)

| A                  | B                         |   mean_diff |      p |   n |
|:-------------------|:--------------------------|------------:|-------:|----:|
| CSP+LDA            | FBCSP+LDA                 |     -0.0600 | 0.0004 |  50 |
| EEGNet-final-full  | FBCSP+LDA                 |     -0.0570 | 0.0040 |  50 |
| CSP+LDA            | ShallowConvNet-final-full |     -0.0555 | 0.0100 |  50 |
| CSP+LDA            | MSCANet-final-full        |     -0.0545 | 0.0253 |  50 |
| EEGNet-final-full  | ShallowConvNet-final-full |     -0.0525 | 0.0261 |  50 |
| EEGNet-final-full  | MSCANet-final-full        |     -0.0515 | 0.0760 |  50 |
| FBCSP+LDA          | ShallowConvNet-final-full |      0.0045 | 0.7079 |  50 |
| FBCSP+LDA          | MSCANet-final-full        |      0.0055 | 0.7306 |  50 |
| CSP+LDA            | EEGNet-final-full         |     -0.0030 | 0.8141 |  50 |
| MSCANet-final-full | ShallowConvNet-final-full |     -0.0010 | 0.8967 |  50 |

## Clinical associations (exploratory)

Lesion descriptors come from the free-text `StrokeLocation` field; there is no imaging.

Cohort: ParalysisSide: left=28, right=22, LesionHemisphere: right=24, left=20, bilateral=4, unspecified=2, LesionSite: subcortical=21, infratentorial=19, cortical=10

### cross_subject: ShallowConvNet-final-full (mean 0.581, n=50)

| variable        |   spearman_rho |     p |
|:----------------|---------------:|------:|
| NIHSS           |          0.092 | 0.526 |
| MBI             |         -0.001 | 0.997 |
| mRS             |          0.117 | 0.418 |
| DaysSinceStroke |          0.081 | 0.576 |
| Age             |         -0.237 | 0.098 |

| variable         |     p | group means (n)                                                        |
|:-----------------|------:|:-----------------------------------------------------------------------|
| ParalysisSide    | 0.521 | left=0.605 (28); right=0.550 (22)                                      |
| LesionHemisphere | 0.479 | bilateral=0.519 (4); left=0.571 (20); right=0.606 (24)                 |
| LesionSite       | 0.213 | cortical=0.640 (10); infratentorial=0.555 (19); subcortical=0.576 (21) |
| IsFirstTime      | 0.492 | no=0.527 (14); yes=0.602 (36)                                          |
| Gender           | 0.177 | female=0.591 (11); male=0.578 (39)                                     |

### within_session: FBCSP+LDA (mean 0.558, n=50)

| variable        |   spearman_rho |     p |
|:----------------|---------------:|------:|
| NIHSS           |          0.070 | 0.630 |
| MBI             |          0.066 | 0.648 |
| mRS             |          0.116 | 0.423 |
| DaysSinceStroke |         -0.049 | 0.735 |
| Age             |         -0.360 | 0.010 |

| variable         |     p | group means (n)                                                        |
|:-----------------|------:|:-----------------------------------------------------------------------|
| ParalysisSide    | 0.362 | left=0.578 (28); right=0.533 (22)                                      |
| LesionHemisphere | 0.295 | bilateral=0.544 (4); left=0.527 (20); right=0.593 (24)                 |
| LesionSite       | 0.321 | cortical=0.633 (10); infratentorial=0.543 (19); subcortical=0.536 (21) |
| IsFirstTime      | 0.974 | no=0.561 (14); yes=0.557 (36)                                          |
| Gender           | 0.549 | female=0.541 (11); male=0.563 (39)                                     |

