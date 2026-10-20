# Probability-level ensembles

Mean accuracy (%) over subjects; p = paired Wilcoxon, uncorrected.

## 2a within_session (best single: FBCSP-R)

| model                          |    acc |    std |   vs MSCA (pts) |   p vs MSCA |   vs best single (pts) |   p vs best single |
|:-------------------------------|-------:|-------:|----------------:|------------:|-----------------------:|-------------------:|
| MSCA-Net                       | 74.212 | 14.864 |           0.000 |     nan     |                nan     |            nan     |
| ShallowConvNet-R               | 73.610 | 13.233 |          -0.602 |       0.652 |                nan     |            nan     |
| EEGNet-R                       | 72.207 | 16.360 |          -2.004 |       0.027 |                nan     |            nan     |
| CSP+LDA-R                      | 69.254 | 16.282 |          -4.957 |       0.020 |                nan     |            nan     |
| FBCSP-R                        | 74.272 | 12.590 |           0.061 |       0.910 |                nan     |            nan     |
| ENSEMBLE: MSCA-Net + FBCSP-R   | 78.269 | 12.743 |           4.058 |       0.008 |                  3.997 |              0.012 |
| ENSEMBLE: deep three           | 76.411 | 14.348 |           2.199 |       0.004 |                  2.139 |              0.129 |
| ENSEMBLE: deep three + FBCSP-R | 79.053 | 13.143 |           4.841 |       0.004 |                  4.780 |              0.027 |
| ENSEMBLE: all five             | 79.169 | 12.857 |           4.957 |       0.004 |                  4.896 |              0.012 |

## 2a cross_session (best single: MSCA-Net)

| model                          |    acc |    std |   vs MSCA (pts) |   p vs MSCA |   vs best single (pts) |   p vs best single |
|:-------------------------------|-------:|-------:|----------------:|------------:|-----------------------:|-------------------:|
| MSCA-Net                       | 71.798 | 15.599 |           0.000 |     nan     |                nan     |            nan     |
| ShallowConvNet-R               | 71.566 | 15.533 |          -0.231 |       0.735 |                nan     |            nan     |
| EEGNet-R                       | 70.949 | 16.632 |          -0.849 |       0.570 |                nan     |            nan     |
| CSP+LDA-R                      | 65.548 | 15.280 |          -6.250 |       0.008 |                nan     |            nan     |
| FBCSP-R                        | 68.827 | 13.315 |          -2.971 |       0.327 |                nan     |            nan     |
| ENSEMBLE: MSCA-Net + FBCSP-R   | 73.380 | 13.793 |           1.582 |       0.359 |                  1.582 |              0.359 |
| ENSEMBLE: deep three           | 73.920 | 15.300 |           2.122 |       0.012 |                  2.122 |              0.012 |
| ENSEMBLE: deep three + FBCSP-R | 74.691 | 14.301 |           2.894 |       0.036 |                  2.894 |              0.036 |
| ENSEMBLE: all five             | 75.077 | 14.392 |           3.279 |       0.020 |                  3.279 |              0.020 |

## 2b within_session (best single: EEGNet-R)

| model                          |    acc |    std |   vs MSCA (pts) |   p vs MSCA |   vs best single (pts) |   p vs best single |
|:-------------------------------|-------:|-------:|----------------:|------------:|-----------------------:|-------------------:|
| MSCA-Net                       | 78.512 | 13.191 |           0.000 |     nan     |                nan     |            nan     |
| ShallowConvNet-R               | 77.093 | 13.438 |          -1.419 |       0.020 |                nan     |            nan     |
| EEGNet-R                       | 78.549 | 13.482 |           0.037 |       0.910 |                nan     |            nan     |
| CSP+LDA-R                      | 73.585 | 12.527 |          -4.927 |       0.004 |                nan     |            nan     |
| FBCSP-R                        | 76.778 | 12.313 |          -1.733 |       0.164 |                nan     |            nan     |
| ENSEMBLE: MSCA-Net + FBCSP-R   | 78.994 | 12.261 |           0.482 |       0.652 |                  0.445 |              0.575 |
| ENSEMBLE: deep three           | 78.837 | 13.135 |           0.325 |       0.570 |                  0.288 |              0.496 |
| ENSEMBLE: deep three + FBCSP-R | 79.171 | 13.115 |           0.659 |       0.301 |                  0.622 |              0.098 |
| ENSEMBLE: all five             | 79.208 | 13.039 |           0.696 |       0.093 |                  0.659 |              0.359 |

## 2b cross_session (best single: EEGNet-R)

| model                          |    acc |    std |   vs MSCA (pts) |   p vs MSCA |   vs best single (pts) |   p vs best single |
|:-------------------------------|-------:|-------:|----------------:|------------:|-----------------------:|-------------------:|
| MSCA-Net                       | 80.769 | 15.169 |           0.000 |     nan     |                nan     |            nan     |
| ShallowConvNet-R               | 80.536 | 14.694 |          -0.233 |       0.734 |                nan     |            nan     |
| EEGNet-R                       | 81.081 | 14.359 |           0.312 |       0.917 |                nan     |            nan     |
| CSP+LDA-R                      | 74.122 | 15.254 |          -6.647 |       0.012 |                nan     |            nan     |
| FBCSP-R                        | 78.120 | 15.328 |          -2.649 |       0.055 |                nan     |            nan     |
| ENSEMBLE: MSCA-Net + FBCSP-R   | 80.154 | 14.490 |          -0.615 |       0.359 |                 -0.928 |              0.129 |
| ENSEMBLE: deep three           | 81.691 | 13.843 |           0.923 |       0.092 |                  0.610 |              0.182 |
| ENSEMBLE: deep three + FBCSP-R | 81.354 | 13.975 |           0.585 |       0.725 |                  0.273 |              0.652 |
| ENSEMBLE: all five             | 80.258 | 14.347 |          -0.511 |       0.233 |                 -0.823 |              0.020 |

