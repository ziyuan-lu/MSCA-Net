# MI classification — statistical summary

## Dataset 2a — cross_session

### Overall accuracy (mean over subjects)

| pipeline                  |   mean |    std |   count |
|:--------------------------|-------:|-------:|--------:|
| MSCANet-final-full        | 0.7180 | 0.1560 |       9 |
| ShallowConvNet-final-full | 0.7157 | 0.1553 |       9 |
| EEGNet-final-full         | 0.7095 | 0.1663 |       9 |
| FBCSP+LDA                 | 0.6740 | 0.1404 |       9 |
| CSP+LDA                   | 0.6265 | 0.1546 |       9 |
| ShallowConvNet            | 0.5860 | 0.1419 |       9 |
| EEGNet                    | 0.5764 | 0.1837 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   EEGNet-final-full |   FBCSP+LDA |   MSCANet-final-full |   ShallowConvNet |   ShallowConvNet-final-full |
|----------:|----------:|---------:|--------------------:|------------:|---------------------:|-----------------:|----------------------------:|
|         1 |    0.8056 |   0.7188 |              0.8507 |      0.8264 |               0.8229 |           0.6597 |                      0.8229 |
|         2 |    0.5139 |   0.3958 |              0.5556 |      0.4757 |               0.5243 |           0.3785 |                      0.4896 |
|         3 |    0.7431 |   0.8090 |              0.8889 |      0.8438 |               0.8715 |           0.7014 |                      0.8854 |
|         4 |    0.5938 |   0.4861 |              0.6806 |      0.5972 |               0.6910 |           0.5139 |                      0.6944 |
|         5 |    0.3403 |   0.3229 |              0.4861 |      0.6181 |               0.5521 |           0.4097 |                      0.5521 |
|         6 |    0.5069 |   0.4306 |              0.4757 |      0.5174 |               0.5035 |           0.4722 |                      0.5347 |
|         7 |    0.6181 |   0.5139 |              0.8785 |      0.8021 |               0.9097 |           0.6806 |                      0.8924 |
|         8 |    0.7431 |   0.7292 |              0.7951 |      0.7812 |               0.7847 |           0.7396 |                      0.7639 |
|         9 |    0.7743 |   0.7812 |              0.7743 |      0.6042 |               0.8021 |           0.7188 |                      0.8056 |

### Wilcoxon signed-rank test — target: MSCANet-final-full

| comparison                                      |   n_subjects |   mean_diff |       W |   p_value | significant(p<0.05)   |
|:------------------------------------------------|-------------:|------------:|--------:|----------:|:----------------------|
| MSCANet-final-full vs EEGNet                    |            9 |      0.1416 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs ShallowConvNet            |            9 |      0.1319 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs CSP+LDA                   |            9 |      0.0914 |  1.0000 |    0.0078 | True                  |
| MSCANet-final-full vs FBCSP+LDA                 |            9 |      0.0440 | 10.5000 |    0.2031 | False                 |
| MSCANet-final-full vs EEGNet-final-full         |            9 |      0.0085 | 17.0000 |    0.5703 | False                 |
| MSCANet-final-full vs ShallowConvNet-final-full |            9 |      0.0023 | 12.0000 |    0.7349 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline                  |   kappa |   accuracy |
|:--------------------------|--------:|-----------:|
| MSCANet-final-full        |  0.6240 |     0.7180 |
| ShallowConvNet-final-full |  0.6209 |     0.7157 |
| EEGNet-final-full         |  0.6127 |     0.7095 |

## Dataset 2a — within_session

### Overall accuracy (mean over subjects)

| pipeline                     |   mean |    std |   count |
|:-----------------------------|-------:|-------:|--------:|
| FBCSP+LDA                    | 0.7462 | 0.1314 |       9 |
| MSCANet-final-full           | 0.7421 | 0.1486 |       9 |
| MSCANet-final-no_augment     | 0.7370 | 0.1513 |       9 |
| ShallowConvNet-final-full    | 0.7353 | 0.1328 |       9 |
| MSCANet-final-no_eca         | 0.7325 | 0.1605 |       9 |
| EEGNet-final-full            | 0.7221 | 0.1636 |       9 |
| MSCANet-final-single_scale   | 0.7095 | 0.1733 |       9 |
| CSP+LDA                      | 0.6885 | 0.1687 |       9 |
| MSCANet-crop                 | 0.6685 | 0.1704 |       9 |
| MSCANet                      | 0.6030 | 0.1807 |       9 |
| MSCANet-final-no_crop        | 0.6003 | 0.1636 |       9 |
| ShallowConvNet-final-no_crop | 0.5913 | 0.1431 |       9 |
| ShallowConvNet               | 0.5831 | 0.1607 |       9 |
| EEGNet                       | 0.5792 | 0.1839 |       9 |
| SpikeMINet                   | 0.5016 | 0.1945 |       9 |
| EEGNet-final-no_crop         | 0.3077 | 0.0655 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   EEGNet-final-full |   EEGNet-final-no_crop |   FBCSP+LDA |   MSCANet |   MSCANet-crop |   MSCANet-final-full |   MSCANet-final-no_augment |   MSCANet-final-no_crop |   MSCANet-final-no_eca |   MSCANet-final-single_scale |   ShallowConvNet |   ShallowConvNet-final-full |   ShallowConvNet-final-no_crop |   SpikeMINet |
|----------:|----------:|---------:|--------------------:|-----------------------:|------------:|----------:|---------------:|---------------------:|---------------------------:|------------------------:|-----------------------:|-----------------------------:|-----------------:|----------------------------:|-------------------------------:|-------------:|
|         1 |    0.7621 |   0.6755 |              0.7846 |                 0.2847 |      0.8230 |    0.6891 |         0.7396 |               0.8073 |                     0.8002 |                  0.7169 |                 0.8177 |                       0.8126 |           0.6370 |                      0.8108 |                         0.6701 |       0.6146 |
|         2 |    0.5989 |   0.3926 |              0.5471 |                 0.2603 |      0.6407 |    0.4496 |         0.4720 |               0.5711 |                     0.5923 |                  0.4250 |                 0.5489 |                       0.5262 |           0.4063 |                      0.5852 |                         0.4030 |       0.3003 |
|         3 |    0.8593 |   0.7812 |              0.9168 |                 0.4394 |      0.9202 |    0.8094 |         0.8681 |               0.9063 |                     0.9028 |                  0.7900 |                 0.9115 |                       0.9151 |           0.7328 |                      0.8802 |                         0.7465 |       0.7255 |
|         4 |    0.6199 |   0.4845 |              0.6113 |                 0.2655 |      0.6336 |    0.4966 |         0.5730 |               0.6529 |                     0.6372 |                  0.5087 |                 0.6460 |                       0.6217 |           0.5207 |                      0.6628 |                         0.5451 |       0.3907 |
|         5 |    0.4115 |   0.3164 |              0.5555 |                 0.2796 |      0.7449 |    0.3314 |         0.4600 |               0.5922 |                     0.6113 |                  0.4204 |                 0.5556 |                       0.4722 |           0.3542 |                      0.6144 |                         0.3993 |       0.2688 |
|         6 |    0.4740 |   0.4097 |              0.5089 |                 0.2518 |      0.5313 |    0.4288 |         0.4774 |               0.5488 |                     0.5019 |                  0.4167 |                 0.5263 |                       0.5156 |           0.4184 |                      0.5470 |                         0.4585 |       0.3263 |
|         7 |    0.8370 |   0.5993 |              0.8786 |                 0.2603 |      0.8993 |    0.6407 |         0.7949 |               0.9011 |                     0.8978 |                  0.5815 |                 0.8890 |                       0.8524 |           0.6876 |                      0.8871 |                         0.6443 |       0.4426 |
|         8 |    0.8541 |   0.7603 |              0.8540 |                 0.3664 |      0.8246 |    0.7794 |         0.8054 |               0.8540 |                     0.8627 |                  0.7586 |                 0.8575 |                       0.8436 |           0.7063 |                      0.8351 |                         0.6996 |       0.7047 |
|         9 |    0.7795 |   0.7933 |              0.8419 |                 0.3610 |      0.6981 |    0.8021 |         0.8263 |               0.8454 |                     0.8265 |                  0.7848 |                 0.8401 |                       0.8262 |           0.7845 |                      0.7951 |                         0.7551 |       0.7411 |

### Wilcoxon signed-rank test — target: MSCANet-final-full

| comparison                                         |   n_subjects |   mean_diff |       W |   p_value | significant(p<0.05)   |
|:---------------------------------------------------|-------------:|------------:|--------:|----------:|:----------------------|
| MSCANet-final-full vs EEGNet                       |            9 |      0.1629 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs EEGNet-final-no_crop         |            9 |      0.4344 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs MSCANet-crop                 |            9 |      0.0736 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs MSCANet                      |            9 |      0.1391 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs ShallowConvNet-final-no_crop |            9 |      0.1508 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs SpikeMINet                   |            9 |      0.2405 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs ShallowConvNet               |            9 |      0.1590 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs MSCANet-final-no_crop        |            9 |      0.1418 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs MSCANet-final-single_scale   |            9 |      0.0326 |  3.0000 |    0.0195 | True                  |
| MSCANet-final-full vs CSP+LDA                      |            9 |      0.0536 |  3.0000 |    0.0195 | True                  |
| MSCANet-final-full vs EEGNet-final-full            |            9 |      0.0200 |  4.0000 |    0.0273 | True                  |
| MSCANet-final-full vs MSCANet-final-no_eca         |            9 |      0.0096 |  8.0000 |    0.0977 | False                 |
| MSCANet-final-full vs ShallowConvNet-final-full    |            9 |      0.0068 | 17.0000 |    0.5703 | False                 |
| MSCANet-final-full vs MSCANet-final-no_augment     |            9 |      0.0052 | 19.0000 |    0.7344 | False                 |
| MSCANet-final-full vs FBCSP+LDA                    |            9 |     -0.0041 | 21.0000 |    0.9102 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline                     |   kappa |   accuracy |
|:-----------------------------|--------:|-----------:|
| MSCANet-final-full           |  0.6561 |     0.7421 |
| MSCANet-final-no_augment     |  0.6492 |     0.7369 |
| ShallowConvNet-final-full    |  0.6471 |     0.7353 |
| MSCANet-final-no_eca         |  0.6433 |     0.7324 |
| EEGNet-final-full            |  0.6294 |     0.7220 |
| MSCANet-final-single_scale   |  0.6127 |     0.7095 |
| MSCANet-final-no_crop        |  0.4671 |     0.6003 |
| ShallowConvNet-final-no_crop |  0.4550 |     0.5912 |
| EEGNet-final-no_crop         |  0.0769 |     0.3077 |

## Dataset 2b — cross_session

### Overall accuracy (mean over subjects)

| pipeline                  |   mean |    std |   count |
|:--------------------------|-------:|-------:|--------:|
| EEGNet-final-full         | 0.8108 | 0.1436 |       9 |
| MSCANet-final-full        | 0.8077 | 0.1517 |       9 |
| ShallowConvNet-final-full | 0.8054 | 0.1469 |       9 |
| FBCSP+LDA                 | 0.7856 | 0.1477 |       9 |
| EEGNet                    | 0.7720 | 0.1485 |       9 |
| ShallowConvNet            | 0.7525 | 0.1457 |       9 |
| CSP+LDA                   | 0.7504 | 0.1400 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   EEGNet-final-full |   FBCSP+LDA |   MSCANet-final-full |   ShallowConvNet |   ShallowConvNet-final-full |
|----------:|----------:|---------:|--------------------:|------------:|---------------------:|-----------------:|----------------------------:|
|         1 |    0.6625 |   0.7000 |              0.7625 |      0.7531 |               0.7750 |           0.6656 |                      0.7562 |
|         2 |    0.5571 |   0.5357 |              0.6036 |      0.5857 |               0.6036 |           0.5536 |                      0.6107 |
|         3 |    0.5625 |   0.5500 |              0.5563 |      0.5156 |               0.5219 |           0.5219 |                      0.5406 |
|         4 |    0.9469 |   0.9688 |              0.9594 |      0.9500 |               0.9625 |           0.9500 |                      0.9750 |
|         5 |    0.7188 |   0.8187 |              0.8969 |      0.9250 |               0.8969 |           0.8531 |                      0.8906 |
|         6 |    0.8094 |   0.8219 |              0.8562 |      0.8625 |               0.8531 |           0.7906 |                      0.8844 |
|         7 |    0.7406 |   0.8250 |              0.8281 |      0.7906 |               0.8156 |           0.7500 |                      0.7844 |
|         8 |    0.8969 |   0.9031 |              0.9313 |      0.8719 |               0.9313 |           0.8781 |                      0.9187 |
|         9 |    0.8594 |   0.8250 |              0.9031 |      0.8156 |               0.9094 |           0.8094 |                      0.8875 |

### Wilcoxon signed-rank test — target: MSCANet-final-full

| comparison                                      |   n_subjects |   mean_diff |       W |   p_value | significant(p<0.05)   |
|:------------------------------------------------|-------------:|------------:|--------:|----------:|:----------------------|
| MSCANet-final-full vs ShallowConvNet            |            9 |      0.0552 |  0.0000 |    0.0117 | True                  |
| MSCANet-final-full vs CSP+LDA                   |            9 |      0.0572 |  3.0000 |    0.0195 | True                  |
| MSCANet-final-full vs EEGNet                    |            9 |      0.0357 |  6.5000 |    0.0742 | False                 |
| MSCANet-final-full vs FBCSP+LDA                 |            9 |      0.0221 |  9.0000 |    0.1289 | False                 |
| MSCANet-final-full vs ShallowConvNet-final-full |            9 |      0.0023 | 19.0000 |    0.7344 | False                 |
| MSCANet-final-full vs EEGNet-final-full         |            9 |     -0.0031 | 10.0000 |    0.9165 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline                  |   kappa |   accuracy |
|:--------------------------|--------:|-----------:|
| EEGNet-final-full         |  0.6216 |     0.8108 |
| MSCANet-final-full        |  0.6154 |     0.8077 |
| ShallowConvNet-final-full |  0.6107 |     0.8054 |

## Dataset 2b — within_session

### Overall accuracy (mean over subjects)

| pipeline                  |   mean |    std |   count |
|:--------------------------|-------:|-------:|--------:|
| EEGNet-final-full         | 0.7855 | 0.1348 |       9 |
| MSCANet-final-full        | 0.7851 | 0.1319 |       9 |
| ShallowConvNet-final-full | 0.7709 | 0.1344 |       9 |
| FBCSP+LDA                 | 0.7633 | 0.1367 |       9 |
| ShallowConvNet            | 0.7418 | 0.1396 |       9 |
| CSP+LDA                   | 0.7400 | 0.1213 |       9 |
| EEGNet                    | 0.7279 | 0.1379 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   EEGNet-final-full |   FBCSP+LDA |   MSCANet-final-full |   ShallowConvNet |   ShallowConvNet-final-full |
|----------:|----------:|---------:|--------------------:|------------:|---------------------:|-----------------:|----------------------------:|
|         1 |    0.7721 |   0.7042 |              0.8096 |      0.7746 |               0.7996 |           0.7517 |                      0.8046 |
|         2 |    0.5967 |   0.5463 |              0.5596 |      0.5808 |               0.5925 |           0.5321 |                      0.5713 |
|         3 |    0.5300 |   0.5083 |              0.5817 |      0.5242 |               0.5692 |           0.5204 |                      0.5454 |
|         4 |    0.9468 |   0.9497 |              0.9499 |      0.9401 |               0.9563 |           0.9467 |                      0.9425 |
|         5 |    0.7770 |   0.8641 |              0.9283 |      0.9205 |               0.9252 |           0.8717 |                      0.9046 |
|         6 |    0.7963 |   0.7396 |              0.8479 |      0.7958 |               0.8558 |           0.7612 |                      0.8217 |
|         7 |    0.6925 |   0.7179 |              0.7804 |      0.7512 |               0.7654 |           0.7446 |                      0.7583 |
|         8 |    0.7821 |   0.7738 |              0.8004 |      0.7821 |               0.8158 |           0.8008 |                      0.8217 |
|         9 |    0.7662 |   0.7471 |              0.8117 |      0.8000 |               0.7863 |           0.7471 |                      0.7683 |

### Wilcoxon signed-rank test — target: MSCANet-final-full

| comparison                                      |   n_subjects |   mean_diff |       W |   p_value | significant(p<0.05)   |
|:------------------------------------------------|-------------:|------------:|--------:|----------:|:----------------------|
| MSCANet-final-full vs EEGNet                    |            9 |      0.0572 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs ShallowConvNet            |            9 |      0.0433 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs CSP+LDA                   |            9 |      0.0452 |  1.0000 |    0.0078 | True                  |
| MSCANet-final-full vs FBCSP+LDA                 |            9 |      0.0219 |  3.0000 |    0.0195 | True                  |
| MSCANet-final-full vs ShallowConvNet-final-full |            9 |      0.0142 |  3.0000 |    0.0195 | True                  |
| MSCANet-final-full vs EEGNet-final-full         |            9 |     -0.0004 | 21.0000 |    0.9102 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline                  |   kappa |   accuracy |
|:--------------------------|--------:|-----------:|
| EEGNet-final-full         |  0.5844 |     0.7922 |
| MSCANet-final-full        |  0.5840 |     0.7920 |
| ShallowConvNet-final-full |  0.5536 |     0.7768 |

## Confusion matrices

- `D:\code\BCI\results\viz\confusion_2a_cross_session_EEGNet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_EEGNet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_EEGNet-final-no_crop.png`
- `D:\code\BCI\results\viz\confusion_2a_cross_session_MSCANet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-no_augment.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-no_crop.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-no_eca.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-single_scale.png`
- `D:\code\BCI\results\viz\confusion_2a_cross_session_ShallowConvNet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_ShallowConvNet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_ShallowConvNet-final-no_crop.png`
- `D:\code\BCI\results\viz\confusion_2b_cross_session_EEGNet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2b_within_session_EEGNet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2b_cross_session_MSCANet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2b_within_session_MSCANet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2b_cross_session_ShallowConvNet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2b_within_session_ShallowConvNet-final-full.png`