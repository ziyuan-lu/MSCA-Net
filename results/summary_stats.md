# MI classification — statistical summary

## Dataset 2a — cross_session

### Overall accuracy (mean over subjects)

| pipeline           |   mean |    std |   count |
|:-------------------|-------:|-------:|--------:|
| MSCANet-final-full | 0.7180 | 0.1560 |       9 |
| FBCSP+LDA          | 0.6740 | 0.1404 |       9 |
| CSP+LDA            | 0.6265 | 0.1546 |       9 |
| ShallowConvNet     | 0.5860 | 0.1419 |       9 |
| EEGNet             | 0.5764 | 0.1837 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   FBCSP+LDA |   MSCANet-final-full |   ShallowConvNet |
|----------:|----------:|---------:|------------:|---------------------:|-----------------:|
|         1 |    0.8056 |   0.7188 |      0.8264 |               0.8229 |           0.6597 |
|         2 |    0.5139 |   0.3958 |      0.4757 |               0.5243 |           0.3785 |
|         3 |    0.7431 |   0.8090 |      0.8438 |               0.8715 |           0.7014 |
|         4 |    0.5938 |   0.4861 |      0.5972 |               0.6910 |           0.5139 |
|         5 |    0.3403 |   0.3229 |      0.6181 |               0.5521 |           0.4097 |
|         6 |    0.5069 |   0.4306 |      0.5174 |               0.5035 |           0.4722 |
|         7 |    0.6181 |   0.5139 |      0.8021 |               0.9097 |           0.6806 |
|         8 |    0.7431 |   0.7292 |      0.7812 |               0.7847 |           0.7396 |
|         9 |    0.7743 |   0.7812 |      0.6042 |               0.8021 |           0.7188 |

### Wilcoxon signed-rank test — target: MSCANet-final-full

| comparison                           |   n_subjects |   mean_diff |       W |   p_value | significant(p<0.05)   |
|:-------------------------------------|-------------:|------------:|--------:|----------:|:----------------------|
| MSCANet-final-full vs EEGNet         |            9 |      0.1416 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs ShallowConvNet |            9 |      0.1319 |  0.0000 |    0.0039 | True                  |
| MSCANet-final-full vs CSP+LDA        |            9 |      0.0914 |  1.0000 |    0.0078 | True                  |
| MSCANet-final-full vs FBCSP+LDA      |            9 |      0.0440 | 10.5000 |    0.2031 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline           |   kappa |   accuracy |
|:-------------------|--------:|-----------:|
| MSCANet-final-full |  0.6240 |     0.7180 |

## Dataset 2a — within_session

### Overall accuracy (mean over subjects)

| pipeline                   |   mean |    std |   count |
|:---------------------------|-------:|-------:|--------:|
| FBCSP+LDA                  | 0.7462 | 0.1314 |       9 |
| MSCANet-final-full         | 0.7421 | 0.1486 |       9 |
| MSCANet-final-no_augment   | 0.7370 | 0.1513 |       9 |
| MSCANet-final-no_eca       | 0.7325 | 0.1605 |       9 |
| MSCANet-final-single_scale | 0.7095 | 0.1733 |       9 |
| CSP+LDA                    | 0.6885 | 0.1687 |       9 |
| MSCANet-crop               | 0.6685 | 0.1704 |       9 |
| MSCANet                    | 0.6030 | 0.1807 |       9 |
| MSCANet-final-no_crop      | 0.6003 | 0.1636 |       9 |
| ShallowConvNet             | 0.5831 | 0.1607 |       9 |
| EEGNet                     | 0.5792 | 0.1839 |       9 |
| SpikeMINet                 | 0.5016 | 0.1945 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   FBCSP+LDA |   MSCANet |   MSCANet-crop |   MSCANet-final-full |   MSCANet-final-no_augment |   MSCANet-final-no_crop |   MSCANet-final-no_eca |   MSCANet-final-single_scale |   ShallowConvNet |   SpikeMINet |
|----------:|----------:|---------:|------------:|----------:|---------------:|---------------------:|---------------------------:|------------------------:|-----------------------:|-----------------------------:|-----------------:|-------------:|
|         1 |    0.7621 |   0.6755 |      0.8230 |    0.6891 |         0.7396 |               0.8073 |                     0.8002 |                  0.7169 |                 0.8177 |                       0.8126 |           0.6370 |       0.6146 |
|         2 |    0.5989 |   0.3926 |      0.6407 |    0.4496 |         0.4720 |               0.5711 |                     0.5923 |                  0.4250 |                 0.5489 |                       0.5262 |           0.4063 |       0.3003 |
|         3 |    0.8593 |   0.7812 |      0.9202 |    0.8094 |         0.8681 |               0.9063 |                     0.9028 |                  0.7900 |                 0.9115 |                       0.9151 |           0.7328 |       0.7255 |
|         4 |    0.6199 |   0.4845 |      0.6336 |    0.4966 |         0.5730 |               0.6529 |                     0.6372 |                  0.5087 |                 0.6460 |                       0.6217 |           0.5207 |       0.3907 |
|         5 |    0.4115 |   0.3164 |      0.7449 |    0.3314 |         0.4600 |               0.5922 |                     0.6113 |                  0.4204 |                 0.5556 |                       0.4722 |           0.3542 |       0.2688 |
|         6 |    0.4740 |   0.4097 |      0.5313 |    0.4288 |         0.4774 |               0.5488 |                     0.5019 |                  0.4167 |                 0.5263 |                       0.5156 |           0.4184 |       0.3263 |
|         7 |    0.8370 |   0.5993 |      0.8993 |    0.6407 |         0.7949 |               0.9011 |                     0.8978 |                  0.5815 |                 0.8890 |                       0.8524 |           0.6876 |       0.4426 |
|         8 |    0.8541 |   0.7603 |      0.8246 |    0.7794 |         0.8054 |               0.8540 |                     0.8627 |                  0.7586 |                 0.8575 |                       0.8436 |           0.7063 |       0.7047 |
|         9 |    0.7795 |   0.7933 |      0.6981 |    0.8021 |         0.8263 |               0.8454 |                     0.8265 |                  0.7848 |                 0.8401 |                       0.8262 |           0.7845 |       0.7411 |

### Wilcoxon signed-rank test — target: FBCSP+LDA

| comparison                              |   n_subjects |   mean_diff |       W |   p_value | significant(p<0.05)   |
|:----------------------------------------|-------------:|------------:|--------:|----------:|:----------------------|
| FBCSP+LDA vs SpikeMINet                 |            9 |      0.2446 |  1.0000 |    0.0078 | True                  |
| FBCSP+LDA vs ShallowConvNet             |            9 |      0.1631 |  1.0000 |    0.0078 | True                  |
| FBCSP+LDA vs EEGNet                     |            9 |      0.1670 |  2.0000 |    0.0117 | True                  |
| FBCSP+LDA vs MSCANet-final-no_crop      |            9 |      0.1459 |  2.0000 |    0.0117 | True                  |
| FBCSP+LDA vs MSCANet                    |            9 |      0.1432 |  3.0000 |    0.0195 | True                  |
| FBCSP+LDA vs MSCANet-crop               |            9 |      0.0777 |  7.0000 |    0.0742 | False                 |
| FBCSP+LDA vs CSP+LDA                    |            9 |      0.0577 | 10.0000 |    0.1641 | False                 |
| FBCSP+LDA vs MSCANet-final-single_scale |            9 |      0.0367 | 13.0000 |    0.3008 | False                 |
| FBCSP+LDA vs MSCANet-final-no_augment   |            9 |      0.0092 | 16.0000 |    0.4961 | False                 |
| FBCSP+LDA vs MSCANet-final-no_eca       |            9 |      0.0137 | 19.0000 |    0.7344 | False                 |
| FBCSP+LDA vs MSCANet-final-full         |            9 |      0.0041 | 21.0000 |    0.9102 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline                   |   kappa |   accuracy |
|:---------------------------|--------:|-----------:|
| MSCANet-final-full         |  0.6561 |     0.7421 |
| MSCANet-final-no_augment   |  0.6492 |     0.7369 |
| MSCANet-final-no_eca       |  0.6433 |     0.7324 |
| MSCANet-final-single_scale |  0.6127 |     0.7095 |
| MSCANet-final-no_crop      |  0.4671 |     0.6003 |

## Dataset 2b — cross_session

### Overall accuracy (mean over subjects)

| pipeline           |   mean |    std |   count |
|:-------------------|-------:|-------:|--------:|
| MSCANet-final-full | 0.8077 | 0.1517 |       9 |
| FBCSP+LDA          | 0.7856 | 0.1477 |       9 |
| EEGNet             | 0.7720 | 0.1485 |       9 |
| ShallowConvNet     | 0.7525 | 0.1457 |       9 |
| CSP+LDA            | 0.7504 | 0.1400 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   FBCSP+LDA |   MSCANet-final-full |   ShallowConvNet |
|----------:|----------:|---------:|------------:|---------------------:|-----------------:|
|         1 |    0.6625 |   0.7000 |      0.7531 |               0.7750 |           0.6656 |
|         2 |    0.5571 |   0.5357 |      0.5857 |               0.6036 |           0.5536 |
|         3 |    0.5625 |   0.5500 |      0.5156 |               0.5219 |           0.5219 |
|         4 |    0.9469 |   0.9688 |      0.9500 |               0.9625 |           0.9500 |
|         5 |    0.7188 |   0.8187 |      0.9250 |               0.8969 |           0.8531 |
|         6 |    0.8094 |   0.8219 |      0.8625 |               0.8531 |           0.7906 |
|         7 |    0.7406 |   0.8250 |      0.7906 |               0.8156 |           0.7500 |
|         8 |    0.8969 |   0.9031 |      0.8719 |               0.9313 |           0.8781 |
|         9 |    0.8594 |   0.8250 |      0.8156 |               0.9094 |           0.8094 |

### Wilcoxon signed-rank test — target: MSCANet-final-full

| comparison                           |   n_subjects |   mean_diff |      W |   p_value | significant(p<0.05)   |
|:-------------------------------------|-------------:|------------:|-------:|----------:|:----------------------|
| MSCANet-final-full vs ShallowConvNet |            9 |      0.0552 | 0.0000 |    0.0117 | True                  |
| MSCANet-final-full vs CSP+LDA        |            9 |      0.0572 | 3.0000 |    0.0195 | True                  |
| MSCANet-final-full vs EEGNet         |            9 |      0.0357 | 6.5000 |    0.0742 | False                 |
| MSCANet-final-full vs FBCSP+LDA      |            9 |      0.0221 | 9.0000 |    0.1289 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline           |   kappa |   accuracy |
|:-------------------|--------:|-----------:|
| MSCANet-final-full |  0.6154 |     0.8077 |

## Dataset 2b — within_session

### Overall accuracy (mean over subjects)

| pipeline           |   mean |    std |   count |
|:-------------------|-------:|-------:|--------:|
| CSP+LDA            | 0.7924 | 0.1373 |       9 |
| MSCANet-final-full | 0.7851 | 0.1319 |       9 |
| FBCSP+LDA          | 0.7633 | 0.1367 |       9 |
| ShallowConvNet     | 0.7418 | 0.1396 |       9 |
| EEGNet             | 0.7279 | 0.1379 |       9 |

### Per-subject mean accuracy

|   subject |   CSP+LDA |   EEGNet |   FBCSP+LDA |   MSCANet-final-full |   ShallowConvNet |
|----------:|----------:|---------:|------------:|---------------------:|-----------------:|
|         1 |    0.8509 |   0.7042 |      0.7746 |               0.7996 |           0.7517 |
|         2 |    0.6139 |   0.5463 |      0.5808 |               0.5925 |           0.5321 |
|         3 |    0.5426 |   0.5083 |      0.5242 |               0.5692 |           0.5204 |
|         4 |    0.9800 |   0.9497 |      0.9401 |               0.9563 |           0.9467 |
|         5 |    0.8533 |   0.8641 |      0.9205 |               0.9252 |           0.8717 |
|         6 |    0.8762 |   0.7396 |      0.7958 |               0.8558 |           0.7612 |
|         7 |    0.7379 |   0.7179 |      0.7512 |               0.7654 |           0.7446 |
|         8 |    0.8371 |   0.7738 |      0.7821 |               0.8158 |           0.8008 |
|         9 |    0.8396 |   0.7471 |      0.8000 |               0.7863 |           0.7471 |

### Wilcoxon signed-rank test — target: CSP+LDA

| comparison                    |   n_subjects |   mean_diff |       W |   p_value | significant(p<0.05)   |
|:------------------------------|-------------:|------------:|--------:|----------:|:----------------------|
| CSP+LDA vs EEGNet             |            9 |      0.0645 |  1.0000 |    0.0078 | True                  |
| CSP+LDA vs ShallowConvNet     |            9 |      0.0506 |  3.0000 |    0.0195 | True                  |
| CSP+LDA vs FBCSP+LDA          |            9 |      0.0291 |  8.0000 |    0.0977 | False                 |
| CSP+LDA vs MSCANet-final-full |            9 |      0.0073 | 20.0000 |    0.8203 | False                 |

### Cohen's kappa (mean over subjects)

| pipeline           |   kappa |   accuracy |
|:-------------------|--------:|-----------:|
| MSCANet-final-full |  0.5840 |     0.7920 |

## Confusion matrices

- `D:\code\BCI\results\viz\confusion_2a_cross_session_MSCANet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-no_augment.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-no_crop.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-no_eca.png`
- `D:\code\BCI\results\viz\confusion_2a_within_session_MSCANet-final-single_scale.png`
- `D:\code\BCI\results\viz\confusion_2b_cross_session_MSCANet-final-full.png`
- `D:\code\BCI\results\viz\confusion_2b_within_session_MSCANet-final-full.png`