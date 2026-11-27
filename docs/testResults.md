# Resmî OpenMIC test sonuçları (Gitar, Piyano, Keman, Vokal)

En az bir hedef sınıfı bilinen 1595 resmî test kesiti (1856 bilinen kesit-sınıf çifti). Her model için sınıf eşikleri doğrulama kümesinde F1 ve özgüllük dengesini en yükseğe çıkaracak şekilde seçildi ve testte sabit tutuldu.

[Sabit eşikler ve model kayıtları](validationThresholds.json) · [Doğrulama karşılaştırması](modelValidation.md) · [ROC ve karışıklık matrisleri](testFigures.pdf)

| Model | Macro F1 | Micro F1 | mAP | Ortalama AUC | Accuracy | Ortalama Özgüllük (TNR) |
|---|---:|---:|---:|---:|---:|---:|
| RNN | 0.8706 | 0.8729 | 0.9306 | 0.8987 | 0.8362 | 0.7766 |
| LSTM | 0.8772 | 0.8807 | 0.9278 | 0.9004 | 0.8427 | 0.7520 |
| CNN | 0.9133 | 0.9108 | 0.9671 | 0.9489 | 0.8847 | 0.8372 |

## RNN

| Sınıf | Eşik | Bilinen | Precision | Recall | F1 | AP | AUC | Özgüllük (TNR) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| guitar | 0.4028 | 436 | 0.9267 | 0.8846 | 0.9052 | 0.9592 | 0.9346 | 0.8667 | 130 | 20 | 33 | 253 |
| piano | 0.5047 | 415 | 0.8967 | 0.9439 | 0.9197 | 0.9595 | 0.9302 | 0.7615 | 99 | 31 | 16 | 269 |
| violin | 0.4212 | 631 | 0.8134 | 0.8959 | 0.8527 | 0.8916 | 0.8615 | 0.6582 | 156 | 81 | 41 | 353 |
| voice | 0.4854 | 374 | 0.8622 | 0.7545 | 0.8048 | 0.9121 | 0.8687 | 0.8200 | 123 | 27 | 55 | 169 |

## LSTM

| Sınıf | Eşik | Bilinen | Precision | Recall | F1 | AP | AUC | Özgüllük (TNR) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| guitar | 0.3701 | 436 | 0.9010 | 0.9231 | 0.9119 | 0.9573 | 0.9381 | 0.8067 | 121 | 29 | 22 | 264 |
| piano | 0.4352 | 415 | 0.9091 | 0.9474 | 0.9278 | 0.9622 | 0.9340 | 0.7923 | 103 | 27 | 15 | 270 |
| violin | 0.3579 | 631 | 0.7916 | 0.9543 | 0.8654 | 0.8741 | 0.8476 | 0.5823 | 138 | 99 | 18 | 376 |
| voice | 0.5244 | 374 | 0.8660 | 0.7500 | 0.8038 | 0.9177 | 0.8818 | 0.8267 | 124 | 26 | 56 | 168 |

## CNN

| Sınıf | Eşik | Bilinen | Precision | Recall | F1 | AP | AUC | Özgüllük (TNR) | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| guitar | 0.5394 | 436 | 0.9468 | 0.9336 | 0.9401 | 0.9779 | 0.9673 | 0.9000 | 135 | 15 | 19 | 267 |
| piano | 0.5103 | 415 | 0.9308 | 0.9439 | 0.9373 | 0.9783 | 0.9577 | 0.8462 | 110 | 20 | 16 | 269 |
| violin | 0.5062 | 631 | 0.8541 | 0.9061 | 0.8793 | 0.9412 | 0.9149 | 0.7426 | 176 | 61 | 37 | 357 |
| voice | 0.4524 | 374 | 0.9045 | 0.8884 | 0.8964 | 0.9710 | 0.9558 | 0.8600 | 129 | 21 | 25 | 199 |
