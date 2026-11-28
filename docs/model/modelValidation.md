# Odak sınıflar için doğrulama sonuçları (RNN, LSTM, CNN)

Doğrulama kümesinde en az bir hedef etiketi bilinen 863 kesit (994 bilinen kesit-sınıf çifti) değerlendirildi. Tablo hem standart 0,5 eşiğindeki hem de dengeli doğrulama eşiklerindeki F1 ve özgüllük (Specificity = TN / (TN + FP)) değerlerini gösterir.

| Model | En iyi epoch | Macro F1 (@0,5) | Macro F1 (Seçilen eşik) | Ortalama Özgüllük (TNR) |
|---|---:|---:|---:|---:|
| RNN | 26 | 0.8747 | 0.8831 | 0.7823 |
| LSTM | 27 | 0.8802 | 0.8858 | 0.7837 |
| CNN | 32 | 0.9278 | 0.9301 | 0.8637 |

## Sınıf bazında doğrulama performansı (Seçilen eşiklerle)

| Model | Sınıf | Eşik | Bilinen | Precision | Recall | F1 | Özgüllük (TNR) | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | guitar | 0.4028 | 274 | 0.9254 | 0.9073 | 0.9163 | 0.7826 | 54 | 15 | 19 | 186 |
| RNN | piano | 0.5047 | 218 | 0.8936 | 0.9333 | 0.9130 | 0.8193 | 68 | 15 | 9 | 126 |
| RNN | violin | 0.4212 | 269 | 0.7619 | 0.8828 | 0.8179 | 0.6774 | 84 | 40 | 17 | 128 |
| RNN | voice | 0.4854 | 233 | 0.9161 | 0.8562 | 0.8851 | 0.8500 | 68 | 12 | 22 | 131 |
| LSTM | guitar | 0.3701 | 274 | 0.9227 | 0.9317 | 0.9272 | 0.7681 | 53 | 16 | 14 | 191 |
| LSTM | piano | 0.4352 | 218 | 0.9270 | 0.9407 | 0.9338 | 0.8795 | 73 | 10 | 8 | 127 |
| LSTM | violin | 0.3579 | 269 | 0.7429 | 0.8966 | 0.8125 | 0.6371 | 79 | 45 | 15 | 130 |
| LSTM | voice | 0.5244 | 233 | 0.9137 | 0.8301 | 0.8699 | 0.8500 | 68 | 12 | 26 | 127 |
| CNN | guitar | 0.5394 | 274 | 0.9522 | 0.9707 | 0.9614 | 0.8551 | 59 | 10 | 6 | 199 |
| CNN | piano | 0.5103 | 218 | 0.9624 | 0.9481 | 0.9552 | 0.9398 | 78 | 5 | 7 | 128 |
| CNN | violin | 0.5062 | 269 | 0.8533 | 0.8828 | 0.8678 | 0.8226 | 102 | 22 | 17 | 128 |
| CNN | voice | 0.4524 | 233 | 0.9182 | 0.9542 | 0.9359 | 0.8375 | 67 | 13 | 7 | 146 |
