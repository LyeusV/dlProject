# OpenMIC 20 sınıflı deney · Doğrulama

Değerlendirilen kesit sayısı 2906. Skorlar sınıf başına kilitli eşiklerle hesaplandı.

| Model | Puanlama | Sınıflar | Macro F1 | Micro F1 | mAP |
|---|---|---|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 20 | 0.5579 | 0.5706 | 0.5928 |
| CNN | Bilinmeyen = 0 | 4 | 0.6940 | 0.6864 | 0.7968 |
| LSTM | Bilinmeyen = 0 | 20 | 0.3769 | 0.3869 | 0.3526 |
| LSTM | Bilinmeyen = 0 | 4 | 0.4821 | 0.4817 | 0.4948 |
| RNN | Bilinmeyen = 0 | 20 | 0.3519 | 0.3593 | 0.3445 |
| RNN | Bilinmeyen = 0 | 4 | 0.4335 | 0.4358 | 0.4937 |
| CNN | Özgün bilinen etiketler | 20 | 0.7427 | 0.7640 | 0.7907 |
| CNN | Özgün bilinen etiketler | 4 | 0.8886 | 0.8883 | 0.9657 |
| LSTM | Özgün bilinen etiketler | 20 | 0.6602 | 0.6793 | 0.7120 |
| LSTM | Özgün bilinen etiketler | 4 | 0.7996 | 0.7993 | 0.9492 |
| RNN | Özgün bilinen etiketler | 20 | 0.6417 | 0.6576 | 0.7149 |
| RNN | Özgün bilinen etiketler | 4 | 0.7720 | 0.7761 | 0.9364 |
| CNN | Önceki 4 sınıflı model | 4 | 0.9282 | 0.9308 | 0.9618 |
| LSTM | Önceki 4 sınıflı model | 4 | 0.8842 | 0.8856 | 0.9290 |
| RNN | Önceki 4 sınıflı model | 4 | 0.8824 | 0.8837 | 0.9277 |

## Odak sınıfların F1 skorları

| Model | Puanlama | Gitar | Piyano | Keman | Vokal |
|---|---|---:|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 0.7032 | 0.7904 | 0.6047 | 0.6779 |
| LSTM | Bilinmeyen = 0 | 0.5019 | 0.5514 | 0.4599 | 0.4151 |
| RNN | Bilinmeyen = 0 | 0.4688 | 0.4798 | 0.3919 | 0.3935 |
| CNN | Özgün bilinen etiketler | 0.8907 | 0.9091 | 0.8874 | 0.8674 |
| LSTM | Özgün bilinen etiketler | 0.7895 | 0.8800 | 0.8104 | 0.7184 |
| RNN | Özgün bilinen etiketler | 0.7826 | 0.8898 | 0.7810 | 0.6348 |
| CNN | Önceki 4 sınıflı model | 0.9614 | 0.9552 | 0.8639 | 0.9325 |
| LSTM | Önceki 4 sınıflı model | 0.9246 | 0.9338 | 0.8125 | 0.8660 |
| RNN | Önceki 4 sınıflı model | 0.9136 | 0.9130 | 0.8179 | 0.8851 |

## İki etiketi de bilinen piyano ve gitar kesitleri

| Model | Yanlış gitar uyarısı | Kaçırılan gitar | İkisi de bulundu |
|---|---:|---:|---:|
| CNN (Özgün bilinen etiketler) | 1/6 | 2/18 | 0/3 |
| LSTM (Özgün bilinen etiketler) | 0/6 | 5/18 | 0/3 |
| RNN (Özgün bilinen etiketler) | 0/6 | 6/18 | 0/3 |
| CNN (Önceki 4 sınıflı model) | 1/6 | 0/18 | 2/3 |
| LSTM (Önceki 4 sınıflı model) | 0/6 | 0/18 | 2/3 |
| RNN (Önceki 4 sınıflı model) | 0/6 | 1/18 | 0/3 |

[Sınıf bazında metrikler ve karışıklık matrisleri](validationMetrics.json)

Bilinmeyen = 0 puanlaması deney varsayımına dayanır. Özgün bilinen etiketler, OpenMIC'te yanıt birleştirilmiş çiftleri içerir.
Önceki dört sınıflı koşuyla etiket kuralı, çıktı sayısı ve eğitim kesitlerinin kapsamı birlikte değişti.
