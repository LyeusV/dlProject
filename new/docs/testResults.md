# OpenMIC 20 sınıflı deney · Resmî test

Değerlendirilen kesit sayısı 5085. Skorlar sınıf başına kilitli eşiklerle hesaplandı.

| Model | Puanlama | Sınıflar | Macro F1 | Micro F1 | mAP |
|---|---|---|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 20 | 0.5472 | 0.5621 | 0.6064 |
| CNN | Bilinmeyen = 0 | 4 | 0.6747 | 0.6696 | 0.7686 |
| LSTM | Bilinmeyen = 0 | 20 | 0.3579 | 0.3702 | 0.3558 |
| LSTM | Bilinmeyen = 0 | 4 | 0.4590 | 0.4690 | 0.4945 |
| RNN | Bilinmeyen = 0 | 20 | 0.3405 | 0.3508 | 0.3307 |
| RNN | Bilinmeyen = 0 | 4 | 0.4390 | 0.4540 | 0.4747 |
| CNN | Özgün bilinen etiketler | 20 | 0.7318 | 0.7587 | 0.8014 |
| CNN | Özgün bilinen etiketler | 4 | 0.8714 | 0.8739 | 0.9699 |
| LSTM | Özgün bilinen etiketler | 20 | 0.6276 | 0.6533 | 0.7176 |
| LSTM | Özgün bilinen etiketler | 4 | 0.7584 | 0.7744 | 0.9397 |
| RNN | Özgün bilinen etiketler | 20 | 0.6213 | 0.6458 | 0.7073 |
| RNN | Özgün bilinen etiketler | 4 | 0.7580 | 0.7849 | 0.9340 |
| CNN | Önceki 4 sınıflı model | 4 | 0.9133 | 0.9108 | 0.9671 |
| LSTM | Önceki 4 sınıflı model | 4 | 0.8772 | 0.8807 | 0.9278 |
| RNN | Önceki 4 sınıflı model | 4 | 0.8706 | 0.8729 | 0.9306 |

## Odak sınıfların F1 skorları

| Model | Puanlama | Gitar | Piyano | Keman | Vokal |
|---|---|---:|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 0.6341 | 0.7786 | 0.6376 | 0.6484 |
| LSTM | Bilinmeyen = 0 | 0.4328 | 0.5548 | 0.5088 | 0.3395 |
| RNN | Bilinmeyen = 0 | 0.4361 | 0.5207 | 0.4760 | 0.3234 |
| CNN | Özgün bilinen etiketler | 0.8221 | 0.9151 | 0.8808 | 0.8676 |
| LSTM | Özgün bilinen etiketler | 0.7380 | 0.8333 | 0.8151 | 0.6471 |
| RNN | Özgün bilinen etiketler | 0.7500 | 0.8809 | 0.8313 | 0.5697 |
| CNN | Önceki 4 sınıflı model | 0.9401 | 0.9373 | 0.8793 | 0.8964 |
| LSTM | Önceki 4 sınıflı model | 0.9119 | 0.9278 | 0.8654 | 0.8038 |
| RNN | Önceki 4 sınıflı model | 0.9052 | 0.9197 | 0.8527 | 0.8048 |

## İki etiketi de bilinen piyano ve gitar kesitleri

| Model | Yanlış gitar uyarısı | Kaçırılan gitar | İkisi de bulundu |
|---|---:|---:|---:|
| CNN (Özgün bilinen etiketler) | 0/18 | 8/24 | 0/1 |
| LSTM (Özgün bilinen etiketler) | 0/18 | 8/24 | 0/1 |
| RNN (Özgün bilinen etiketler) | 0/18 | 8/24 | 0/1 |
| CNN (Önceki 4 sınıflı model) | 0/18 | 1/24 | 0/1 |
| LSTM (Önceki 4 sınıflı model) | 0/18 | 3/24 | 0/1 |
| RNN (Önceki 4 sınıflı model) | 0/18 | 3/24 | 0/1 |

[Sınıf bazında metrikler ve karışıklık matrisleri](testMetrics.json)

Bilinmeyen = 0 puanlaması deney varsayımına dayanır. Özgün bilinen etiketler, OpenMIC'te yanıt birleştirilmiş çiftleri içerir.
Önceki dört sınıflı koşuyla etiket kuralı, çıktı sayısı ve eğitim kesitlerinin kapsamı birlikte değişti.
