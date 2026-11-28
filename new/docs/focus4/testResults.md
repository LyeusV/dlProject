# OpenMIC 4 sınıflı deney · Resmî test

Değerlendirilen kesit sayısı 5085. Skorlar sınıf başına kilitli eşiklerle hesaplandı.

| Model | Puanlama | Sınıflar | Macro F1 | Micro F1 | mAP |
|---|---|---|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 4 | 0.6816 | 0.6804 | 0.7522 |
| LSTM | Bilinmeyen = 0 | 4 | 0.4587 | 0.4680 | 0.4706 |
| RNN | Bilinmeyen = 0 | 4 | 0.4379 | 0.4383 | 0.4679 |
| CNN | Özgün bilinen etiketler | 4 | 0.8548 | 0.8532 | 0.9644 |
| LSTM | Özgün bilinen etiketler | 4 | 0.7151 | 0.7294 | 0.9367 |
| RNN | Özgün bilinen etiketler | 4 | 0.7918 | 0.7992 | 0.9358 |
| CNN | Önceki maskeli 4 sınıflı model | 4 | 0.9133 | 0.9108 | 0.9671 |
| LSTM | Önceki maskeli 4 sınıflı model | 4 | 0.8772 | 0.8807 | 0.9278 |
| RNN | Önceki maskeli 4 sınıflı model | 4 | 0.8706 | 0.8729 | 0.9306 |
| CNN | 20 sınıflı model · bilinmeyen = 0 | 4 | 0.6747 | 0.6696 | 0.7686 |
| LSTM | 20 sınıflı model · bilinmeyen = 0 | 4 | 0.4590 | 0.4690 | 0.4945 |
| RNN | 20 sınıflı model · bilinmeyen = 0 | 4 | 0.4390 | 0.4540 | 0.4747 |
| CNN | 20 sınıflı model · bilinen | 4 | 0.8714 | 0.8739 | 0.9699 |
| LSTM | 20 sınıflı model · bilinen | 4 | 0.7584 | 0.7744 | 0.9397 |
| RNN | 20 sınıflı model · bilinen | 4 | 0.7580 | 0.7849 | 0.9340 |

## Odak sınıfların F1 skorları

| Model | Puanlama | Gitar | Piyano | Keman | Vokal |
|---|---|---:|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 0.6435 | 0.7823 | 0.6565 | 0.6442 |
| LSTM | Bilinmeyen = 0 | 0.4290 | 0.5444 | 0.5284 | 0.3328 |
| RNN | Bilinmeyen = 0 | 0.4028 | 0.5322 | 0.4687 | 0.3479 |
| CNN | Özgün bilinen etiketler | 0.8310 | 0.9168 | 0.8242 | 0.8473 |
| LSTM | Özgün bilinen etiketler | 0.6495 | 0.7731 | 0.7848 | 0.6529 |
| RNN | Özgün bilinen etiketler | 0.8259 | 0.7766 | 0.8249 | 0.7397 |
| CNN | Önceki maskeli 4 sınıflı model | 0.9401 | 0.9373 | 0.8793 | 0.8964 |
| LSTM | Önceki maskeli 4 sınıflı model | 0.9119 | 0.9278 | 0.8654 | 0.8038 |
| RNN | Önceki maskeli 4 sınıflı model | 0.9052 | 0.9197 | 0.8527 | 0.8048 |
| CNN | 20 sınıflı model · bilinmeyen = 0 | 0.6341 | 0.7786 | 0.6376 | 0.6484 |
| LSTM | 20 sınıflı model · bilinmeyen = 0 | 0.4328 | 0.5548 | 0.5088 | 0.3395 |
| RNN | 20 sınıflı model · bilinmeyen = 0 | 0.4361 | 0.5207 | 0.4760 | 0.3234 |
| CNN | 20 sınıflı model · bilinen | 0.8221 | 0.9151 | 0.8808 | 0.8676 |
| LSTM | 20 sınıflı model · bilinen | 0.7380 | 0.8333 | 0.8151 | 0.6471 |
| RNN | 20 sınıflı model · bilinen | 0.7500 | 0.8809 | 0.8313 | 0.5697 |

## İki etiketi de bilinen piyano ve gitar kesitleri

| Model | Yanlış gitar uyarısı | Kaçırılan gitar | İkisi de bulundu |
|---|---:|---:|---:|
| CNN (Özgün bilinen etiketler) | 0/18 | 8/24 | 0/1 |
| LSTM (Özgün bilinen etiketler) | 0/18 | 16/24 | 0/1 |
| RNN (Özgün bilinen etiketler) | 0/18 | 5/24 | 0/1 |
| CNN (Önceki maskeli 4 sınıflı model) | 0/18 | 1/24 | 0/1 |
| LSTM (Önceki maskeli 4 sınıflı model) | 0/18 | 3/24 | 0/1 |
| RNN (Önceki maskeli 4 sınıflı model) | 0/18 | 3/24 | 0/1 |
| CNN (20 sınıflı model · bilinen) | 0/18 | 8/24 | 0/1 |
| LSTM (20 sınıflı model · bilinen) | 0/18 | 8/24 | 0/1 |
| RNN (20 sınıflı model · bilinen) | 0/18 | 8/24 | 0/1 |

[Sınıf bazında metrikler ve karışıklık matrisleri](testMetrics.json)

Bilinmeyen = 0 puanlaması deney varsayımına dayanır. Özgün bilinen etiketler, OpenMIC'te yanıt birleştirilmiş çiftleri içerir.
Maskeli dört sınıflı model farklı etiket kuralı ve eğitim kapsamı kullanır.
