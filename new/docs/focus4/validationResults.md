# OpenMIC 4 sınıflı deney · Doğrulama

Değerlendirilen kesit sayısı 2906. Skorlar sınıf başına kilitli eşiklerle hesaplandı.

| Model | Puanlama | Sınıflar | Macro F1 | Micro F1 | mAP |
|---|---|---|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 4 | 0.7029 | 0.7005 | 0.7778 |
| LSTM | Bilinmeyen = 0 | 4 | 0.4553 | 0.4538 | 0.4428 |
| RNN | Bilinmeyen = 0 | 4 | 0.4363 | 0.4261 | 0.4478 |
| CNN | Özgün bilinen etiketler | 4 | 0.8642 | 0.8643 | 0.9691 |
| LSTM | Özgün bilinen etiketler | 4 | 0.7281 | 0.7304 | 0.9397 |
| RNN | Özgün bilinen etiketler | 4 | 0.7945 | 0.7996 | 0.9416 |
| CNN | Önceki maskeli 4 sınıflı model | 4 | 0.9282 | 0.9308 | 0.9618 |
| LSTM | Önceki maskeli 4 sınıflı model | 4 | 0.8842 | 0.8856 | 0.9290 |
| RNN | Önceki maskeli 4 sınıflı model | 4 | 0.8824 | 0.8837 | 0.9277 |
| CNN | 20 sınıflı model · bilinmeyen = 0 | 4 | 0.6940 | 0.6864 | 0.7968 |
| LSTM | 20 sınıflı model · bilinmeyen = 0 | 4 | 0.4821 | 0.4817 | 0.4948 |
| RNN | 20 sınıflı model · bilinmeyen = 0 | 4 | 0.4335 | 0.4358 | 0.4937 |
| CNN | 20 sınıflı model · bilinen | 4 | 0.8886 | 0.8883 | 0.9657 |
| LSTM | 20 sınıflı model · bilinen | 4 | 0.7996 | 0.7993 | 0.9492 |
| RNN | 20 sınıflı model · bilinen | 4 | 0.7720 | 0.7761 | 0.9364 |

## Odak sınıfların F1 skorları

| Model | Puanlama | Gitar | Piyano | Keman | Vokal |
|---|---|---:|---:|---:|---:|
| CNN | Bilinmeyen = 0 | 0.7038 | 0.8067 | 0.6246 | 0.6766 |
| LSTM | Bilinmeyen = 0 | 0.5294 | 0.5212 | 0.4394 | 0.3311 |
| RNN | Bilinmeyen = 0 | 0.4378 | 0.5552 | 0.3804 | 0.3719 |
| CNN | Özgün bilinen etiketler | 0.8681 | 0.9380 | 0.8093 | 0.8413 |
| LSTM | Özgün bilinen etiketler | 0.7522 | 0.8035 | 0.7190 | 0.6376 |
| RNN | Özgün bilinen etiketler | 0.8453 | 0.8087 | 0.7955 | 0.7287 |
| CNN | Önceki maskeli 4 sınıflı model | 0.9614 | 0.9552 | 0.8639 | 0.9325 |
| LSTM | Önceki maskeli 4 sınıflı model | 0.9246 | 0.9338 | 0.8125 | 0.8660 |
| RNN | Önceki maskeli 4 sınıflı model | 0.9136 | 0.9130 | 0.8179 | 0.8851 |
| CNN | 20 sınıflı model · bilinmeyen = 0 | 0.7032 | 0.7904 | 0.6047 | 0.6779 |
| LSTM | 20 sınıflı model · bilinmeyen = 0 | 0.5019 | 0.5514 | 0.4599 | 0.4151 |
| RNN | 20 sınıflı model · bilinmeyen = 0 | 0.4688 | 0.4798 | 0.3919 | 0.3935 |
| CNN | 20 sınıflı model · bilinen | 0.8907 | 0.9091 | 0.8874 | 0.8674 |
| LSTM | 20 sınıflı model · bilinen | 0.7895 | 0.8800 | 0.8104 | 0.7184 |
| RNN | 20 sınıflı model · bilinen | 0.7826 | 0.8898 | 0.7810 | 0.6348 |

## İki etiketi de bilinen piyano ve gitar kesitleri

| Model | Yanlış gitar uyarısı | Kaçırılan gitar | İkisi de bulundu |
|---|---:|---:|---:|
| CNN (Özgün bilinen etiketler) | 0/6 | 2/18 | 2/3 |
| LSTM (Özgün bilinen etiketler) | 0/6 | 6/18 | 0/3 |
| RNN (Özgün bilinen etiketler) | 0/6 | 6/18 | 0/3 |
| CNN (Önceki maskeli 4 sınıflı model) | 1/6 | 0/18 | 2/3 |
| LSTM (Önceki maskeli 4 sınıflı model) | 0/6 | 0/18 | 2/3 |
| RNN (Önceki maskeli 4 sınıflı model) | 0/6 | 1/18 | 0/3 |
| CNN (20 sınıflı model · bilinen) | 1/6 | 2/18 | 0/3 |
| LSTM (20 sınıflı model · bilinen) | 0/6 | 5/18 | 0/3 |
| RNN (20 sınıflı model · bilinen) | 0/6 | 6/18 | 0/3 |

[Sınıf bazında metrikler ve karışıklık matrisleri](validationMetrics.json)

Bilinmeyen = 0 puanlaması deney varsayımına dayanır. Özgün bilinen etiketler, OpenMIC'te yanıt birleştirilmiş çiftleri içerir.
Maskeli dört sınıflı model farklı etiket kuralı ve eğitim kapsamı kullanır.
