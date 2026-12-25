# Yeniden eğitilen modellerin doğrulama sonuçları

Toplam 2906 doğrulama kesitinin 863 tanesinde en az bir odak sınıf etiketi biliniyor (994 kesit-sınıf çifti). Tüm satırlarda eşik 0,5. Her sınıfın F1 hesabına yalnızca bilinen etiketler girer. Macro F1, ilgili sınıfların F1 değerlerinin aritmetik ortalamasıdır.

| Model | Sürüm | Tüm 20 macro F1 | Ortak 4 macro F1 | Gitar F1 | Piyano F1 | Keman F1 | Vokal F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN | Yeniden eğitilen | 0.6842 | 0.8981 | 0.9292 | 0.9353 | 0.8348 | 0.8931 |
| CNN | Güncel | — | 0.9278 | 0.9590 | 0.9552 | 0.8678 | 0.9290 |
| LSTM | Yeniden eğitilen | 0.6409 | 0.8725 | 0.8866 | 0.9466 | 0.7841 | 0.8727 |
| LSTM | Güncel | — | 0.8802 | 0.9185 | 0.9259 | 0.8066 | 0.8699 |
| RNN | Yeniden eğitilen | 0.6078 | 0.8691 | 0.9260 | 0.9236 | 0.7601 | 0.8667 |
| RNN | Güncel | — | 0.8747 | 0.9018 | 0.9130 | 0.8027 | 0.8814 |

## Tarihsel koşularla karşılaştırma

Referans değerler `f1b8922:docs/plans.md` içindeki 20 sınıflı doğrulama tablosundan alındı. Yeni değerler bu dizindeki Best ağırlıkları tekrar yüklenerek hesaplandı. Epoch ve kayıp aynı ağırlık dosyasındaki eğitim geçmişindendir.

| Model | Yeni en iyi epoch | Yeni doğrulama kaybı | Referans macro F1 | Yeni macro F1 |
|---|---:|---:|---:|---:|
| CNN | 9 | 0.4705 | 0.6822 | 0.6842 |
| LSTM | 47 | 0.5298 | 0.6409 | 0.6409 |
| RNN | 14 | 0.5170 | 0.6078 | 0.6078 |
