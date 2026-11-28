# Yeni Mimariyle 20 Sınıflı Maskeli Eğitim (`try/`) vs. Diğer Kategoriler

12.006 eğitim, 2.906 doğrulama ve 5.085 resmî test kesitinin tamamında 2. aşama mimarisi (gömülü Mel standardizasyonu `(x - mean) / std`, bilinen etiketlerden `pos_weight = N_neg / N_pos`, `BatchNorm2d`/`LayerNorm`, `SpecAugment` ve `Attention + Mean + Max` havuzlaması) ve **`Y_mask` maskeli kayıp** ile eğitildi.

## Resmî Test Kümesi Özet Karşılaştırması (5.085 Kesit)

| Model | 20 Sınıf Macro F1 | 20 Sınıf mAP | 4 Odak Sınıf Macro F1 | 4 Odak Sınıf mAP | 4 Odak Sınıf Özgüllük (TNR) | Gitar F1 | Piyano F1 | Keman F1 | Vokal F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **CNN (20c Yeni Mimari)** | 0.7437 | 0.7757 | **0.9141** | **0.9644** | 0.8196 | 0.9342 | 0.9379 | 0.8908 | 0.8935 |
| **LSTM (20c Yeni Mimari)** | 0.6905 | 0.6985 | **0.8610** | **0.9283** | 0.7862 | 0.9056 | 0.9091 | 0.7995 | 0.8300 |
| **RNN (20c Yeni Mimari)** | 0.6835 | 0.6833 | **0.8521** | **0.9144** | 0.7708 | 0.8191 | 0.9136 | 0.8678 | 0.8080 |
