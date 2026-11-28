# Dört eğitim sürecinden model seçimi

Teslim hedefi gitar, piyano, keman ve vokalin 10 saniyelik kesitlerde tespitidir. Ölçüt dört sınıfın macro F1 ortalamasıdır. Seçilen süreç, bilinmeyen etiketleri maskeleyen dört çıkışlı eğitimdir. Bu süreçte 2D CNN birinci, LSTM ikinci, RNN üçüncüdür.

## Ortak doğrulama deneyi

OpenMIC-2018 doğrulama manifestindeki 2.906 kesitten en az bir odak etiketi bilinen 863 kesit ve 994 bilinen çift kullanıldı. Tüm Best ağırlıklarına aynı log-Mel önbelleği verildi. Tarihsel modeller `old/src/compareAudio.py` ile yüklendi. Her sınıfın bilinen çiftlerinde aynı dengeli eşik seçim fonksiyonu uygulandı. Eşik aralığı 0,35–0,75 ve seçim ölçütü 0,65 × F1 + 0,35 × dengeli doğruluktur. Eşik seçimi ve puanlama aynı doğrulama verisi üzerindedir. Bu analiz kayıtlı eşikleri değiştirmedi.

| Eğitim | CNN macro F1 | LSTM macro F1 | RNN macro F1 | CNN F1 @0,5 | CNN mAP | CNN ortalama özgüllük |
|---|---:|---:|---:|---:|---:|---:|
| Maskeli 20 (1. nesil temel modeller · `old/`) | 0,9117 | 0,8795 | 0,8761 | 0,8981 | 0,9301 | 0,8085 |
| ★ Maskeli 4 (2. nesil ana modeller · `models/`) | **0,9301** | **0,8858** | **0,8831** | **0,9278** | 0,9618 | 0,8637 |
| Maskeli 20 (2. nesil yeni mimari · `try/`) | 0,9118 | 0,8793 | 0,8703 | 0,9102 | 0,9644 | 0,8196 |
| Bilinmeyen negatif (`0`), 20 sınıf | 0,9141 | 0,8491 | 0,8626 | 0,9009 | 0,9657 | 0,9065 |
| Bilinmeyen negatif (`0`), 4 sınıf | 0,8995 | 0,8151 | 0,8565 | 0,8841 | 0,9691 | 0,9445 |

Yeni dört çıkışlı CNN en yüksek mAP ve özgüllüğe ulaştı. Maskeli dört çıkışlı CNN ise hem ortak eşik seçimiyle hem de sabit 0,5 eşiğinde en yüksek macro F1'i verdi. Eğitim kapsamı ve temel modellerin mimari ayarları da değiştiğinden farkı tek başına etiket kuralına bağlayamayız. Seçilen sürecin kayıtlı test sonuçları [test raporunda](testResults.md), deney ayarları [proje planında](plans.md) bulunur.
