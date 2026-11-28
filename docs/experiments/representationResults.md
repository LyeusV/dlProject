# Dört hedef kaynak için ses temsili karşılaştırması

Gitar (`guitar`), piyano (`piano`), keman (`violin`) ve vokal (`voice`) için yalnızca bilinen doğrulama etiketleri puanlandı. Zaman ekseni ortalama, standart sapma ve maksimum ile özetlendi; sınıf dengesizliği için `pos_weight = N_neg / N_pos` kullanıldı. Karar eşiği 0,5.

| Temsil | Gitar F1 | Piyano F1 | Keman F1 | Vokal F1 | Macro F1 | Gitar FP / negatif | Piyanolu alt kümede gitar FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| logMel | 0.9082 | 0.9091 | 0.7097 | 0.8647 | 0.8479 | 15/69 | 2/6 |
| vggish | 0.9608 | 0.9517 | 0.8532 | 0.9481 | 0.9284 | 7/69 | 0/6 |
