# Odak sınıflar için ses girdisi ve etiket kontrolü

Projenin odaklandığı dört hedef kaynak: **gitar (`guitar`), piyano (`piano`), keman (`violin`) ve vokal (`voice`)**. Kaynaklar OpenMIC-2018 v1.0.0 ses dosyaları, NPZ etiket matrisi, sınıf haritası ve yerel bölüm listeleridir. Maskesi açık hücrelerde 0,5 ve üzeri uzlaşma skoru ikili değerlendirmede pozitif sayıldı.

## Bölüm bazında hedef sınıf kapsama özeti

| Bölüm | Toplam kesit | En az 1 hedefi bilinen kesit | Bilinen hedef hücre sayısı |
|---|---:|---:|---:|
| Eğitim | 12006 | 3604 | 4116 |
| Doğrulama | 2906 | 863 | 994 |
| Resmî test | 5085 | 1595 | 1856 |
| **Toplam** | 19997 | 6062 | 6966 |

## Sınıf bazında etiket dağılımı

| Sınıf | Eğitim var | Eğitim yok | Eğitim bilinmeyen | Doğrulama var | Doğrulama yok | Doğrulama bilinmeyen | Test var | Test yok | Test bilinmeyen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| guitar | 647 | 293 | 11066 | 205 | 69 | 2632 | 286 | 150 | 4649 |
| piano | 750 | 337 | 10919 | 135 | 83 | 2688 | 285 | 130 | 4670 |
| violin | 634 | 498 | 10874 | 145 | 124 | 2637 | 394 | 237 | 4454 |
| voice | 611 | 346 | 11049 | 153 | 80 | 2673 | 224 | 150 | 4711 |
| **Toplam** | 2642 | 1474 | 43908 | 638 | 356 | 10630 | 1189 | 667 | 18484 |

## Pozitif seçim yanlılığı ve dengeli kayıp kararı

OpenMIC-2018'de bilinen etiketler arasında pozitif oranı gitar için %68,8, piyano için %69,0, vokal için %63,8 ve keman için %56,0'dır. Ağırlıksız ikili çapraz entropi kullanıldığında modeller belirsiz kesitlerde pozitif sınıfa yönelmekte ve yüksek yanlış pozitif üretmektedir. Bu nedenle eğitimde her sınıf için bilinen negatif/pozitif oranından hesaplanan `pos_weight = N_neg / N_pos` ağırlığı ve eğitim kümesi üzerinden hesaplanan Mel bandı standardizasyonu `(x - mean) / std` kullanılır.

## Ortak ses dönüşümü

Kanalların ortalaması alınarak mono sinyal üretildi. Polifaz filtreyle 22050 Hz örnekleme hızına dönüştürüldü. 1024 örnekli periyodik Hann penceresi ve 441 örnekli adım (20 ms) kullanıldı. Doldurma yapılmadan güç spektrumu 0–11.025 Hz arası 64 üçgen HTK Mel filtresinde toplandı. 10 × log10 dönüşümünden önce güç için 1e-10 alt sınırı uygulandı. Her 10 saniyelik kesit 498 × 64 boyutunda tablo üretir.

![Gitar etiketli eğitim kesitinin log-Mel spektrogramı](logMelExample.png)

Kontrol edilen üç eğitim kesiti: 001383_134400, 000046_3840, 000139_119040. Yeniden üretmek için proje Python ortamında `python src/inspectFeatures.py` çalıştırılır.
