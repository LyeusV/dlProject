# Ses girdisi ve etiket kontrolü

Kaynaklar OpenMIC-2018 v1.0.0 ses dosyaları, NPZ, sınıf haritası ve yerel bölüm listeleridir. Tabloda sayım birimi kesit-sınıf çiftidir. Maskesi açık hücrelerde 0,5 ve üzeri skor pozitif sayıldı.

| Sınıf | Eğitim var | Eğitim yok | Eğitim bilinmeyen | Doğrulama var | Doğrulama yok | Doğrulama bilinmeyen |
|---|---:|---:|---:|---:|---:|---:|
| accordion | 307 | 932 | 10767 | 67 | 227 | 2612 |
| banjo | 474 | 929 | 10603 | 118 | 219 | 2569 |
| bass | 319 | 828 | 10859 | 96 | 182 | 2628 |
| cello | 511 | 695 | 10800 | 87 | 171 | 2648 |
| clarinet | 337 | 1113 | 10556 | 59 | 235 | 2612 |
| cymbals | 646 | 393 | 10967 | 168 | 92 | 2646 |
| drums | 666 | 415 | 10925 | 162 | 80 | 2664 |
| flute | 388 | 813 | 10805 | 83 | 237 | 2586 |
| guitar | 647 | 293 | 11066 | 205 | 69 | 2632 |
| mallet_percussion | 422 | 642 | 10942 | 100 | 159 | 2647 |
| mandolin | 508 | 944 | 10554 | 144 | 241 | 2521 |
| organ | 418 | 774 | 10814 | 64 | 203 | 2639 |
| piano | 750 | 337 | 10919 | 135 | 83 | 2688 |
| saxophone | 680 | 731 | 10595 | 150 | 175 | 2581 |
| synthesizer | 683 | 324 | 10999 | 140 | 75 | 2691 |
| trombone | 512 | 1101 | 10393 | 122 | 304 | 2480 |
| trumpet | 664 | 1047 | 10295 | 163 | 256 | 2487 |
| ukulele | 445 | 1041 | 10520 | 111 | 238 | 2557 |
| violin | 634 | 498 | 10874 | 145 | 124 | 2637 |
| voice | 611 | 346 | 11049 | 153 | 80 | 2673 |
| **Toplam** | 10622 | 14196 | 215302 | 2472 | 3450 | 52198 |

## Ortak ses dönüşümü

Kanalların ortalaması alınarak mono sinyal üretildi. Polifaz filtreyle 22050 Hz örnekleme hızına dönüştürüldü. 1024 örnekli periyodik Hann penceresi ve 441 örnekli adım (20 ms) kullanıldı. Doldurma yapılmadan güç spektrumu 0–11.025 Hz arası 64 üçgen HTK Mel filtresinde toplandı. 10 × log10 dönüşümünden önce güç için 1e-10 alt sınırı uygulandı. Her zaman adımı 64 değer içerir. Bu ayarlar iki mimarinin aynı girdiyi kullanması için başlangıç seçimi olarak belirlendi.

![Gitar etiketli eğitim kesitinin log-Mel spektrogramı](logMelExample.png)

Açık renk ilgili zaman ve frekans bandındaki daha yüksek gücü gösterir. Etiketler kesitin tamamına aittir. Grafikteki her bölgeyi belirli bir enstrümana atayamayız.

Kontrol edilen üç eğitim kesiti: 001383_134400, 000046_3840, 000139_119040. Üçünde de çıktı 498 × 64 ve tüm değerler sonludur. Görseldeki kesitin NPZ hedefleri ve maskesi toplu CSV incelemesiyle uyuştu. Yeniden üretmek için bölüm listelerini hazırladıktan sonra proje Python ortamında `python src/inspectFeatures.py` çalıştırılır. Gerekli paketler NumPy, SciPy, SoundFile ve Matplotlib’dir.
