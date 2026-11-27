# OpenMIC-2018 ses denetimi

27 Kasım 2026 tarihinde OpenMIC-2018 v1.0.0 arşivi Zenodo'dan indirildi. Arşiv `dataset/openMicArchive.tgz` konumunda, sesler `dataset/openmic-2018/audio` altında bulunuyor. İndirilen arşivin boyutu 2.623.376.754 bayt. MD5 değeri `e4ccf187e2bb5ab2e115416e8aafe7f4` ile Zenodo kaydındaki değer eşleşti. [Zenodo veri kaydı ve indirme kaynağı](https://zenodo.org/records/1432913)

## Yerel ölçümler

| Kontrol | Sonuç |
|---|---:|
| Sağlama listesinde beklenen ses | 20.000 |
| Açılan klasörde doğru MD5 değerine sahip ses | 20.000 (%100) |
| Eksik veya fazladan ses | 0 |
| Tamamı PCM örneklerine çözülen ve tüm değerleri sonlu kayıt | 20.000 (%100) |
| Tam 10 saniye süren kayıt | 20.000 (%100) |
| Tüm örnekleri sıfır olan kayıt | 0 |
| Aynı dosya içeriğinin birebir kopyaları | 0 |
| Ses denetimi sonucunda elenen / kalan | 0 / 20.000 (%100 kaldı) |

Süre her kaydın çözülen örnek sayısının kanal başına örnekleme hızına bölünmesiyle hesaplandı. Toplam süre **55 saat 33 dakika 20 saniye**. Arşivdeki her OGG dosyası Python SoundFile 0.14.0 ve libsndfile 1.2.2 ile baştan sona çözüldü. Açılan klasördeki dosyaların her biri ayrıca yayıncının `checksums/openmic-2018-audio.csv` listesiyle eşleştirildi. Birebir kopya ölçümü sıkıştırılmış dosya baytlarına, sessizlik ölçümü ise tüm kanallardaki örneklerin tam sıfır olmasına dayanıyor. Benzer müzik içeriği ve düşük ses seviyesi için ayrı ölçümler gerekir.

| Örnekleme hızı | Kesit | Toplamdaki pay (%) |
|---|---:|---:|
| 44.100 Hz | 19.031 | 95,155 |
| 48.000 Hz | 824 | 4,120 |
| 22.050 Hz | 114 | 0,570 |
| 32.000 Hz | 26 | 0,130 |
| 16.000 Hz | 2 | 0,010 |
| 24.000 Hz | 2 | 0,010 |
| 11.025 Hz | 1 | 0,005 |

Kayıtların 19.682'si stereo (%98,41), 318'i mono (%1,59). Bu dağılım, model girdisi hazırlanırken ortak bir örnekleme hızı ve kanal düzeni seçilmesinin gerekçesidir. Buradaki sayılar orijinal seslere aittir. Yeniden örnekleme ve kanal dönüştürme, ön işleme aşamasında ayrıca kaydedilecektir.
