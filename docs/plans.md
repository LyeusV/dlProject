# Geliştirme planı

**Ders teslimi** bir müzik kaydında duyulan enstrümanları ve vokali tahmin eden çok etiketli bir sistemdir. İlk aşamada klasör iskeleti kurulur. Eğitim kodu ve deneyler yarın başlar. Kapak bilgileri, bölüm sırası ve zorunlu diyagramlar [ders yönergesinde](courseRequirements.md) izlenir.

| Sıra | İş paketi | Bittiğini gösteren çıktı |
|---|---|---|
| 1 | Yarın ortamı ve veri bölümlerini hazırla. Resmî eğitim havuzundan sanatçı bazında doğrulama kümesi oluştur. Testte de görünen sanatçı için alınan kararı kaydet. | Tekrar üretilebilir bölüm listeleri, kesit sayıları ve örtüşme denetimi |
| 2 | Sesleri ortak örnekleme hızına ve kanal sayısına dönüştür. Her kesitten log-Mel spektrogramı üret. Ses, hedef, sınıf sırası ve etiket maskesinin eşleşmesini birkaç örnekte kontrol et. | Rapor için örnek spektrogram ve bilinen etiketleri |
| 3 | PyTorch ile 2D CNN ve LSTM eğitim ve test kodlarını yaz. CNN, log-Mel spektrogramının zaman ve frekans eksenlerindeki örüntüleri öğrenir. LSTM aynı spektrogramın sütunlarını zaman sırasıyla işler. Sınıflandırma kaybı yalnızca maskede bilinen hedeflerden hesaplanır. | Her iki modelle kısa bir eğitim ve doğrulama denemesi, kayıtlı modeli yeniden yükleyerek tahmin kontrolü |
| 4 | Kısa denemenin süresi ve bellek tüketimine göre gece eğitim bütçesini belirle. Doğrulama macro F1 değerine göre her koşunun en iyi ağırlıklarını seç. | Her deneyin ayarları, süreleri, eğitim geçmişi ve en iyi doğrulama ağırlıkları |
| 5 | Eşikleri doğrulama kümesinde seç. Sabit eşiklerle resmî testte yalnızca bilinen hedefleri değerlendir. | Sınıf bazında ROC ve 2 × 2 karışıklık matrisi, precision, recall, F1, toplu macro/micro F1 ve mAP |
| 6 | React ekranından MP3/WAV yüklemeyi Python tahmin servisine bağla. Servis, eğitimdeki ön işlemeyi kullanarak kesitleri puanlar. Kullanıcı desteklenen sınıfların şarkı genelindeki skorlarını görür. | Ekran prototipi ve gerçek kayıtla uçtan uca demo |

Kökteki `models/` eğitim çıktıları içindir. Modelin ağırlıklarıyla birlikte mimari ayarları, ön işleme parametreleri, sınıf sırası ve eşikler saklanır. Böylece React arayüzü, model değiştiğinde aynı servis üzerinden çalışabilir.

## Rapor ve sunum

Her iş paketi tamamlandığında gerçekleşen süreyi, kaynakları ve ölçülen sonuçları kaydet. Planlamada iş paketlerinden Gantt şemasını ve literatür taramasını, analizde veri örneklerini ve sayım tablolarını, tasarımda bileşen ilişkileri ile ekran taslağını, gerçekleştirimde önce sonuç ve grafikleri, ardından deney ortamını ve çalışan kodu sun. Kaynakçayı son bölüme yerleştir. [Veri sayımları](datasetAudit.md) · [Ses bütünlüğü](audioIntegrity.md)

## Dört deney ve gece eğitim bütçesi

| Mimari | Sıfırdan | Özdenetimli ön eğitimden sonra |
|---|---|---|
| 2D CNN | Maskeli sınıflandırma kaybıyla eğit | Eğitim seslerinde gizlenen spektrogram bölgelerini tahmin et, ardından aynı etiketlerle ince ayar yap |
| LSTM | Maskeli sınıflandırma kaybıyla eğit | Aynı ön eğitim görevini uygula, ardından aynı etiketlerle ince ayar yap |

Her kesitte en az bir bilinen etiket var. Dört deney aynı eğitim seslerini, veri bölümlerini ve metrikleri kullanır. Doğrulama ve test sesleri ön eğitimin dışında tutulur. Her mimari için ön eğitimin katkısını ve ek işlem süresini ayrı raporla.

i7-12700H, 40 GB DDR4, RTX 3070 Laptop 8 GB ve SSD üzerinde önce log-Mel girdilerini hazırla. Her mimarinin bir sınıflandırma epoch’unu doğrulama dahil zamanla. İki ön eğitim görevinin adım sürelerini de ölç. Yaklaşık 12.700 kesit ve 64 örneklik batch ile epoch başına yaklaşık 200 adım beklenir. Dört sınıflandırma koşusu için 20’şer, iki ön eğitim için 10’ar epoch örnek bütçedir. Toplam 100 epoch için ortalama 2, 4 veya 6 dakika sırasıyla 3 saat 20 dakika, 6 saat 40 dakika veya 10 saat eder. Bunlar ölçüm öncesi senaryolardır. Sekiz saatlik pencereye göre kararı pilot ölçümlerden sonra ver. Süre daralırsa önce sıfırdan CNN ve LSTM koşularını tamamla.
