# Geliştirme planı

**Ders teslimi** bir müzik kaydında duyulan enstrümanları ve vokali tahmin eden çok etiketli bir sistemdir. İlk aşamada klasör iskeleti kurulur. Eğitim kodu ve deneyler yarın başlar. Kapak bilgileri, bölüm sırası ve zorunlu diyagramlar [ders yönergesinde](courseRequirements.md) izlenir.

| Sıra | İş paketi | Bittiğini gösteren çıktı |
|---|---|---|
| 1 | Yarın ortamı ve veri bölümlerini hazırla. Resmî eğitim havuzundan sanatçı bazında doğrulama kümesi oluştur. Testte de görünen sanatçı için alınan kararı kaydet. | Tekrar üretilebilir bölüm listeleri, kesit sayıları ve örtüşme denetimi |
| 2 | Sesleri ortak örnekleme hızına ve kanal sayısına dönüştür. Her kesitten log-Mel spektrogramı üret. Ses, hedef, sınıf sırası ve etiket maskesinin eşleşmesini birkaç örnekte kontrol et. | Rapor için örnek spektrogram ve bilinen etiketleri |
| 3 | PyTorch ile basit RNN ve LSTM eğitim ve test kodlarını yaz. Her iki model de aynı log-Mel vektörlerini zaman sırasıyla işler. Sınıflandırma kaybı yalnızca maskede bilinen hedeflerden hesaplanır. | Her iki modelle kısa bir eğitim ve doğrulama denemesi, kayıtlı modeli yeniden yükleyerek tahmin kontrolü |
| 4 | Kısa denemenin süresi ve bellek tüketimine göre gece eğitim bütçesini belirle. Doğrulama macro F1 değerine göre her koşunun en iyi ağırlıklarını seç. | Her deneyin ayarları, süreleri, eğitim geçmişi ve en iyi doğrulama ağırlıkları |
| 5 | Eşikleri doğrulama kümesinde seç. Sabit eşiklerle resmî testte yalnızca bilinen hedefleri değerlendir. | Sınıf bazında ROC ve 2 × 2 karışıklık matrisi, precision, recall, F1, toplu macro/micro F1 ve mAP |
| 6 | React ekranından MP3/WAV yüklemeyi Python tahmin servisine bağla. Servis, eğitimdeki ön işlemeyi kullanarak kesitleri puanlar. Kullanıcı desteklenen sınıfların şarkı genelindeki skorlarını görür. | Ekran prototipi ve gerçek kayıtla uçtan uca demo |

Kökteki `models/` eğitim çıktıları içindir. Modelin ağırlıklarıyla birlikte mimari ayarları, ön işleme parametreleri, sınıf sırası ve eşikler saklanır. Böylece React arayüzü, model değiştiğinde aynı servis üzerinden çalışabilir.

## Rapor ve sunum

Her iş paketi tamamlandığında gerçekleşen süreyi, kaynakları ve ölçülen sonuçları kaydet. Planlamada iş paketlerinden Gantt şemasını ve literatür taramasını, analizde veri örneklerini ve sayım tablolarını, tasarımda bileşen ilişkileri ile ekran taslağını, gerçekleştirimde önce sonuç ve grafikleri, ardından deney ortamını ve çalışan kodu sun. Kaynakçayı son bölüme yerleştir. [Veri sayımları](datasetAudit.md) · [Ses bütünlüğü](audioIntegrity.md)

## Deney sırası ve süre bütçesi

1. **Ders teslimi için temel karşılaştırma.** Basit RNN ve LSTM modellerini sıfırdan, aynı eğitim ve doğrulama bölümlerinde eğit. Bilinen etiket maskesini, ön işlemeyi ve model seçme ölçütünü ortak tut. Her iki modelin test sonuçlarını, sınıf bazında ROC eğrilerini ve 2 × 2 karışıklık matrislerini raporla.
2. **Vakit kalırsa CNN.** Aynı log-Mel girdisini zaman-frekans düzlemi olarak işleyen bir 2D CNN eğit. Aynı veri bölümleri ve metriklerle RNN ve LSTM sonuç tablosuna ekle.
3. **Son aşamada, vakit kalırsa özdenetimli ön eğitim.** Yalnızca eğitim seslerinde gizlenen spektrogram bölgelerini tahmin etmeyi öğrenen bir modeli bilinen etiketlerle ince ayarla. Katkısını aynı mimarinin sıfırdan eğitilmiş sürümüyle ölç. Bu deney gelecek çalışmalara bırakılabilir.

Gece bütçesi için i7-12700H ve RTX 3070 Laptop üzerinde önce basit RNN ve LSTM ile doğrulama dahil birer epoch zamanla. Her modelin ölçülen süresini planlanan epoch sayısıyla çarp. Arayüz, değerlendirme ve rapora süre ayırdıktan sonra ek deneylere karar ver.
