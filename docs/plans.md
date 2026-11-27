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

## Gerçekleşen veri bölümü

`python src/prepareSplits.py` komutu OpenMIC metadata dosyası ve resmî split01 listelerinden `dataset/preparedSplits/` altında sıralı kesit listeleri üretir. Python 3.12.10 ile sanatçı kimliklerini metin olarak sıralayıp 42 tohumuyla karıştırdık. Uygun sanatçıların %20’sini doğrulamaya ayırdık. Sanatçı 15155’in üç eğitim kaydını deney dışında tuttuk. Eğitim, doğrulama ve test sanatçı kümeleri ayrıktır.

| Bölüm | Kesit | Tüm kesitlerde pay | Sanatçı |
|---|---:|---:|---:|
| Eğitim | 12.006 | %60,030 | 4.094 |
| Doğrulama | 2.906 | %14,530 | 1.024 |
| Resmî test | 5.085 | %25,425 | 1.709 |
| Deney dışı | 3 | %0,015 | 1 |

Ortak log-Mel dönüşümü üç eğitim kesitinde doğrulandı. Eğitim ve doğrulama için sınıf sayımları [ses girdisi ve etiket kontrolünde](featureAudit.md) yer alıyor. Sıradaki adım maskeli kayıpla kısa bir LSTM eğitim denemesidir.

## Veri temizliğinden sonra model deneyleri

Önce eğitim ve doğrulamada sınıf başına pozitif, negatif ve bilinmeyen sayıları kontrol et. Bir eğitim kesitinde ses, hedef ve maske eşleşmesini göster. Ardından ortak log-Mel dönüşümüyle önce LSTM kur. Her sınıf için ayrı bir çıktı üret. Kısa denemede öğrenme hızı, gizli durum boyutu ve batch boyutunu kaydet. Ayarları doğrulama macro F1 ile seç. Basit RNN için aynı bölümleri, ön işlemeyi, maskeyi ve karşılaştırılabilir ayar arama bütçesini kullan.

Uzun eğitim öncesi doğrulama macro F1 belirlenen sayıda epoch boyunca iyileşmezse eğitimi durduracak early stopping uygula. Her epoch sonunda devam etmek için son durumu, skor yükseldiğinde değerlendirme için en iyi durumu kaydet. Örnek dosyalar `models/openMicLstmRun01Latest.pt` ve `models/openMicLstmRun01Best.pt`. Son durum model ve optimizer ağırlıklarını, epoch, deney ayarları, en iyi skor ve erken durdurma sayacını içersin. Kısa denemede kayıttan eğitime devam etmeyi doğrula.

## İlk LSTM denemesi

Kısa deneme için 42 tohumuyla eğitim listesinden 512, doğrulama listesinden 256 kesit seçildi. Bu alt kümelerde sırasıyla 1.032 ve 518 bilinen etiket var. Doğrulamada her sınıf için 4 ile 23 arasında pozitif örnek bulunuyor. Pilotun amacı veri akışını, kaydı ve süreyi ölçmek. Tam model karşılaştırması için tüm bölümler kullanılacak.

Tek katmanlı LSTM, 498 zaman adımının her birinde 64 Mel bandını alır. 64 boyutlu gizli çıktılar zaman boyunca ortalanır ve doğrusal katman 20 sınıf için birer skor üretir. İlk ayarlar Adam, öğrenme hızı 0,001 ve batch boyutu 16 olarak seçildi. İkili çapraz entropi yalnızca bilinen hedefler üzerinden ortalanır. Doğrulamada 0,5 olasılık eşiğiyle her pozitif desteği olan sınıfın F1 değeri hesaplanır ve sınıfların aritmetik ortalaması alınır. Nihai eşikler tam doğrulama kümesinde ayrıca seçilecektir.

Proje kökünde PowerShell komutu:
```powershell
.\.venv\Scripts\python.exe .\src\trainLstm.py
```

Varsayılan üst sınır 3 epoch. Doğrulama macro F1 artmadan 2 epoch geçerse eğitim durur. Her tamamlanan epoch sonunda kayıp, süre, macro F1, model, optimizer ve durdurma sayacı Latest.pt dosyasına yazılır. Skor iyileşince Best.pt de yazılır. Kesinti sonrası aynı komuta `--resume` eklenir. Tamamlanmamış epoch baştan çalışır. Ayrı deney için örneğin `--run openMicLstmPilot02` kullanılabilir. Eğitim ve doğrulama sınırları 0 seçilirse ilgili listenin tamamı kullanılır.

### İlk koşunun sonucu

`openMicLstmPilot01` koşusu CUDA üzerinde 512 eğitim ve 256 doğrulama kesitiyle üç epoch tamamladı. Kaynaklar terminal çıktısı ve model kayıtlarındaki deney geçmişidir.

| Epoch | Eğitim kaybı | Doğrulama kaybı | Doğrulama macro F1 | Süre |
|---:|---:|---:|---:|---:|
| 1 | 0,6736 | 0,6280 | 0,3927 | 25,8 sn |
| 2 | 0,6187 | 0,6062 | 0,3886 | 20,6 sn |
| 3 | 0,5874 | 0,5927 | 0,4369 | 21,5 sn |

Komutun toplam süresi 1 dk 12 sn. En yüksek doğrulama macro F1 üçüncü epoch’ta ölçüldü. Best ve Latest dosyaları bu epoch’u içeriyor. Koşu üç epoch sınırına ulaştı. Resmî test kullanılmadı.

Devam denemesinde 4. epoch 20,7 sn sürdü. Eğitim kaybı 0,5651, doğrulama kaybı 0,5858 ve macro F1 0,4226 oldu. En iyi kayıt üçüncü epoch’ta kaldı.

### Tam veri için süre referansı

Kullanıcının terminal ölçümü, kod sürümü 9acca42. openMicLstmFull01 ilk epoch, RTX 3070 Laptop, batch 16, eğitim 12.006 ve doğrulama 2.906 kesit. Eğitim kaybı 0,5735, doğrulama kaybı 0,5492, doğrulama macro F1 0,4893. Eğitim ve doğrulama birlikte 500,4 saniye, komut toplam 8 dk 24 sn sürdü. Bu koşuda ses her okumada yeniden dönüştürüldü.

Sonraki deneyde aynı bölümler ve dönüşümle hazırlama, diskten okuma, eğitim ve doğrulama sürelerini ayıracağız. Önce eğitim ve doğrulamanın ortak kullanacağı tabloları üreteceğiz. Sonra kayıtların yeniden kullanıldığını ve önceki temsille eşleştiğini kontrol edeceğiz.

### Paylaşılan log-Mel tabloları

`src/prepareFeatures.py` özgün log-Mel dönüşümünü dört CPU işçisiyle çalıştırır. Eğitim ve doğrulamadaki 14.912 kesit, `dataset/logMelCache/` altında 156 NumPy dosyasına yazıldı (1.901.121.024 bayt). Her dosyada kesit anahtarları sıralıdır. Dosya adı dönüşüm kodu ve kaynak anahtarları, dosya boyutları ve son değişiklik zamanlarından türetilir. Hazırlık kesilirse tamamlanan dosyalar yeniden kullanılır. Başlangıçta eğitim kodu kaynak imzalarını, tablo boyutunu ve veri türünü kontrol eder, dosyaları salt okunur bellek eşlemesiyle açar. Bölüm listesini veya ses dönüşümünü değiştirince etkilenen dosya grupları yeniden hazırlanmalıdır. Model ve öğrenme hızı değişiklikleri cache kimliğine dahil değildir.

| Ölçüm | Sonuç |
|---|---:|
| İlk üretim, süreç başlangıcından son dosyanın yazılmasına kadar | yaklaşık 5 dk 57 sn |
| İkinci hazırlık çalıştırması | 2,44 sn, 14.912 yeniden kullanım, 0 yeni tablo |
| Eğitim giriş yoluyla cache kontrolü ve açılışı, ayrı ölçüm | 0,68 sn |
| NPZ hedef, maske ve bölüm listelerini yükleme | 0,08 sn |
| Eğitimdeki tüm tabloları batch 16 ile okuma | 2,71 sn |
| Doğrulamadaki tüm tabloları batch 16 ile okuma | 0,68 sn |

Disk okuma deneyi üretimden hemen sonra yapıldı, işletim sisteminin dosya önbelleğinden yararlanabilir. Model hesaplaması bu sürelere dahil değildir. Sabit tohumla seçilen 16 kesitte disk tablosu ile özgün dönüşüm 1e-5 mutlak ve bağıl tolerans içinde eşleşti.

İlk üretim devam ederken tek işçili ayrı bir 96 kesit örnekleminde toplam dönüşüm 4,52 sn sürdü. Ses açma ve çözme 2,06 sn, mono ortalama 0,68 sn, yeniden örnekleme 0,67 sn, FFT 0,39 sn, kalan işlemler yaklaşık 0,72 sn tuttu. İlk tam üretimin ayrı yazma süresi kaydedilemedi. Betik sonraki üretimlerde kontrol, çıkarım ve disk yazma sürelerini ayrı basar. GPU ile FFT ve Mel çarpımı yapılabilir. OGG çözme ve taşımayı da içeren uçtan uca GPU süresi ölçülmedi. Şimdiki CPU yolunun çıktıları hazır olduğundan model deneylerinde bu maliyet tekrarlanmayacak.

Tam model hızlanması kullanıcının başlatacağı koşuda ölçülecek. Epoch çıktısı ve checkpoint geçmişi eğitim ve doğrulama sürelerini ayrıca içerir. Süre karşılaştırmasında önceki batch boyutu, veri bölümleri ve model ayarları korunmalıdır.

### Hazır tablolarla tam veri koşusu

openMicLstmFull01 aynı ayarlarla ilk epoch kaydından devam etti. İkinci epoch RTX 3070 Laptop üzerinde 14,7 saniye sürdü (eğitim 12,8 sn, doğrulama 1,9 sn). Başlangıçta tablo kontrolü 0,92 sn, etiket ve bölüm listeleri 0,07 sn aldı. Terminalde eğitim kaybı 0,5395, doğrulama kaybı 0,5371 ve doğrulama macro F1 0,4541 ölçüldü. İlk epoch’un 500,4 saniyesine göre gözlenen hızlanma yaklaşık 34 kattır. Skorlar farklı epoch’lara aittir, farktan ön işlemenin model başarısına etkisi çıkarılamaz.

### LSTM erken durdurma karşılaştırması

openMicLstmFull01 sabır 2 ile üçüncü epoch’ta durdu. En iyi doğrulama macro F1 birinci epoch’ta 0,4893 idi. openMicLstmFull02 aynı tohum, bölümler, mimari, batch boyutu, öğrenme hızı ve 0,5 eşiğiyle sıfırdan başlatıldı. Sabır 5 seçildi. Terminalde ilk üç epoch’un kayıpları ve F1 değerleri önceki koşuyla dört ondalık basamakta eşleşti. Dördüncü epoch’ta F1 0,5043 ile eski en iyiyi aştı. Onuncu epoch’ta eğitim kaybı 0,4746, doğrulama kaybı 0,5056 ve doğrulama macro F1 0,6061 oldu. Artış 0,1168. Best ve Latest kayıtları onuncu epoch’u içeriyor. Koşu 10 epoch üst sınırına ulaştı, erken durdurma sayacı sıfırdı. Kaynaklar terminal çıktısı ve openMicLstmFull02 checkpoint geçmişidir.

### Tam LSTM, sabır 10

openMicLstmFull03, 12.006 eğitim ve 2.906 doğrulama kesiti, sabit Adam öğrenme hızı 0,001, gizli boyut 64, batch 16, tohum 42, üst sınır 100 epoch. Kaynaklar Best ve Latest checkpoint geçmişleridir. En düşük doğrulama kaybı epoch 26’da 0,4880 (macro F1 0,6303), en yüksek doğrulama macro F1 ise epoch 47’de 0,6409 (doğrulama kaybı 0,5298) oldu. Sonraki on epoch’ta F1 rekoru aşılmayınca eğitim epoch 57’de durdu. Epoch süreleri toplamı 244,9 saniye. Model seçimi için önceden belirlenen ölçüte göre RNN karşılaştırmasında epoch 47 kullanılacak. Geç turlarda eğitim kaybı düşerken doğrulama kaybının yükselmesi aşırı öğrenme belirtisidir.

### Standart RNN ve LSTM doğrulama karşılaştırması

Kaynaklar openMicRnnFull01 ve openMicLstmFull03 koşularının yerel Best ve Latest checkpoint kayıtlarıdır. Kaydedilmiş ayarlarda yalnızca mimari alanı farklıdır. Her iki modelde tohum 42, gizli boyut 64, Adam öğrenme hızı 0,001, batch boyutu 16 ve sabır 10 kullanıldı. Bilinen etiketlerde 0,5 eşiğiyle en yüksek doğrulama macro F1 elde edilen epoch seçildi.

| Model | Parametre | Seçilen epoch | Doğrulama macro F1 | Seçilen epoch’ta doğrulama kaybı | Tamamlanan epoch | Toplam epoch süresi |
|---|---:|---:|---:|---:|---:|---:|
| Standart RNN | 9.620 | 14 | 0,6078 | 0,5170 | 24 | 92,1 sn |
| LSTM | 34.580 | 47 | 0,6409 | 0,5298 | 57 | 244,9 sn |

LSTM doğrulama macro F1 ölçütünde 0,0331 önde. RNN’de 15–24. epoch’lar 14. epoch’un skorunu aşmadı. Sonuçlar tek tohum ve ortak gizli boyutla yapılan karşılaştırmaya aittir. Resmî test değerlendirmesi eşik seçiminden sonra yapılacak.

### 2D CNN deneyi

openMicCnnFull01 için aynı bölüm listeleri, önceden hazırlanmış log-Mel girdileri, etiket maskesi ve eğitim döngüsü kullanılır. Üç adet 3 × 3 evrişim katmanında 16, 32 ve 64 filtre vardır. İlk katmanda zaman ekseninde adım 2 kullanılır. İlk iki katmandan sonra maksimum havuzlama uygulanır. Son katmanın çıktısı zaman boyunca ortalanır ve frekans ekseninde dört bölge korunur. Doğrusal katman 20 sınıf skoru üretir. Parametre sayısı 28.436. Adam öğrenme hızı 0,001, batch 16, tohum 42, sabır 10, üst sınır 100 epoch ve seçim eşiği 0,5. GPU üzerinde 16 doğrulama kesitinde ileri geçiş, maskeli kayıp ve ağırlıkların tekrar yüklenmesi kontrol edildi. Eğitim sonucunda en iyi doğrulama macro F1 ve süre kaydedilecek.

### Üç modelin doğrulama sonuçları

Aşağıdaki sonuçlar aynı 2.906 doğrulama kesitindeki bilinen etiketlere ve 0,5 karar eşiğine aittir. Kaynaklar her koşunun Best ve Latest checkpoint geçmişleridir. Süre, eğitim ve doğrulamayı içeren epoch sürelerinin toplamıdır.

| Model | Koşu | En iyi epoch | Macro F1 | Seçilen epoch’ta doğrulama kaybı | Tamamlanan epoch | Toplam süre |
|---|---|---:|---:|---:|---:|---:|
| 2D CNN | openMicCnnFull01 | 9 | 0,6822 | 0,4708 | 19 | 78,4 sn |
| LSTM | openMicLstmFull03 | 47 | 0,6409 | 0,5298 | 57 | 244,9 sn |
| Standart RNN | openMicRnnFull01 | 14 | 0,6078 | 0,5170 | 24 | 92,1 sn |

Tek tohumlu bu karşılaştırmada en yüksek doğrulama macro F1 skorunu openMicCnnFull01Best.pt aldı. CNN doğrulama kaybı 12. epoch’ta 0,4542 ile en düşük değerine ulaştı. Model seçim ölçütü macro F1 olduğu için dokuzuncu epoch saklandı. 10–19. epoch’larda bu skor aşılmadı. Resmî test değerlendirmesi model ve eşik seçiminden sonra yapılacak.
