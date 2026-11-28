# Geliştirme planı ve deney kayıtları

**Ders teslimi**, bir müzik kaydında duyulan odak enstrümanları ve vokali (**gitar, piyano, keman, vokal**) tahmin eden çok etiketli bir derin öğrenme sistemidir. Kapak bilgileri, bölüm sırası ve zorunlu diyagramlar [ders yönergesinde](courseRequirements.md) izlenir.

| Sıra | İş paketi | Bittiğini gösteren çıktı | Durum |
|---|---|---|---|
| 1 | Ortamı ve veri bölümlerini hazırla. Resmî eğitim havuzundan sanatçı bazında doğrulama kümesi oluştur. | `dataset/preparedSplits/`, [veri raporu](../data/openMicDataset.md#openmic-veri-denetimi), [ses bütünlüğü](../data/openMicDataset.md#ses-bütünlüğü) | Tamamlandı |
| 2 | Sesleri ortak örnekleme hızına (22.050 Hz) ve mono kanala dönüştür. 498 × 64 log-Mel önbelleğini üret ve dört odak sınıfın etiket dağılımını denetle. | `dataset/logMelCache/`, [özellik denetimi](../data/openMicDataset.md#odak-sınıfların-etiketleri-ve-ses-dönüşümü), `docs/data/logMelExample.png` | Tamamlandı |
| 3 | OpenMIC pozitif seçim yanlılığını (`pos_weight = N_neg / N_pos`) ve Mel bandı standardizasyonunu (`(x - mean) / std`) içeren ortak eğitim döngüsüyle RNN, LSTM ve 2D CNN modellerini eğit. | `models/openMicRnn4cBest.pt`, `models/openMicLstm4cBest.pt`, `models/openMicCnn4cBest.pt` | Tamamlandı |
| 4 | Doğrulama kümesinde F1 ve özgüllük (Specificity) dengesini gözeten sınıf eşiklerini seç. Sabit eşiklerle resmî test kümesinde değerlendir. | [Doğrulama raporu](../model/modelValidation.md), [sabit eşikler](../model/validationThresholds.json), [test sonuçları](../model/testResults.md), [ROC ve karışıklık matrisleri](../model/testFigures.pdf) | Tamamlandı |
| 5 | Uzun ses dosyalarını (MP3/WAV/OGG) 10 saniyelik pencerelerle analiz eden çıkarım aracını (`src/model/predictAudio.py`), tek sayfa HTML/JS arayüzünü (`web/index.html`) ve yerel tahmin sunucusunu (`web/serveApp.py`) hazırla. | `web/index.html`, `web/serveApp.py`, `src/model/predictAudio.py` | Tamamlandı |

---

## Deneylerin kapsamı

Örnek birimi benzersiz bir 10 saniyelik ses kesitidir. Aynı kesitte birden çok etiket bulunması veya eğitim sırasında zaman ve frekans maskelemesi uygulanması örnek sayısını artırmaz. Ders notunda belirtilen 10.000 örnek eşiği, yalnızca eğitim kesitleri sayılsa bile **20 sınıflı ana deneyde** karşılanır. Dört sınıflı odak deney tek başına bu büyüklüğe ulaşmaz. [Ders yönergesi](courseRequirements.md)

| Deney | Eğitim | Doğrulama | Raporlanan değerlendirme |
|---|---:|---:|---|
| Ana deney, 20 sınıf | 12.006 | 2.906 | Doğrulama macro F1 (@0,5): RNN 0,6078, LSTM 0,6409, CNN 0,6822. Bu koşular için resmî test skoru raporlanmadı. |
| Odak deney, 4 sınıf | 3.604 | 863 | Sabit doğrulama eşikleriyle 1.595 test kesitinde macro F1: RNN 0,8706, LSTM 0,8772, CNN 0,9133. |

Eski sonuçların kaynağı Git sürümü `f93fa54`, `docs/plans.md` ve `docs/lstmValidation.md` dosyalarıdır. Eski LSTM'nin dört odak sınıfındaki doğrulama F1 değerleri ortalandığında yaklaşık 0,8728 elde edilir. Güncel LSTM aynı sınıflarda ve aynı 0,5 eşiğinde 0,8802 alır. Yirmi sınıftan dörde geçiş, görünen skor artışının büyük kısmını açıklar. Mimari, normalizasyon ve eğitim ayarlarının ayrı ayrı katkısı ölçülmedi. [Güncel doğrulama sonuçları](../model/modelValidation.md)

Odak deneyin test accuracy değerleri, her sınıfın bilinen etiketleri için (TP + TN) / (TP + TN + FP + FN) ile hesaplandı. Genel sütunda 1.856 bilinen karar birlikte sayıldı. [Test karışıklık matrisleri](../model/testResults.md)

| Model | Gitar | Piyano | Keman | Vokal | Genel |
|---|---:|---:|---:|---:|---:|
| RNN | %87,8 | %88,7 | %80,7 | %78,1 | %83,6 |
| LSTM | %88,3 | %89,9 | %81,5 | %78,1 | %84,3 |
| CNN | %92,2 | %91,3 | %84,5 | %87,7 | %88,5 |

Yerel dört sınıflı Latest checkpoint geçmişlerinde LSTM'nin 10–35. epoch arasında eğitim kaybı 0,2668'den 0,1672'ye inerken doğrulama kaybı 0,2962'den 0,3280'e çıktı. Geç dönemde aşırı öğrenme belirtisi en açık bu modelde görüldü. RNN'nin doğrulama F1'i 26–35. epoch arasında 0,8747'den 0,8616'ya geriledi. CNN ise 32. epoch'taki 0,9278'den 35. epoch'ta 0,9251'e geldi ve görece kararlı kaldı. Sonuçlar tek tohum ve OpenMIC'in bilinen etiketleriyle sınırlıdır.

## 1. Veri bölümü ve dört odak sınıfın kapsamı

`python -m src.data.prepareSplits` komutu OpenMIC-2018 (20.000 kesit) üzerinde sanatçı kimliklerini 42 tohumuyla karıştırarak eğitim ve doğrulama sanatçılarını ayırır. Sanatçı 15155'in üç eğitim kaydı deney dışında tutulmuştur ([veri denetimi](../data/openMicDataset.md#openmic-veri-denetimi)).

20.000 sesin tamamı bütünlük denetiminden geçti. Sanatçı çakışması nedeniyle ayrılan üç kesitten sonra 19.997 kesit kaldı. Bunların 13.935'inde dört hedefin tamamı bilinmiyordu. Kalan 6.062 kesit, arşivin %30,31'idir. Bu 6.062 kesitin %59,45'i eğitimde, %14,24'ü doğrulamada, %26,31'i testte kullanıldı. Her kesitte yalnızca bilinen hedefler kayıp ve metriklere katıldı. [Ses denetimi](../data/openMicDataset.md#ses-bütünlüğü) · [Sınıf başına var/yok sayıları ve ortak ses dönüşümü](../data/openMicDataset.md#odak-sınıfların-etiketleri-ve-ses-dönüşümü)

Dört odak sınıf için bölüm sayıları:

| Bölüm | Toplam kesit | Sanatçı | En az 1 odak sınıfı bilinen kesit | Bilinen odak etiket hücresi |
|---|---:|---:|---:|---:|
| Eğitim | 12.006 | 4.094 | 3.604 | 4.116 |
| Doğrulama | 2.906 | 1.024 | 863 | 994 |
| Resmî test | 5.085 | 1.709 | 1.595 | 1.856 |
| Deney dışı | 3 | 1 | — | — |
| **Toplam** | **20.000** | **6.828** | **6.062** | **6.966** |

---

## 2. 1. Aşama (20 sınıf, 19.997 kesit) temel denemede saptanan darboğazlar ve 2. aşamaya geçiş

Dersin **en az 10.000 veri örneği** şartı doğrultusunda ilk aşamada OpenMIC-2018'in tamamı (**19.997 kesit**: 12.006 eğitim, 2.906 doğrulama, 5.085 resmî test) ve **20 sınıfın tamamı** üzerinde temel RNN, LSTM ve 2D CNN modelleri eğitilmiştir. Bu deneylerin tüm sayısal tabloları, hızlanma ölçümleri (`500,4 sn -> 14,7 sn`, 34 kat) ve sınıf bazında test sonuçları [1. aşama 20 sınıflı temel deney raporunda](../model/baseline20Classes.md) ayrıntılı olarak korunmaktadır:

| 1. Aşama Modeli (20 Sınıf) | Koşu | Parametre | En iyi epoch | Doğrulama kaybı | Doğrulama Macro F1 (@0,5) | Resmî Test Macro F1 | Resmî Test mAP |
|---|---|---:|---:|---:|---:|---:|---:|
| **Standart RNN** | `openMicRnnFull01` | 9.620 | 14 | 0,5170 | 0,6078 | 0,6735 | 0,6411 |
| **LSTM** | `openMicLstmFull03` | 34.580 | 47 | 0,5298 | 0,6409 | 0,6796 | 0,6663 |
| **2D CNN** | `openMicCnnFull01` | 28.436 | 9 | 0,4708 | 0,6822 | 0,7060 | 0,7137 |

1. aşamada saptanan üç kritik sorun:
1. **Giriş ölçekleme eksikliği:** Ham log-Mel değerleri `[-100, +49]` dB aralığında (standart sapma `~16,8`) olduğu için ağ girişinde standardizasyon yapılmadığında RNN/LSTM kapıları doyuma ulaşıyor ve doğrulama kaybı `0,47–0,53` bandında takılıyordu.
2. **OpenMIC pozitif seçim yanlılığı:** Bilinen etiketlerde pozitif oranı gitar için `%68,8`, piyano için `%69,0`, vokal için `%63,8` ve keman için `%56,0` olduğundan ağırlıksız kayıp ve saf F1 eşik seçimi modelleri sürekli pozitif tahmin üretmeye zorluyor, eşikleri `0,14–0,21` seviyesine düşürerek yüksek yanlış pozitif (FP) üretiyordu.
3. **Zaman ortalaması kaybı:** 498 zaman adımının yalnızca düz ortalamasını (`mean(dim=1)`) almak, kesitin kısa bir bölümünde duyulan enstrümanları bastırıyordu.

**2. Aşamada uygulanan çözümler (`src/model/train/trainLstm.py`, `src/model/evaluateModels.py`):**
- Eğitim kümesinden hesaplanan 64 Mel bandı ortalaması ve standart sapması model içine (`register_buffer`) kaydedilerek eğitim ve çıkarımda ortak `(x - mean) / std` standardizasyonu sağlandı.
- Eğitim kaybında sınıf başına `pos_weight = N_neg / N_pos` (`guitar: 0,453`, `piano: 0,449`, `violin: 0,785`, `voice: 0,566`) ve yumuşak uzlaşma hedefleri (`Y_true`) kullanıldı.
- RNN ve LSTM çift yönlü (bidirectional, 2 katman) yapıya ve **Attention + Mean + Max** birleşik zaman havuzlamasına geçirildi.
- 2D CNN mimarisine **BatchNorm2d**, **Dropout2d**, **SpecAugment** (zaman ve frekans maskeleme) ve **Mean + Max** zaman havuzlaması eklendi.

---

## 3. Eğitim ve doğrulama karşılaştırması (RNN, LSTM, 2D CNN)

Üç model de RTX 3070 Laptop GPU üzerinde aynı 3.604 eğitim ve 863 doğrulama kesitiyle, `batch_size=32`, `hidden=64`, `AdamW (lr=0,001, weight_decay=0,01)`, `CosineAnnealingLR` ve 35 epoch bütçesiyle eğitildi ([doğrulama raporu](../model/modelValidation.md)):

| Model | Koşu | Parametre | En iyi epoch | Eğitim kaybı | Doğrulama kaybı | Doğrulama Macro F1 (@0,5) | Doğrulama Macro F1 (Seçilen eşik) | Doğrulama Özgüllük (TNR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Standart RNN** | `openMicRnn4c` | 75.589 | 26 | 0,2622 | 0,3096 | 0,8747 | 0,8831 | 0,7823 |
| **LSTM** | `openMicLstm4c` | 200.005 | 27 | 0,1784 | 0,3256 | 0,8802 | 0,8858 | 0,7837 |
| **2D CNN** | `openMicCnn4c` | 207.076 | 32 | **0,1524** | **0,2248** | **0,9278** | **0,9301** | **0,8637** |

---

## 4. Resmî OpenMIC test kümesi sonuçları

Doğrulama kümesinde seçilen eşikler ([validationThresholds.json](../model/validationThresholds.json)) sabit tutularak 1.595 resmî test kesitinde değerlendirildi ([ayrıntılı test sonuçları](../model/testResults.md) · [ROC ve karışıklık matrisleri](../model/testFigures.pdf)):

| Model | Macro F1 | Micro F1 | mAP | Ortalama AUC | Accuracy | Ortalama Özgüllük (TNR) |
|---|---:|---:|---:|---:|---:|---:|
| **RNN** | 0,8706 | 0,8729 | 0,9306 | 0,8987 | 0,8362 | 0,7766 |
| **LSTM** | 0,8772 | 0,8807 | 0,9278 | 0,9004 | 0,8427 | 0,7520 |
| **2D CNN** | **0,9133** | **0,9108** | **0,9671** | **0,9489** | **0,8847** | **0,8372** |

**2D CNN sınıf bazında resmî test başarısı:**
- **Gitar (`guitar`):** F1 **0,9401** · Precision **0,9468** · Recall **0,9336** · AP **0,9779** · AUC **0,9673** · Özgüllük **%90,0** (135 TN, 15 FP)
- **Piyano (`piano`):** F1 **0,9373** · Precision **0,9308** · Recall **0,9439** · AP **0,9783** · AUC **0,9577** · Özgüllük **%84,6** (110 TN, 20 FP)
- **Vokal (`voice`):** F1 **0,8964** · Precision **0,9045** · Recall **0,8884** · AP **0,9710** · AUC **0,9558** · Özgüllük **%86,0** (129 TN, 21 FP)
- **Keman (`violin`):** F1 **0,8793** · Precision **0,8541** · Recall **0,9061** · AP **0,9412** · AUC **0,9149** · Özgüllük **%74,3** (176 TN, 61 FP)

---

## 5. Ses temsili karşılaştırması (Log-Mel özeti ve VGGish)

`python -m src.model.validation.compareRepresentations` komutu dört odak sınıfta zaman özeti (mean + std + max) üzerinden L2 lojistik regresyonla ham log-Mel özetini ve önceden eğitilmiş VGGish gömmelerini karşılaştırır ([temsil sonuçları](../experiments/representationResults.md)):
- **Log-Mel doğrusal özet:** Macro F1 **0,8479** (Gitar 0,9082 · Piyano 0,9091 · Keman 0,7097 · Vokal 0,8647)
- **VGGish doğrusal özet:** Macro F1 **0,9284** (Gitar 0,9608 · Piyano 0,9517 · Keman 0,8532 · Vokal 0,9481)
- Sıfırdan eğitilen **2D CNN (`0,9301` doğrulama Macro F1)**, zaman-frekans örüntülerini doğrudan işleyerek önceden eğitilmiş VGGish özetinin doğrulama başarısını yakalayıp geçmiştir.
## Valse kaydında gitar ve piyano tahminleri

Evgeny Grinko - Valse.mp3 için yerel `temp/docs/tempUploadHistory.json` dosyasındaki 28 Kasım 2026 tarihli son analizde 43 örtüşen pencere bulunuyor. Dört sınıflı modellerin sabit doğrulama eşiklerinde CNN 19, LSTM 17, RNN 2 pencerede gitar bildirdi. Her model 40 pencerede piyano bildirdi. Her birinin gitar bildirip piyano bildirmediği bir pencere vardı. Bunlar model kararlarıdır. Kaydın pencere düzeyinde doğrulanmış enstrüman etiketleri bulunmuyor.

OpenMIC-2018 etiketleri, hazırlanmış eğitim ve doğrulama bölümleri, `Y_mask` ve 0,5 uzlaşma eşiği kullanıldığında, eğitimde piyano bulunan 750 kesitin 46'sında gitarın yokluğu biliniyor. 698'inde gitar etiketi bilinmiyor. Doğrulamada piyano bulunan 135 kesitin altısında gitarın yokluğu biliniyor. Bu altı sesin log-Mel gösterimleri üzerinde dört sınıflı Best modelleri sabit eşiklerle değerlendirildi. CNN bir kesitte gitar bildirdi ve beşinde piyanoyu buldu. LSTM ve RNN altısında da piyanoyu buldu ve hiçbirinde gitar bildirmedi. Bu alt küme tek başına güvenilir bir hata oranı tahmini için küçüktür.

### Piyano ve gitar için kayıt bazında hata analizi

28 Kasım 2026 tarihinde üç model, iki etiketi de bilinen ve bu enstrümanlardan en az birini içeren bütün doğrulama ve resmî test kesitlerinde karşılaştırıldı. Her 10 saniyelik kesit ayrı bir `track_id` taşıyor. Doğrulamada 27 kayıt ve 23 sanatçı, testte 43 kayıt ve 32 sanatçı var. Gruplar yalnızca piyano ile gitarın etiketlerini tanımlar. Başka enstrümanlar da duyulabilir. Beklenen kararlar OpenMIC uzlaşma etiketlerine dayanır (varlık eşiği 0,5). [Kayıt bazında etiketler, skorlar ve kararlar](../experiments/pianoGuitarDecisions.csv)

Her model hücresindeki üç sayı sırasıyla piyano saptanan, gitar saptanan ve **iki kararı da doğru olan** kayıt sayısıdır.

| Bölüm | OpenMIC etiketleri | Kayıt | Sanatçı | CNN | LSTM | RNN |
|---|---|---:|---:|---|---|---|
| Doğrulama | Piyano var, gitar yok | 6 | 6 | 5 / 1 / 5 | 6 / 0 / 6 | 6 / 0 / 6 |
| Doğrulama | Gitar var, piyano yok | 18 | 18 | 0 / 18 / 18 | 3 / 18 / 15 | 5 / 17 / 12 |
| Doğrulama | İkisi de var | 3 | 1 | 2 / 3 / 2 | 2 / 3 / 2 | 0 / 3 / 0 |
| Test | Piyano var, gitar yok | 18 | 12 | 17 / 0 / 17 | 18 / 0 / 18 | 17 / 0 / 17 |
| Test | Gitar var, piyano yok | 24 | 20 | 2 / 23 / 21 | 5 / 21 / 17 | 5 / 21 / 18 |
| Test | İkisi de var | 1 | 1 | 0 / 1 / 0 | 0 / 1 / 0 | 0 / 1 / 0 |

CNN, *Rat and Cat* doğrulama kesitinde piyanoya %17,2 ve gitara %83,7 verdi. Buna karşılık Evgeny Grinko'nun *Sunset* kesitinde üç model de piyanoyu buldu, gitar skorları %4'ün altında kaldı. Birlikte etiketlenmiş tek test kaydı olan *Lavender* kesitinde üçü de gitarı bulurken piyanoyu kaçırdı. Üç doğrulama kaydı da aynı sanatçıdan geldiği için iki enstrümanın birlikte duyulduğu kayıtlar hakkında genelleme sınırlıdır.

Deneyi yeniden çalıştırmak için proje kökünde `python -m src.model.test.evaluatePianoGuitar` kullanılır. Betik OpenMIC-2018 seslerinden ortak log-Mel özelliklerini çıkarır, dört sınıflı Best ağırlıklarının SHA-256 değerlerini ve sınıf sırasını eşik kaydıyla karşılaştırır, ardından kesit kararlarını CSV'ye yazar. Doğrulama bölümü daha önce model ve eşik seçiminde kullanılmıştır. Resmî test sonuçları sabit modellerin geriye dönük hata analizidir. [Sabit eşikler ve model kimlikleri](../model/validationThresholds.json)

### Gitar etiketi bilinmeyen piyano kayıtlarının dinleme denetimi

Eğitimde piyano etiketi pozitif 750 kesitin 46'sında gitar yok, 6'sında gitar var ve 698'inde gitar bilinmiyor. İlk dinleme için son gruptaki kesit anahtarları sıralandı ve Python `random.Random(3573255846).sample(pool, 10)` ile geri koymadan çekildi. Örneklem 10 kayıt ve 9 sanatçı içeriyor. Seçimde model skorları kullanılmadı. Dinleyici gitar için var, yok veya emin değilim seçebilir.

İlk turda bir dinleyici 9 kesitte gitar duymadığını bildirdi. 8. kesitte (`143146_34560`) pes piyano notası ile efektli gitar veya bas arasında kararsız kaldı. Bu kesitin gitar etiketi bilinmiyor. Dinleyici kararları alındıktan sonra üç güncel Best modelin gitar kararları ortak log-Mel dönüşümü ve sabit doğrulama eşikleriyle hesaplandı. Üç model de 10 kesitin tamamında gitar eşiğinin altında kaldı. Dokuz belirgin kararda model başına yanlış gitar uyarısı 0/9 oldu. Örnekler eğitim bölümünden geldiği için bu sayı bağımsız bir performans ölçümü değildir. [Kesit bazında dinleyici ve model kararları](../experiments/pianoGuitarListeningReview.csv)

Ek eğitim etiketlerinin katkısı, aynı başlangıç ve eğitim ayarlarıyla yapılan iki koşunun ayrı sanatçılardan, her iki etiketi de denetlenmiş kayıtlarda karşılaştırılmasıyla ölçülebilir. Gitarsız piyanodaki yanlış alarmlar ve iki enstrümanın birlikte duyulduğu kesitlerde gitarın kaçırılması birlikte izlenmelidir. Ayrı kanallı kayıtlarla bu ayrımı değerlendirmek için sonraki veri adayı [MedleyDB](https://medleydb.weebly.com/description.html).
