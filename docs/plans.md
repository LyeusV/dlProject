# Geliştirme planı ve deney kayıtları

**Ders teslimi**, bir müzik kaydında duyulan odak enstrümanları ve vokali (**gitar, piyano, keman, vokal**) tahmin eden çok etiketli bir derin öğrenme sistemidir. Kapak bilgileri, bölüm sırası ve zorunlu diyagramlar [ders yönergesinde](courseRequirements.md) izlenir.

| Sıra | İş paketi | Bittiğini gösteren çıktı | Durum |
|---|---|---|---|
| 1 | Ortamı ve veri bölümlerini hazırla. Resmî eğitim havuzundan sanatçı bazında doğrulama kümesi oluştur. | `dataset/preparedSplits/`, [veri raporu](datasetAudit.md), [ses bütünlüğü](audioIntegrity.md) | Tamamlandı |
| 2 | Sesleri ortak örnekleme hızına (22.050 Hz) ve mono kanala dönüştür. 498 × 64 log-Mel önbelleğini üret ve dört odak sınıfın etiket dağılımını denetle. | `dataset/logMelCache/`, [özellik denetimi](featureAudit.md), `docs/logMelExample.png` | Tamamlandı |
| 3 | OpenMIC pozitif seçim yanlılığını (`pos_weight = N_neg / N_pos`) ve Mel bandı standardizasyonunu (`(x - mean) / std`) içeren ortak eğitim döngüsüyle RNN, LSTM ve 2D CNN modellerini eğit. | `models/openMicRnn4cBest.pt`, `models/openMicLstm4cBest.pt`, `models/openMicCnn4cBest.pt` | Tamamlandı |
| 4 | Doğrulama kümesinde F1 ve özgüllük (Specificity) dengesini gözeten sınıf eşiklerini seç. Sabit eşiklerle resmî test kümesinde değerlendir. | [Doğrulama raporu](modelValidation.md), [sabit eşikler](validationThresholds.json), [test sonuçları](testResults.md), [ROC ve karışıklık matrisleri](testFigures.pdf) | Tamamlandı |
| 5 | Uzun ses dosyalarını (MP3/WAV/OGG) 10 saniyelik pencerelerle analiz eden çıkarım aracını (`src/predictAudio.py`) ve kullanıcı arayüzünü hazırla. | `src/predictAudio.py` hazır; Web arayüzü (`web/`) sıradaki adım | Devam ediyor |

---

## 1. Veri bölümü ve dört odak sınıfın kapsamı

`python src/prepareSplits.py` komutu OpenMIC-2018 (20.000 kesit) üzerinde sanatçı kimliklerini 42 tohumuyla karıştırarak eğitim ve doğrulama sanatçılarını ayırır. Sanatçı 15155'in üç eğitim kaydı deney dışında tutulmuştur ([veri denetimi](datasetAudit.md)).

Dört odak sınıf (**gitar `guitar`, piyano `piano`, keman `violin`, vokal `voice`**) için bölüm sayıları ([özellik denetimi](featureAudit.md)):

| Bölüm | Toplam kesit | Sanatçı | En az 1 odak sınıfı bilinen kesit | Bilinen odak etiket hücresi |
|---|---:|---:|---:|---:|
| Eğitim | 12.006 | 4.094 | 3.604 | 4.116 |
| Doğrulama | 2.906 | 1.024 | 863 | 994 |
| Resmî test | 5.085 | 1.709 | 1.595 | 1.856 |
| Deney dışı | 3 | 1 | — | — |
| **Toplam** | **20.000** | **6.828** | **6.062** | **6.966** |

---

## 2. Önceki 20 sınıflı temel denemede saptanan darboğazlar ve mimari iyileştirmeler

İlk aşamada 20 sınıfın tamamı üzerinde yapılan ham denemelerde üç kritik sorun saptandı:
1. **Giriş ölçekleme eksikliği:** Ham log-Mel değerleri `[-100, +49]` dB aralığında (standart sapma `~16,8`) olduğu için ağ girişinde standardizasyon yapılmadığında RNN/LSTM kapıları doyuma ulaşıyor ve doğrulama kaybı `0,47–0,53` bandında takılıyordu.
2. **OpenMIC pozitif seçim yanlılığı:** Bilinen etiketlerde pozitif oranı gitar için `%68,8`, piyano için `%69,0`, vokal için `%63,8` ve keman için `%56,0` olduğundan ağırlıksız kayıp ve saf F1 eşik seçimi modelleri sürekli pozitif tahmin üretmeye zorluyor, eşikleri `0,14–0,21` seviyesine düşürerek yüksek yanlış pozitif (FP) üretiyordu.
3. **Zaman ortalaması kaybı:** 498 zaman adımının yalnızca düz ortalamasını (`mean(dim=1)`) almak, kesitin kısa bir bölümünde duyulan enstrümanları bastırıyordu.

**Uygulanan çözümler (`src/trainLstm.py`, `src/evaluateModels.py`):**
- Eğitim kümesinden hesaplanan 64 Mel bandı ortalaması ve standart sapması model içine (`register_buffer`) kaydedilerek eğitim ve çıkarımda ortak `(x - mean) / std` standardizasyonu sağlandı.
- Eğitim kaybında sınıf başına `pos_weight = N_neg / N_pos` (`guitar: 0,453`, `piano: 0,449`, `violin: 0,785`, `voice: 0,566`) ve yumuşak uzlaşma hedefleri (`Y_true`) kullanıldı.
- RNN ve LSTM çift yönlü (bidirectional, 2 katman) yapıya ve **Attention + Mean + Max** birleşik zaman havuzlamasına geçirildi.
- 2D CNN mimarisine **BatchNorm2d**, **Dropout2d**, **SpecAugment** (zaman ve frekans maskeleme) ve **Mean + Max** zaman havuzlaması eklendi.

---

## 3. Eğitim ve doğrulama karşılaştırması (RNN, LSTM, 2D CNN)

Üç model de RTX 3070 Laptop GPU üzerinde aynı 3.604 eğitim ve 863 doğrulama kesitiyle, `batch_size=32`, `hidden=64`, `AdamW (lr=0,001, weight_decay=0,01)`, `CosineAnnealingLR` ve 35 epoch bütçesiyle eğitildi ([doğrulama raporu](modelValidation.md)):

| Model | Koşu | Parametre | En iyi epoch | Eğitim kaybı | Doğrulama kaybı | Doğrulama Macro F1 (@0,5) | Doğrulama Macro F1 (Seçilen eşik) | Doğrulama Özgüllük (TNR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Standart RNN** | `openMicRnn4c` | 75.589 | 26 | 0,2622 | 0,3096 | 0,8747 | 0,8831 | 0,7823 |
| **LSTM** | `openMicLstm4c` | 200.005 | 27 | 0,1784 | 0,3256 | 0,8802 | 0,8858 | 0,7837 |
| **2D CNN** | `openMicCnn4c` | 207.076 | 32 | **0,1524** | **0,2248** | **0,9278** | **0,9301** | **0,8637** |

---

## 4. Resmî OpenMIC test kümesi sonuçları

Doğrulama kümesinde seçilen eşikler ([validationThresholds.json](validationThresholds.json)) sabit tutularak 1.595 resmî test kesitinde değerlendirildi ([ayrıntılı test sonuçları](testResults.md) · [ROC ve karışıklık matrisleri](testFigures.pdf)):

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

`python src/compareRepresentations.py` komutu dört odak sınıfta zaman özeti (mean + std + max) üzerinden L2 lojistik regresyonla ham log-Mel özetini ve önceden eğitilmiş VGGish gömmelerini karşılaştırır ([temsil sonuçları](representationResults.md)):
- **Log-Mel doğrusal özet:** Macro F1 **0,8479** (Gitar 0,9082 · Piyano 0,9091 · Keman 0,7097 · Vokal 0,8647)
- **VGGish doğrusal özet:** Macro F1 **0,9284** (Gitar 0,9608 · Piyano 0,9517 · Keman 0,8532 · Vokal 0,9481)
- Sıfırdan eğitilen **2D CNN (`0,9301` doğrulama Macro F1)**, zaman-frekans örüntülerini doğrudan işleyerek önceden eğitilmiş VGGish özetinin doğrulama başarısını yakalayıp geçmiştir.
