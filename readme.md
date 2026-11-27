# Müzik kesitlerinde enstrüman ve vokal tanıma

Derin Öğrenmeye Giriş ders projesi. Amaç, bir müzik kaydında **gitar (`guitar`), piyano (`piano`), keman (`violin`) ve vokal (`voice`)** varlığını ve tahmin olasılıklarını çok etiketli (multi-label) olarak tespit etmektir. Bir kesitte birden fazla kaynak aynı anda bulunabilir. OpenMIC-2018 her kesitte yalnızca bazı sınıfları etiketlediği için eğitim kaybı ve değerlendirme metrikleri sadece bilinen etiketleri (`Y_mask`) kullanır.

Projede ortak 498 × 64 log-Mel temsili üzerinde sıfırdan eğitilen üç mimari karşılaştırılır:
- **Standart RNN (`InstrumentRnn`):** Çift yönlü 2 katmanlı tanh RNN + Attention/Mean/Max zaman havuzlaması.
- **LSTM (`InstrumentLstm`):** Çift yönlü 2 katmanlı LSTM + Attention/Mean/Max zaman havuzlaması.
- **2D CNN (`InstrumentCnn`):** BatchNorm ve Dropout destekli 6 evrişim katmanlı 2D CNN + Mean/Max zaman havuzlaması.

Her üç model de eğitim kümesinden hesaplanan Mel bandı standardizasyonunu `(x - mean) / std`, OpenMIC pozitif seçim yanlılığını dengeleyen `pos_weight = N_neg / N_pos` ağırlıklı kaybını ve SpecAugment zaman/frekans maskelemesini ortak kullanır.

## Ortam ve veri hazırlığı

Aşağıdaki komutları proje kökünde PowerShell ile çalıştır. Kurulum Python 3.12, NumPy, SciPy, SoundFile, Matplotlib ve CUDA destekli PyTorch kullanır. OpenMIC arşivinin açılmış içeriği `dataset/openmic-2018/` altında bulunmalıdır ([veri raporu](docs/datasetAudit.md) · [ses bütünlüğü](docs/audioIntegrity.md)).

```powershell
.\.venv\Scripts\python.exe .\src\prepareSplits.py
.\.venv\Scripts\python.exe .\src\prepareFeatures.py
.\.venv\Scripts\python.exe .\src\inspectFeatures.py
```

1. `prepareSplits.py` sanatçı ayrıklığını koruyarak eğitim (12.006 kesit) ve doğrulama (2.906 kesit) listelerini üretir.
2. `prepareFeatures.py` eğitim ve doğrulama kesitlerini mono, 22.050 Hz sese dönüştürüp 498 × 64 log-Mel tablolarını `dataset/logMelCache/` içine yazar.
3. `inspectFeatures.py` dört odak sınıfın (`guitar`, `piano`, `violin`, `voice`) bölüm dağılımlarını ve örnek spektrogramını [özellik raporuna](docs/featureAudit.md) kaydeder.

## Eğitim komutları

Dört odak sınıfından en az birinin etiketi bilinen 3.604 eğitim ve 863 doğrulama kesiti üzerinde üç modeli sıfırdan eğitmek için:

```powershell
.\.venv\Scripts\python.exe .\src\trainRnn.py --run openMicRnn4c --epochs 35 --patience 10
.\.venv\Scripts\python.exe .\src\trainLstm.py --run openMicLstm4c --epochs 35 --patience 10
.\.venv\Scripts\python.exe .\src\trainCnn.py --run openMicCnn4c --epochs 35 --patience 10
```

Kesintiden sonra aynı koşuya kaldığı epoch'tan devam etmek için komuta `--resume` eklenir. Tüm parametreleri görmek için:

```powershell
.\.venv\Scripts\python.exe .\src\trainLstm.py --help
```

| Çıktı | Anlamı |
|---|---|
| `models/<koşuAdı>Latest.pt` | Son tamamlanan epoch (model, optimizer, normalizasyon istatistikleri ve geçmiş). |
| `models/<koşuAdı>Best.pt` | Doğrulama macro F1 skorunun en yüksek olduğu epoch. |

## Eşik seçimi ve resmî test değerlendirmesi

```powershell
.\.venv\Scripts\python.exe .\src\evaluateModels.py select
.\.venv\Scripts\python.exe .\src\evaluateModels.py test
```

- `select` komutu üç modelin en iyi ağırlıklarını doğrulama kümesinde çalıştırır, her sınıf için F1 ve özgüllük (Specificity) dengesini en yükseğe çıkaran karar eşiğini seçer, [validationThresholds.json](docs/validationThresholds.json) ve [doğrulama karşılaştırma raporunu](docs/modelValidation.md) üretir.
- `test` komutu seçilen eşikleri dondurarak resmî OpenMIC test kümesinde (1.595 kesit, 1.856 bilinen hedef etiket) değerlendirir; [resmî test sonuçlarını](docs/testResults.md) ve sınıf bazında ROC eğrileri ile 2 × 2 karışıklık matrislerini içeren [testFigures.pdf](docs/testFigures.pdf) dosyasını oluşturur.

### Resmî test özet sonuçları

| Model | Macro F1 | Micro F1 | mAP | Ortalama AUC | Accuracy | Ortalama Özgüllük (TNR) |
|---|---:|---:|---:|---:|---:|---:|
| **RNN** (`openMicRnn4c`) | 0.8706 | 0.8729 | 0.9306 | 0.8987 | 0.8362 | 0.7766 |
| **LSTM** (`openMicLstm4c`) | 0.8772 | 0.8807 | 0.9278 | 0.9004 | 0.8427 | 0.7520 |
| **2D CNN** (`openMicCnn4c`) | **0.9133** | **0.9108** | **0.9671** | **0.9489** | **0.8847** | **0.8372** |

Ayrıca sabit log-Mel özetleri ile önceden eğitilmiş VGGish gömmelerinin dört hedef sınıf üzerindeki doğrusal karşılaştırması için:

```powershell
.\.venv\Scripts\python.exe .\src\compareRepresentations.py
```

Sonuçlar [temsil karşılaştırma raporuna](docs/representationResults.md) yazılır.

## Tekil ses kaydı / şarkı tahmini (`predictAudio.py`)

Herhangi bir MP3, WAV veya OGG kaydını 10 saniyelik pencerelere bölerek dört hedef sınıf için olasılık ve var/yok tahmini almak için:

```powershell
.\.venv\Scripts\python.exe .\src\predictAudio.py dataset\openmic-2018\audio\001\001383_134400.ogg --model CNN
```
