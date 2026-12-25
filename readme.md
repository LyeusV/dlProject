# Müzik kesitlerinde enstrüman ve vokal tanıma

Derin Öğrenmeye Giriş ders projesi. Amaç, bir müzik kaydında **gitar (`guitar`), piyano (`piano`), keman (`violin`) ve vokal (`voice`)** varlığını ve tahmin olasılıklarını çok etiketli (multi-label) olarak tespit etmektir. Bir kesitte birden fazla kaynak aynı anda bulunabilir. OpenMIC-2018 her kesitte yalnızca bazı sınıfları etiketlediği için eğitim kaybı ve değerlendirme metrikleri sadece bilinen etiketleri (`Y_mask`) kullanır.

Ders teslimi iki deneyi kapsar. **20 sınıflı ana deneyde** her mimari 12.006 farklı kesitle eğitildi ve dersin 10.000 örnek eşiği eğitim kümesinde aşıldı. **Dört sınıflı odak deneyde** 3.604 eğitim, 863 doğrulama ve 1.595 test kesiti kullanıldı. Demodaki modeller bu ikinci deneyden gelir. CNN’in %88,47 test accuracy’si bu dört hedefin bilinen etiketleri üzerinden hesaplandı. [İki deneyin karşılaştırması ve veri kapsamı](docs/project/plans.md#deneylerin-kapsamı)

Odak deneyde ortak 498 × 64 log-Mel temsili üzerinde sıfırdan eğitilen üç mimari karşılaştırılır:
- **Standart RNN (`InstrumentRnn`):** Çift yönlü 2 katmanlı tanh RNN + Attention/Mean/Max zaman havuzlaması.
- **LSTM (`InstrumentLstm`):** Çift yönlü 2 katmanlı LSTM + Attention/Mean/Max zaman havuzlaması.
- **2D CNN (`InstrumentCnn`):** BatchNorm ve Dropout destekli 6 evrişim katmanlı 2D CNN + Mean/Max zaman havuzlaması.

Her üç model de eğitim kümesinden hesaplanan Mel bandı standardizasyonunu `(x - mean) / std`, OpenMIC pozitif seçim yanlılığını dengeleyen `pos_weight = N_neg / N_pos` ağırlıklı kaybını ve SpecAugment zaman/frekans maskelemesini ortak kullanır.

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `src/data/` | Veri bölümleri, ortak ses dönüşümü ve log-Mel önbelleği. |
| `src/model/` | Eğitim (`train/`), doğrulama (`validation/`), test (`test/`) ve ortak çıkarım kodu. |
| `src/report/` | Proje raporunu üretir: önce `python -m src.report.drawFigures`, sonra `python -m src.report.buildReport` (Windows ve Word gerekir, `--pdf` PDF de üretir). |
| `web/` | HTML arayüzü, yerel sunucu ve HTML üreticisi. |
| `docs/` | Proje belgeleri (`project/`), veri (`data/`), model sonuçları (`model/`), yan deneyler (`experiments/`) sunumlar (`presentations/`) ve proje raporu (`reports/`). |

## Sıfırdan kurulum

Gerekenler: Git, [Python 3.12](https://www.python.org/downloads/) ve eğitim için tercihen NVIDIA GPU. Veri arşivi yaklaşık 2,6 GB, log-Mel önbelleği yaklaşık 1,8 GB yer tutar. Açılmış sesler ve sanal ortam için de ayrıca birkaç GB boş alan bırak.

### 1. Projeyi indir ve sanal ortamı kur

```powershell
git clone https://github.com/LyeusV/dlProject.git
cd dlProject
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

[requirements.txt](requirements.txt) CUDA 12.8 destekli PyTorch kurar. NVIDIA GPU yoksa yukarıdaki son komut yerine CPU sürümünü kur (eğitim çok daha yavaş olur):

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install numpy==2.5.4 scipy==1.18.1 soundfile==0.14.0 matplotlib==3.11.2 python-pptx==1.0.2
```

### 2. Veri setini indir

`dataset/` klasörü repoya dahil değildir. Kullanılan veri seti [OpenMIC-2018 v1.0.0](https://zenodo.org/records/1432913) (CC BY 4.0).

```powershell
New-Item -ItemType Directory -Force dataset
curl.exe -L -o dataset\openMicArchive.tgz https://zenodo.org/records/1432913/files/openmic-2018-v1.0.0.tgz
(Get-FileHash dataset\openMicArchive.tgz -Algorithm MD5).Hash   # E4CCF187E2BB5AB2E115416E8AAFE7F4
tar -xzf dataset\openMicArchive.tgz -C dataset
```

Sonuçta `dataset/openmic-2018/` altında `audio/`, `partitions/`, `openmic-2018.npz` ve `class-map.json` bulunmalıdır.

Eğitilmiş modeller (`models/`) repoda hazırdır. Kendi ses dosyanla tahmin almak için veri seti ve yeniden eğitim gerekmez; doğrudan [web arayüzü](#web-arayüzü-ve-ses-kaydı-yükleme-webindexhtml--serveapppy) bölümüne geçebilirsin.

## Veri hazırlığı

Veri bölümlerini ve log-Mel önbelleğini üretmek için aşağıdaki komutları proje kökünde sırayla çalıştır. Eğitim, eşik seçimi ve temsil karşılaştırması bu adımlara bağlıdır ([veri raporu](docs/data/openMicDataset.md#openmic-veri-denetimi) · [ses bütünlüğü](docs/data/openMicDataset.md#ses-bütünlüğü)).

```powershell
.\.venv\Scripts\python.exe -m src.data.prepareSplits
.\.venv\Scripts\python.exe -m src.data.prepareFeatures
.\.venv\Scripts\python.exe -m src.data.inspectFeatures
```

1. `prepareSplits.py` sanatçı ayrıklığını koruyarak eğitim (12.006 kesit) ve doğrulama (2.906 kesit) listelerini üretir.
2. `prepareFeatures.py` eğitim ve doğrulama kesitlerini mono, 22.050 Hz sese dönüştürüp 498 × 64 log-Mel tablolarını `dataset/logMelCache/` içine yazar.
3. `inspectFeatures.py` dört odak sınıfın (`guitar`, `piano`, `violin`, `voice`) bölüm dağılımlarını ve örnek spektrogramını [özellik raporuna](docs/data/openMicDataset.md#odak-sınıfların-etiketleri-ve-ses-dönüşümü) kaydeder.

## Eğitim komutları

Dört odak sınıfından en az birinin etiketi bilinen 3.604 eğitim ve 863 doğrulama kesiti üzerinde üç modeli sıfırdan eğitmek için:

```powershell
.\.venv\Scripts\python.exe -m src.model.train.trainRnn --run openMicRnn4c --epochs 35 --patience 10
.\.venv\Scripts\python.exe -m src.model.train.trainLstm --run openMicLstm4c --epochs 35 --patience 10
.\.venv\Scripts\python.exe -m src.model.train.trainCnn --run openMicCnn4c --epochs 35 --patience 10
```

Yukarıdaki koşu adları teslimdeki Best ağırlıklarıyla ayrılmıştır. Bu ağırlıklar yerinde dururken yeni bir eğitim için farklı bir `--run` adı kullan. `--resume` seçeneği yeni koşunun `Latest.pt` kaydı varsa kullanılabilir. Teslimdeki üç model için yalnızca Best kayıtları saklanır. Tüm parametreleri görmek için:

```powershell
.\.venv\Scripts\python.exe -m src.model.train.trainLstm --help
```

| Çıktı | Anlamı |
|---|---|
| `models/<koşuAdı>Latest.pt` | Son tamamlanan epoch (model, optimizer, normalizasyon istatistikleri ve geçmiş). |
| `models/<koşuAdı>Best.pt` | Doğrulama macro F1 skorunun en yüksek olduğu epoch. |

## Eşik seçimi ve resmî test değerlendirmesi

```powershell
.\.venv\Scripts\python.exe -m src.model.validation.selectThresholds
.\.venv\Scripts\python.exe -m src.model.test.evaluateTest
```

- `selectThresholds` üç modelin en iyi ağırlıklarını doğrulama kümesinde çalıştırır, her sınıf için F1 ve özgüllük dengesini gözeten karar eşiğini seçer ve [eşik kaydını](docs/model/validationThresholds.json) ve [doğrulama raporunu](docs/model/modelValidation.md) üretir.
- `evaluateTest` sabit eşiklerle resmî OpenMIC test kümesini (1.595 kesit, 1.856 bilinen hedef etiket) değerlendirir ve [test sonuçlarını](docs/model/testResults.md) ve [ROC eğrileri ile karışıklık matrislerini](docs/model/testFigures.pdf) üretir.

### Resmî test özet sonuçları (1. Aşama 20 Sınıf vs. 2. Aşama 4 Odak Sınıf)

Dersin $\ge 10.000$ veri şartını sağlayan 19.997 kesitlik 20 sınıflı ilk aşama sonuçları ve kök neden analizi [1. aşama temel deney raporunda](docs/model/baseline20Classes.md), 4 odak sınıf için normalize edilmiş 2. aşama sonuçları ise [resmî test raporunda](docs/model/testResults.md) yer alır:

| Model | 1. Aşama (20 Sınıf) Test Macro F1 | 2. Aşama (4 Odak Sınıf) Test Macro F1 | Micro F1 | mAP | Ortalama AUC | Accuracy | Ortalama Özgüllük (TNR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RNN** (`openMicRnn4c`) | 0.6735 | 0.8706 | 0.8729 | 0.9306 | 0.8987 | 0.8362 | 0.7766 |
| **LSTM** (`openMicLstm4c`) | 0.6796 | 0.8772 | 0.8807 | 0.9278 | 0.9004 | 0.8427 | 0.7520 |
| **2D CNN** (`openMicCnn4c`) | 0.7060 | **0.9133** | **0.9108** | **0.9671** | **0.9489** | **0.8847** | **0.8372** |

Ayrıca sabit log-Mel özetleri ile önceden eğitilmiş VGGish gömmelerinin dört hedef sınıf üzerindeki doğrusal karşılaştırması için:

```powershell
.\.venv\Scripts\python.exe -m src.model.validation.compareRepresentations
```

Sonuçlar [temsil karşılaştırma raporuna](docs/experiments/representationResults.md) yazılır.

## Web arayüzü ve ses kaydı yükleme (`web/index.html` & `serveApp.py`)

Arayüz tek bir HTML/JS sayfası ve Python'ın yerleşik `http.server` modülünü kullanan yerel tahmin sunucusuyla çalışır. [HTML arayüzü](web/index.html) · [Tahmin sunucusu](web/serveApp.py)

1. **Tek tıkla statik mod:** `web/index.html` dosyasına doğrudan çift tıklayarak tarayıcıda açabilir, resmî OpenMIC test kümesinden seçilmiş 8 gerçek kesiti dinleyip **2D CNN, BiLSTM, BiRNN ve VGGish** tahminlerini karşılaştırabilirsin.
2. **Canlı dosya yükleme modu (MP3 / WAV / OGG / FLAC):** Kendi ses dosyalarını sürükle-bırak ile yükleyip üç modelle aynı anda analiz etmek için:

```powershell
.\.venv\Scripts\python.exe -m web.serveApp
```

Bu komut `http://127.0.0.1:8000` adresinde sunucuyu başlatır ve tarayıcıyı otomatik açar. Ayrıca komut satırından tekil ses analizi için:

```powershell
.\.venv\Scripts\python.exe -m src.model.predictAudio dataset\openmic-2018\audio\001\001383_134400.ogg --model CNN
```
