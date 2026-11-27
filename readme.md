# Müzik kesitlerinde enstrüman ve vokal tanıma

Derin Öğrenmeye Giriş ders projesi. Amaç, 10 saniyelik bir müzik kesitinde duyulan enstrümanları ve vokali tahmin etmek. Bir kesitte birden fazla sınıf bulunabilir. OpenMIC-2018 her kesitte yalnızca bazı sınıfları etiketlediği için kayıp ve doğrulama metrikleri sadece bilinen cevapları kullanır.

Çalışan model bir LSTM’dir. Her zaman adımında 64 Mel bandını okur ve kesitin tamamı için 20 skor üretir. Standart RNN aynı eğitim ve doğrulama döngüsünü kullanır. Model ve eşik seçimi boyunca resmî test kümesi ayrılmıştır.

## Ortam ve veri hazırlığı

Aşağıdaki komutları proje kökünde PowerShell ile çalıştır. Mevcut kurulum Python 3.12, NumPy, SciPy, SoundFile ve CUDA destekli PyTorch kullanır. Örnek spektrogram raporu için Matplotlib gerekir. OpenMIC arşivinin açılmış içeriği `dataset/openmic-2018/` altında bulunmalıdır. Veri kaynağı ve denetimler [veri raporunda](docs/datasetAudit.md) yer alır.

```powershell
.\.venv\Scripts\python.exe .\src\prepareSplits.py
.\.venv\Scripts\python.exe .\src\prepareFeatures.py
```

İlk komut eğitim ve doğrulama listelerini oluşturur. İkincisi 12.006 eğitim ve 2.906 doğrulama kesitini mono, 22.050 Hz sese dönüştürüp 498 × 64 log-Mel tablolarını `dataset/logMelCache/` içine yazar. İlk hazırlık bu bilgisayarda yaklaşık 6 dakika ve 1,90 GB disk alanı aldı. Aynı komut tekrar çalıştığında geçerli tabloları kullanır. LSTM, standart RNN ve farklı öğrenme hızı denemeleri aynı tabloları paylaşabilir.

## Eğitim komutları

**Yeni bir kısa deneme** için aşağıdaki komut 512 eğitim ve 256 doğrulama kesitinde en fazla üç epoch çalıştırır. Her yeni deney için kullanılmamış bir koşu adı seç.

```powershell
.\.venv\Scripts\python.exe .\src\trainLstm.py --run openMicLstmPilot02 --epochs 3
```

**Yeni bir tam veri koşusu** için her iki kesit sınırını da sıfır ver. Bu örnek yeni ağırlıklarla başlar.

```powershell
.\.venv\Scripts\python.exe .\src\trainLstm.py --run openMicLstmFull02 --train-limit 0 --validation-limit 0 --epochs 1
```

**Mevcut koşuya devam etmek** için aynı koşu adını, veri sınırlarını ve deney ayarlarını koru. Aşağıdaki örnek, iki epoch tamamlamış `openMicLstmFull01` koşusunu üçüncü epoch’a götürür. `--epochs` toplam hedeftir. Epoch ortasında kesilirse son tamamlanan epoch’un kaydından devam edilir.

```powershell
.\.venv\Scripts\python.exe .\src\trainLstm.py --run openMicLstmFull01 --train-limit 0 --validation-limit 0 --resume --epochs 3
```

Varsayılan batch boyutu 16, gizli durum boyutu 64, Adam öğrenme hızı 0,001 ve erken durdurma sabrı 2 epoch’tur. Doğrulama macro F1 skoru iki epoch boyunca iyileşmezse eğitim durur. Hiperparametre karşılaştırması yaparken her değişiklik için yeni bir koşu adı kullan. Seçeneklerin tamamını görmek için:

```powershell
.\.venv\Scripts\python.exe .\src\trainLstm.py --help
```

## Çıktıları okuma

| Çıktı | Anlamı |
|---|---|
| `models/<koşuAdı>Latest.pt` | Son tamamlanan epoch. Devam ederken model, optimizer ve deney geçmişi buradan yüklenir. |
| `models/<koşuAdı>Best.pt` | Doğrulama macro F1 skorunun en yüksek olduğu epoch. |
| Terminaldeki süreler | Başlangıçta tablo kontrolü ve etiket yükleme, her epoch sonunda eğitim ve doğrulama süreleri gösterilir. |
| Doğrulama macro F1 | Sınıf başına F1 skorlarının ortalaması. Mevcut eğitim kodu doğrulamada en az bir bilinen pozitif örneği olan sınıfları kullanır. |

Deney sonuçları ve hız ölçümleri [geliştirme planında](docs/plans.md), ses dönüşümünün görsel örneği [özellik denetiminde](docs/featureAudit.md), ders teslimlerinin kapsamı [yönergede](docs/courseRequirements.md) bulunur.

## Standart RNN karşılaştırması

Tek katmanlı tanh RNN, LSTM referansıyla aynı gizli boyutu (64), zaman ortalamasını, batch boyutunu (16), Adam öğrenme hızını (0,001) ve tohumu (42) kullanır. Hazır log-Mel tablolarıyla ilk tam koşuyu başlatmak için:

```powershell
.\.venv\Scripts\python.exe .\src\trainRnn.py --run openMicRnnFull01 --train-limit 0 --validation-limit 0 --epochs 100 --patience 10
```

Kesintiden sonra son tamamlanan epoch kaydını yüklemek için:

```powershell
.\.venv\Scripts\python.exe .\src\trainRnn.py --run openMicRnnFull01 --train-limit 0 --validation-limit 0 --epochs 100 --patience 10 --resume
```

En yüksek doğrulama macro F1 skorunu ve o epoch’u LSTM referansıyla karşılaştıracağız (47. epoch, 0,6409). RNN ağırlıkları models/openMicRnnFull01Best.pt ve models/openMicRnnFull01Latest.pt dosyalarına yazılır.

## 2D CNN karşılaştırması

CNN aynı 498 × 64 log-Mel tablosunda zaman ve frekans komşuluklarını birlikte işler. İlk tam veri koşusu:

```powershell
.\.venv\Scripts\python.exe .\src\trainCnn.py --run openMicCnnFull01 --train-limit 0 --validation-limit 0 --epochs 100 --patience 10
```

Kesintiden sonra aynı komuta `--resume` eklenir. Modelleri aynı 0,5 eşiğinde en yüksek doğrulama macro F1 ile karşılaştırıyoruz.
