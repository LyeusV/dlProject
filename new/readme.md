# OpenMIC 20 sınıflı deney

Bu deney güncel CNN, çift yönlü LSTM ve çift yönlü RNN mimarilerini 20 çıkışla sıfırdan eğitir. OpenMIC uzlaşma skoru bilinen bir etikette 0,5 veya üzerindeyse hedef 1 olur. Açıkça yok denen ve etiketi bilinmeyen enstrümanlar eğitimde 0 olur. Her kesitte 20 hedefin tamamı kayba katılır.

Eğitimde 12.006 kesit ve 4.094 sanatçı, doğrulamada 2.906 kesit ve 1.024 sanatçı, resmî testte 5.085 kesit ve 1.709 sanatçı vardır. Bölümler arasında sanatçı çakışması yoktur. OpenMIC-2018 v1.0.0 sesleri ve bölüm listeleri kökteki `dataset/` dizininden okunur. Eğitimde ve çıkarımda ses 22.050 Hz mono ve 498 × 64 log-Mel temsiline dönüştürülür.

## Yerel demo

Proje kökünden PowerShell ile başlat.

```powershell
.\.venv\Scripts\python.exe .\new\src\serveApp.py
```

Tarayıcıda [127.0.0.1:8002](http://127.0.0.1:8002/) adresini aç. MP3, WAV, OGG veya FLAC yükle. Gitar, piyano, keman ve vokal özetin üstünde görünür. Kalan sınıflar “Diğer 16 enstrüman” bölümündedir. Zaman çizelgesinden bir pencere seçebilir, başlangıç ve bitişi elle girebilir veya tüm kaydı çalabilirsin. Özet skoru 10 saniyelik pencerelerin sınıf başına 75. yüzdeliğidir. Pencere adımı 5 saniyedir. Bu özet eğitim ve testteki 10 saniyelik kesit ölçümlerinden farklı bir düzeyde kullanılır.

## Deneyi tekrar üret

Aşağıdaki komutlar varsayılan deney dosyalarını kullanır. Yarım kalmış bir koşunun Latest checkpoint’i varsa aynı komuta `--resume` eklenebilir. Ayrı bir deneme için yeni bir `--run` adı kullan. Kilitli doğrulama ve test komutları varsayılan üç Best checkpoint’i kullanır.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe .\new\src\experimentData.py
.\.venv\Scripts\python.exe .\new\src\trainModels.py CNN
.\.venv\Scripts\python.exe .\new\src\trainModels.py LSTM
.\.venv\Scripts\python.exe .\new\src\trainModels.py RNN
.\.venv\Scripts\python.exe .\new\src\reportTraining.py
.\.venv\Scripts\python.exe .\new\src\evaluateModels.py validation
.\.venv\Scripts\python.exe .\new\src\evaluateModels.py test
```

Eğitim tohum 42, batch 32, AdamW ve 100 epoch üst sınırıyla çalışır. Doğrulama macro F1 skoru 10 epoch iyileşmezse koşu durur. Doğrulama, sınıf eşiklerini ve Best checkpoint kimliklerini birlikte kaydeder. Aday eşikler 0,35–0,75 aralığındadır. Seçim puanında pozitif F1'in ağırlığı %65, recall ve özgüllük ortalamasının ağırlığı %35'tir. Eşit puanda daha yüksek eşik seçilir. Test bu kilidi kullanır.

Deney ortamı RTX 3070 Laptop 8 GB, Python 3.12.10, PyTorch 2.11.0+cu128, NumPy 2.5.4, SciPy 1.18.1 ve SoundFile 0.14.0. Mimari ve ön işleme için ana projenin `799e0c4` sürümü kullanıldı. [OpenMIC-2018 v1.0.0 kaynak arşivi](https://zenodo.org/records/1432913)

[Etiket sayıları](docs/labelCounts.txt) · [Eğitim](docs/trainingResults.md) · [Doğrulama](docs/validationResults.md) · [Resmî test](docs/testResults.md) · [Test grafikleri](docs/testFigures.pdf)

## Sonuç

CNN yeni modellerin en yüksek test macro F1 skoruna ulaştı. Yirmi sınıfta skor bilinmeyenler sıfır sayıldığında 0,5472, özgün bilinen etiketlerde 0,7318 oldu. Bilinen dört odak sınıfta önceki CNN'in 0,9133 skoru yeni CNN'de 0,8714'e düştü. Piyano var ve gitar yok diye etiketli 18 test kesitinde iki CNN de yanlış gitar uyarısı üretmedi. Gitar var ve piyano yok diye etiketli 24 kesitte yeni CNN sekiz gitarı, önceki CNN bir gitarı kaçırdı. Eğitim kapsamı ve çıktı sayısı da değiştiği için farkın ne kadarının etiket varsayımından kaynaklandığı bu karşılaştırmayla ölçülemiyor. [Test sonuçları](docs/testResults.md)
