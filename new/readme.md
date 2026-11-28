# OpenMIC 20 ve 4 sınıflı deneyler

CNN, çift yönlü LSTM ve çift yönlü RNN mimarileri önce 20 sınıfla, ardından gitar, piyano, keman ve vokal olmak üzere dört sınıfla sıfırdan eğitilir. OpenMIC uzlaşma skoru bilinen bir etikette 0,5 veya üzerindeyse hedef 1 olur. Açıkça yok denen ve etiketi bilinmeyen enstrümanlar eğitimde 0 olur. Her kesitte seçilen hedeflerin tamamı kayba katılır. İki koşu aynı ses kesitlerini kullanır. Dört hedefin de sıfır olduğu kesitler dört sınıflı eğitime dahildir.

Eğitimde 12.006 kesit ve 4.094 sanatçı, doğrulamada 2.906 kesit ve 1.024 sanatçı, resmî testte 5.085 kesit ve 1.709 sanatçı vardır. Bölümler arasında sanatçı çakışması yoktur. OpenMIC-2018 v1.0.0 sesleri ve bölüm listeleri kökteki `dataset/` dizininden okunur. Eğitimde ve çıkarımda ses 22.050 Hz mono ve 498 × 64 log-Mel temsiline dönüştürülür.

## Yerel demo

Proje kökünden PowerShell ile başlat.

```powershell
.\.venv\Scripts\python.exe .\new\src\serveApp.py
```

Tarayıcıda [127.0.0.1:8002](http://127.0.0.1:8002/) adresini aç. MP3, WAV, OGG veya FLAC yüklediğinde iki deney de aynı kaydı analiz eder. İlk tabloda gitar, piyano, keman ve vokal sonuçlarını yan yana görebilirsin. **Deney** menüsü kayıt özetini ve zaman çizelgesini 4 odak ya da 20 sınıfa geçirir. “Diğer 16 enstrüman” bölümü 20 sınıflı deneyde açılır. Zaman çizelgesinden bir pencere seçebilir, başlangıç ve bitişi elle girebilir veya tüm kaydı çalabilirsin. Özet skoru 10 saniyelik pencerelerin sınıf başına 75. yüzdeliğidir. Pencere adımı 5 saniyedir.

Her başarılı yükleme `new/docs/uploadHistory.json` dosyasına zaman damgası, dosya adı, süre, model kararları ve pencere sonuçlarıyla kaydedilir. Web'den yapılan yüklemede iki deney tek geçmiş girdisinde yer alır. Dosya yerel kalır ve Git tarafından izlenmez. Ses dosyası geçmişe yazılmaz.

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

Yalnızca dört odak sınıfı eğitmek ve değerlendirmek için ilgili komutlara `--width 4` ekle. Bu seçenek `openMic*4c` checkpoint’lerini ve `docs/focus4/` raporlarını kullanır. Doğrulama ve test, aynı dört etikette 20 sınıflı koşuyu ve ana projenin maskeli dört sınıflı koşusunu da ölçer.

[Dört sınıflı etiketler](docs/focus4/labelCounts.md) · [Eğitim](docs/focus4/trainingResults.md) · [Doğrulama](docs/focus4/validationResults.md) · [Resmî test](docs/focus4/testResults.md) · [Test grafikleri](docs/focus4/testFigures.pdf)

[Etiket sayıları](docs/labelCounts.txt) · [Eğitim](docs/trainingResults.md) · [Doğrulama](docs/validationResults.md) · [Resmî test](docs/testResults.md) · [Test grafikleri](docs/testFigures.pdf)

## 20 sınıflı koşunun sonucu

CNN yeni modellerin en yüksek test macro F1 skoruna ulaştı. Yirmi sınıfta skor bilinmeyenler sıfır sayıldığında 0,5472, özgün bilinen etiketlerde 0,7318 oldu. Bilinen dört odak sınıfta önceki CNN'in 0,9133 skoru yeni CNN'de 0,8714'e düştü. Piyano var ve gitar yok diye etiketli 18 test kesitinde iki CNN de yanlış gitar uyarısı üretmedi. Gitar var ve piyano yok diye etiketli 24 kesitte yeni CNN sekiz gitarı, önceki CNN bir gitarı kaçırdı. Eğitim kapsamı ve çıktı sayısı da değiştiği için farkın ne kadarının etiket varsayımından kaynaklandığı bu karşılaştırmayla ölçülemiyor. [Test sonuçları](docs/testResults.md)

## Dört sınıflı koşunun sonucu

Aynı kesitlerde yalnızca dört hedefle eğitilen CNN, bilinmeyenlerin sıfır sayıldığı testte macro F1'i 0,6747'den 0,6816'ya çıkardı. Özgün bilinen dört etikette 0,8714'ten 0,8548'e düştü. Aynı ölçümde LSTM 0,7584'ten 0,7151'e düştü, RNN 0,7580'den 0,7918'e çıktı. Üç mimaride de en yüksek skor önceki maskeli dört sınıflı modelde kaldı. Piyano var ve gitar yok diye etiketli 18 kesitte üç yeni modelin de yanlış gitar uyarısı sıfırdı. Gitarlı ve piyanosuz 24 kesitte CNN sekiz, LSTM 16, RNN beş gitarı kaçırdı. [Dört sınıflı test sonuçları](docs/focus4/testResults.md)
