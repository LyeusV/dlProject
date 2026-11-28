# OpenMIC model karşılaştırması

Bu deney, `f93fa54` sürümündeki 20 sınıflı RNN, LSTM ve CNN mimarilerini yeniden eğitir. Web uygulaması aynı sesi hem bu modellere hem ana projenin dört sınıflı modellerine dinletir. `temp/` deneyin kalıcı proje dizinidir. Yeniden eğitilen üç `Best.pt` dosyası bu dizinde sürüm kontrolüne alınır.

## Yerel servis

Proje kökünde PowerShell ile çalıştırın.

```powershell
.\.venv\Scripts\python.exe -B .\temp\src\serveApp.py --no-browser
```

Deney arayüzü [127.0.0.1:8001](http://127.0.0.1:8001/) adresindedir. Ana proje kendi servisini 8000 portunda çalıştırabilir. Deney servisini durdurmak için kendi terminalinde Ctrl+C kullanın.

Ana projenin üç adet `models/openMic*4cBest.pt` dosyası yerelde hazır olmalıdır. Güncel model sınıfları, çıkarım kodu ve `docs/validationThresholds.json` üst projeden okunur. Yeni bir klonda ana projenin ağırlıkları ayrıca temin edilmelidir. Deney servisi yüklenen dosyanın adını ve analiz sonuçlarını `temp/docs/tempUploadHistory.json` içinde tutar. Bu yerel geçmiş ve yeniden eğitime devam etmek için kullanılan `Latest.pt` kayıtları Git dışında kalır.

## Eğitimi tekrarlama

Eğitim, ana projenin `dataset/openmic-2018/` etiketlerini, `dataset/preparedSplits/` listelerini ve `dataset/logMelCache/` özelliklerini okur. Her koşuda 12.006 eğitim ve 2.906 doğrulama kesiti kullanılır. Resmî test bölümü eğitim ve model seçiminden ayrıdır. Önbelleğin dosya ve kaynak imzası çalışma anında kontrol edilir. Eğitim komutları eksik bir önbelleği yeniden üretmez.

Aşağıdaki örneklerde yeni koşu adları kullanılır. Böylece dağıtılan model kayıtları korunur. Komutları sırasıyla çalıştırın.

```powershell
.\.venv\Scripts\python.exe -B .\temp\src\trainRnn.py --run repeatRnn01 --epochs 100 --patience 10 --train-limit 0 --validation-limit 0
.\.venv\Scripts\python.exe -B .\temp\src\trainLstm.py --run repeatLstm01 --epochs 100 --patience 10 --train-limit 0 --validation-limit 0
.\.venv\Scripts\python.exe -B .\temp\src\trainCnn.py --run repeatCnn01 --epochs 100 --patience 10 --train-limit 0 --validation-limit 0
```

## Sonuçları yorumlama

Eski model 20 kaynağı 0,5 eşikle değerlendirir. Güncel modelin dört kaynağı için ayrı doğrulama eşikleri vardır. Bu nedenle web ekranındaki karar farkı hem skordan hem eşikten kaynaklanabilir. Aynı dört hedefte modelleri karşılaştırmak için doğrulama raporunda her iki model ailesine de 0,5 eşik uygulanır. Yalnızca bilinen kesit-sınıf çiftleri puanlanır. [Yeniden eğitim ve doğrulama sonuçları](docs/validationResults.md)
