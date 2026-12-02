# Proje Hafıza ve Tam Referans Belgesi (`memory.md`)

> **Bu belgenin amacı:** Bu dosyayı okuyan yapay zeka asistanı (ChatGPT / Claude / Gemini Web vb.), **Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı ve Vokal Tespiti** ders projesinin tüm geçmişini, veri seti sayılarını, ön işleme adımlarını, yapılan 4 farklı eğitim deneyini, katman/nöron mimarilerini, metriklerini, gerçek şarkı testlerini ve kullanılan kavramları (VGGish, Log-Mel, Masked Loss, Threshold, ROC-AUC, MSE, MAE vb.) eksiksiz bilir. Kullanıcı proje veya sunum hakkında herhangi bir soru sorduğunda bu belgedeki gerçek ölçüm sayılarına dayanarak net, anlaşılır ve sunumda savunulabilir cevaplar verir.

---

## 1. Projenin Kimliği ve Özeti

- **Ders:** Derin Öğrenmeye Giriş
- **Proje Konusu:** Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı Tespiti ve Sınıflandırılması (*Deep Learning Based Multi-Label Musical Instrument Recognition*)
- **Problem Türü:** Çok Etiketli Sınıflandırma (*Multi-Label Classification*). Bir müzik kaydında aynı anda birden fazla enstrüman ve vokal çalabilir (ör. hem Gitar hem Vokal aynı anda `VAR` olabilir). Bu nedenle sınıflar birbirini dışlamaz; çıkış katmanında `Softmax` yerine her sınıf için bağımsız **`Sigmoid`** aktivasyonu ve **`BCEWithLogitsLoss`** (İkili Çapraz Entropi) kullanılır.
- **Hedef (Odak) Sınıflar (4 Ana Kaynak):**
  1. **Gitar (`guitar`)** — Mızrap veya parmak vuruşlu telli çalgı (keskin dikey transient atak + hızlı sönümlenen harmonikler).
  2. **Piyano (`piano`)** — Çekiç vuruşlu tuşlu/telli çalgı (geniş frekans bandında eşzamanlı dikey akor başlangıcı + temiz harmonik uzama).
  3. **Keman (`violin`)** — Yaylı çalgı (kesintisiz/sürekli yay çekişi, zengin üst harmonikler ve 5–7 Hz vibrato).
  4. **Vokal (`voice`)** — İnsan sesi (300 Hz – 3.5 kHz arası dinamik ünlü harf formant geçişleri ve perde kaymaları).
- **Karşılaştırılan 3 Derin Öğrenme Mimarisi:**
  - **2D CNN** (*2 Boyutlu Evrişimli Sinir Ağı* — Başlangıçta ana model olarak planlanan ve deneylerde **en başarılı/optimize** çıkan model).
  - **LSTM** (*Long Short-Term Memory* — Uzun kısa süreli hafıza hücresi kullanan zamansal model).
  - **RNN** (*Standart Recurrent Neural Network* — `tanh` aktivasyonlu temel tekrarlayan sinir ağı).
- **Donanım ve Yazılım Ortamı:** Windows 11, Intel i7-12700H, NVIDIA RTX 3070 Laptop GPU (8 GB VRAM), Python 3.12.10, PyTorch 2.11.0+cu128, NumPy 2.5.4, SciPy 1.18.1, SoundFile 0.14.0.

---

## 2. Veri Seti: OpenMIC-2018 ve Kritik Özellikleri

- **Kaynak:** Humphrey, Durand ve McFee (ISMIR 2018) — *OpenMIC-2018 v1.0.0* (Zenodo DOI: `10.5281/zenodo.1432913`).
- **İçerik:** Free Music Archive (FMA) üzerindeki Creative Commons lisanslı gerçek, tam polifonik (rock, klasik, caz, pop, elektronik, halk müziği) şarkılardan alınmış **20.000 adet 10 saniyelik ses kesiti** (`audio/*.ogg`).
- **20 Sınıfın Tamamı:**
  - *4 Odak Sınıfımız:* `guitar` (Gitar), `piano` (Piyano), `violin` (Keman), `voice` (Vokal).
  - *Diğer 16 Sınıf:* `accordion` (Akordeon), `banjo` (Banjo), `bass` (Bas), `cello` (Viyolonsel), `clarinet` (Klarnet), `cymbals` (Zil), `drums` (Davul), `flute` (Flüt), `mallet_percussion` (Tokmaklı Vurmalılar), `mandolin` (Mandolin), `organ` (Org), `saxophone` (Saksafon), `synthesizer` (Sentezleyici), `trombone` (Trombon), `trumpet` (Trompet), `ukulele` (Ukulele).
- **Sanatçı Ayrık Veri Bölümü (`src/data/prepareSplits.py`):**
  - Aynı sanatçının şarkılarının hem eğitim hem doğrulama/test kümesine düşüp modelin sanatçı/albüm prodüksiyonunu ezberlemesini (*data leakage*) önlemek için veri sanatçı kimliklerine (`artist_id`) göre `seed=42` ile ayrılmıştır.
  - Resmî test kümesinde de yer alan sanatçı `15155`'e ait 3 eğitim kesiti deney dışına çıkarılmış, geriye **19.997 geçerli kesit** kalmıştır:

| Bölüm (Split) | Toplam Kesit | Oran | Benzersiz Sanatçı | 4 Odak Sınıfı Bilinen Kesit | 4 Odak Sınıfı Bilinen Etiket Hücresi |
|---|---:|---:|---:|---:|---:|
| **Eğitim (Train)** | 12.006 | %60.03 | 4.094 | 3.604 | 4.116 |
| **Doğrulama (Validation)** | 2.906 | %14.53 | 1.024 | 863 | 994 |
| **Resmî Test (Official Test)** | 5.085 | %25.43 | 1.709 | 1.595 | 1.856 |
| **Hariç Tutulan (Sızıntı Önleme)** | 3 | %0.015 | 1 (`ID: 15155`) | — | — |
| **Toplam** | **20.000** | **%100.0** | **6.828** | **6.062** | **6.966** |

- **4 Odak Sınıfın Bilinen Etiket Dağılımı (Var `≥ 0.5` / Yok `< 0.5`):**

| Sınıf | Train Var (1) | Train Yok (0) | Train Pozitif Oranı | Validation Var / Yok | Test Var / Yok | Toplam Bilinen Kesit |
|---|---:|---:|---:|---:|---:|---:|
| **Gitar (`guitar`)** | 647 | 293 | **%68.8** | 205 / 69 | 286 / 150 | 1.650 |
| **Piyano (`piano`)** | 750 | 337 | **%69.0** | 135 / 83 | 285 / 130 | 1.720 |
| **Keman (`violin`)** | 634 | 498 | **%56.0** | 145 / 124 | 394 / 237 | 2.033 |
| **Vokal (`voice`)** | 611 | 346 | **%63.8** | 153 / 80 | 224 / 150 | 1.564 |
| **Toplam** | **2.642** | **1.474** | **%64.2** | **638 / 356** | **1.189 / 667** | **6.966** |

### OpenMIC-2018'in İki Çok Önemli İstatistiksel Özelliği (Tuzaklar)
1. **%89.7 Eksik Etiket (*Missing Labels* ve `Y_mask`):**
   - 20.000 kesit × 20 sınıf = 400.000 hücrenin yalnızca 41.262'si (%10.32) insan dinleyicilere sorulmuştur. Kalan %89.7'lik kısım **bilinmemektedir (`Y_mask = False`)**.
   - Bir kesitte gitar etiketinin bilinmemesi, o şarkıda gitar olmadığı anlamına **gelmez** (sadece dinleyiciye o kesitte gitar sorulmamıştır). Bu yüzden bilinmeyen etiketler kayıp fonksiyonundan ve metriklerden **maskelenmelidir (`Y_mask`)**.
2. **Pozitif Seçim Yanlılığı (*Positive Selection Bias*):**
   - Veri setinin yazarları dinleyicilere rastgele kesitler dinletmek yerine, bir ön-modelin *"burada bu enstrüman olabilir"* dediği adayları dinletmiştir.
   - Bu yüzden bilinen etiketlerin **%64.2'si (Gitar ve Piyanoda ~%69'u) Pozitiftir (`1`)**.
   - Eğer model ağırlıksız bir kayıp fonksiyonuyla eğitilirse, belirsiz her şarkıya *"~%68 ihtimalle gitar ve piyano vardır"* demeyi öğrenir ve aşırı yanlış alarm (*False Positive*) üretir.

---

## 3. Ortak Ses Ön İşleme ve Log-Mel Spektrogramı (`src/data/audioFeatures.py`)

Eğitim, doğrulama, test ve web arayüzü **birebir aynı** ses dönüşümünü kullanır:
1. **Mono ve Yeniden Örnekleme:** Stereo ses kanallarının ortalaması alınarak mono sinyale indirgenir ve polifaz filtre (`scipy.signal.resample_poly`) ile **22.050 Hz** örnekleme hızına dönüştürülür (10 sn = 220.500 örnek).
2. **STFT (Kısa Zamanlı Fourier Dönüşümü):**
   - Pencere boyutu (`FRAME`): **1024 örnek** (~46.4 ms) periyodik Hann penceresi.
   - Kaydırma adımı (`HOP`): **441 örnek** (tam **20.0 ms** adım).
   - Sıfır doldurma (*padding*) yapılmadan 10 saniyelik kesitten tam **498 zaman adımı (frame)** elde edilir: $1 + (220500 - 1024) / 441 = 498$.
3. **64 HTK Mel Filtre Bankası ve Desibel (dB) Dönüşümü:**
   - 0 – 11.025 Hz arasındaki güç spektrumu **64 üçgen Mel bandında** toplanır.
   - Güç değerleri $10 \cdot \log_{10}(\max(P, 10^{-10}))$ ile desibel ölçeğine çevrilir.
   - **Çıktı Boyutu:** Her 10 saniyelik kesit **`(498, 64)`** boyutunda (`zaman × frekans`) bir `float32` matrisi üretir.
4. **34 Kat Önbellek Hızlanması (`src/data/prepareFeatures.py`):**
   - Ham `.ogg` dosyalarından anlık dönüşüm yapıldığında 12.006 eğitim + 2.906 doğrulama kesitinde **1 epoch 500.4 saniye (8 dk 24 sn)** sürmüştür.
   - 14.912 kesitin `498 × 64` log-Mel tabloları `dataset/logMelCache/` altında 156 adet bellek eşlemeli (`mmap`) NumPy dosyasına (**1.90 GB**) önbelleklenmiş ve **1 epoch süresi 14.7 saniyeye (~34 kat hızlanma)**, 4 odak sınıflı bellek-içi eğitimde ise **1.1 – 5.1 saniyeye** düşmüştür.

---

## 4. Projede Yapılan 4 Eğitim Süreci (Deneysel Evrim) ve Neden 2. Eğitim Seçildi?

Projede en doğru modeli bulmak için **4 farklı eğitim stratejisi (toplam 12 model: her stratejide RNN, LSTM, 2D CNN)** denenmiş ve karşılaştırılmıştır:

### Strateji 1: İlk Eğitim — 20 Sınıf, Normalizasyonsuz Temel Modeller (`old/`)
- **Kapsam:** 12.006 eğitim, 2.906 doğrulama, 5.085 test kesiti · 20 sınıf · `Y_mask` maskeli kayıp.
- **Mimari:** Tek katmanlı küçük RNN (9.620 ağırlık), tek katmanlı LSTM (34.580 ağırlık) ve BatchNorm'suz 3 katmanlı küçük 2D CNN (28.436 ağırlık). Zaman boyutu sadece düz ortalama (`mean(dim=1)`) ile özetlendi.
- **Sonuç:** 20 sınıfta Test Macro F1: **RNN `0.6735`, LSTM `0.6796`, 2D CNN `0.7060`** (4 odak sınıfta doğrulama F1: CNN `0.8981`, LSTM `0.8725`, RNN `0.8691`).
- **Neden Başarısız Oldu (Patlama Noktası)?**
  1. Ham log-Mel değerleri `[-100, +49]` dB aralığında (standart sapma `16.8`) olduğu için normalizasyon yapılmadığında RNN/LSTM kapıları ilk adımda doyuma (*saturation*) ulaştı; Validation Loss `0.47 – 0.53` bandında (sabit tahmin kaybı `0.6295`'in hemen altında) takılı kaldı.
  2. Pozitif seçim yanlılığı (%68 pozitif) nedeniyle saf F1 maksimizasyonu karar eşiklerini (`Threshold`) `0.14 – 0.21` seviyesine çökertti. Modeller her 10 saniyelik kesitte ortalama **6.7 ile 10.0 enstrüman aynı anda çalıyor** dedi; piyano kesitlerinin **%55.6'sında yanlış gitar alarmı** üretti.

### ★ Strateji 2 (SEÇİLEN ANA MODEL): İkinci Eğitim — 4 Odak Sınıf, Normalize ve Optimize Mimari (`models/`)
- **Kapsam:** 4 odak sınıftan (`guitar, piano, violin, voice`) en az birinin etiketi bilinen **3.604 eğitim, 863 doğrulama ve 1.595 resmî test kesiti** · `Y_mask` maskeli kayıp.
- **Uygulanan 4 Büyük İyileştirme:**
  1. **Gömülü Z-Score Standardizasyonu & Normalizasyon:** Eğitim kümesinden hesaplanan 64 Mel bandı ortalama ve standart sapması `(μ, σ)` modelin içine (`register_buffer`) gömüldü; ağ girişinde `(x - μ) / σ` standardizasyonu, RNN/LSTM'de `LayerNorm`, 2D CNN'de `BatchNorm2d` ve `Dropout` uygulandı.
  2. **Sınıf Ağırlıklı Kayıp (`pos_weight`) ve Düzenlileştirme:** Pozitif etiket yanlılığını dengelemek için her sınıfın `N_neg / N_pos` oranıyla ağırlıklı kayıp (`guitar: 0.453, piano: 0.449, violin: 0.785, voice: 0.566`), `SpecAugment` (zaman/frekans maskeleme), `AdamW` ve `CosineAnnealingLR` kullanıldı.
  3. **Çift Yönlü Katmanlar ve `Attention + Mean + Max` Zaman Havuzlaması:** Düz ortalama yerine 10 saniyenin kısa bir anında giren enstrümanları yakalamak için `Max Pooling`, genel enerjiyi yakalamak için `Mean Pooling` ve öğrenilen `Attention Pooling` birleştirildi.
  4. **Dengeli Threshold Kalibrasyonu:** Doğrulama kümesinde `[0.35, 0.75]` aralığında hem F1 skorunu hem de yanlış alarm vermeme oranını (*Specificity / TNR*) gözeten dengeli eşikler seçildi.
- **Sonuç (Resmî Test Kümesi):**
  - **2D CNN (`openMicCnn4cBest.pt`):** Macro F1 **`0.9133`** · ROC-AUC **`0.9489`** · Accuracy **`%88.47`** (Validation Loss `0.4708`'den **`0.2248`**'e düştü!).
  - **LSTM (`openMicLstm4cBest.pt`):** Macro F1 **`0.8772`** · ROC-AUC **`0.9004`** · Accuracy **`%84.27`**.
  - **RNN (`openMicRnn4cBest.pt`):** Macro F1 **`0.8706`** · ROC-AUC **`0.8987`** · Accuracy **`%83.62`**.

### Strateji 3: Üçüncü Eğitim — Yeni Mimariyle 20 Sınıfın Tamamı (`try/`)
- **Amaç:** *"2. eğitimdeki yeni mimariyi 4 sınıf yerine 12.006 eğitim kesitinin tamamında 20 sınıfa uygularsak ne olur?"* sorusunu test etmek.
- **Sonuç:** 20 sınıfın tamamında Resmî Test Macro F1 skoru 1. eğitimdeki `0.7060`'tan **`0.7437`**'ye (CNN), `0.6796`'dan **`0.6905`**'e (LSTM) ve `0.6735`'ten **`0.6835`**'e (RNN) yükseldi. Ortak 4 odak sınıfta ise 2D CNN `0.9141` F1 aldı.
- **Neden Ana Model Olarak 4 Sınıflı (Strateji 2) Tercih Edildi?** Çünkü modelin gizli katman kapasitesi (`64` birim) 20 sınıfa bölündüğünde LSTM (`0.8772 -> 0.8610`) ve RNN (`0.8706 -> 0.8521`) modellerinin 4 odak sınıftaki başarısı düştü ve keman sınıfının karar eşiği (`0.355`) aşağı kayarak özgüllüğü (`%83.7 -> %82.0`) azalttı. Bu nedenle hedefimiz olan 4 kaynak için **Strateji 2 (4 Sınıflı Model)** çok daha optimize ve dengeli olduğu için ana model seçildi.

### Strateji 4: Dördüncü Eğitim — "Etiketsiz Sınıflar = Yoktur (`0`)" Deneyi (Ablasyon)
- **Amaç:** OpenMIC'te etiketi bilinmeyen (`Y_mask = False`) %89.7'lik hücreleri maskelemek yerine `0` (enstrüman yok) kabul ederek eğitmek.
- **Sonuç:** Piyano şarkılarındaki yanlış gitar alarmlarını sıfırladı (`%93.0` Specificity), **ANCAK** veri setinde gitar etiketi sorulmamış binlerce gerçek gitarlı şarkıya da `"gitar yok (0)"` cezası verdiği için modeli sağırlaştırdı! Resmî testte gerçek gitarları yakalama oranı (**Recall**) `%93.4`'ten **`%71.3`'e (LSTM'de `%48.6`'ya!)** çakıldı (286 gerçek gitarın 82'sini CNN, 147'sini LSTM kaçırdı; *Bulutsuzluk Özlemi - Sözlerimi Geri Alamam* rock konserinde bile gitara `%25.7` ile `YOK` dedi). Böylece kısmi etiketli veride **`Y_mask` maskeli eğitimin zorunlu olduğu** deneysel olarak kanıtlandı.

---

## 5. Seçilen 4 Sınıflı Modellerin Katman, Nöron ve Ağırlık Yapısı (`src/model/train/trainLstm.py`)

Klasik yapay sinir ağlarındaki (**Artificial Neural Networks / MLP**) katman, nöron ve ağırlık kavramlarının modellerimizdeki tam karşılığı şöyledir:

| Model | Toplam Öğrenilen Ağırlık (Parametre) | Giriş Boyutu | 1. Kısım: Evrişim / Zaman Katmanları (Ses Özelliği Çıkarma) | Zaman Özeti (Pooling) | 2. Kısım: Klasik Tam Bağlı Nöron Katmanları (`Linear`) |
|---|---:|---|---|---|---|
| **RNN** (`openMicRnn4c`) | **75.589** | `498 × 64` | `(x − μ)/σ` + `LayerNorm(64)` + **2 Katmanlı Çift Yönlü tanh RNN** (Her yönde 64 gizli birim = adım başına 128 çıktı, `Dropout=0.2`) | `Attention + Mean + Max` (3 × 128 = **384 özet değeri**) | **`384 → 64 → 4 Nöron`**<br>(384 giriş nöronu → 64 gizli nöron `ReLU` → 4 çıkış nöronu `Sigmoid`) |
| **LSTM** (`openMicLstm4c`) | **200.005** | `498 × 64` | `(x − μ)/σ` + `LayerNorm(64)` + **2 Katmanlı Çift Yönlü LSTM** (Her yönde 64 hafıza hücresi = adım başına 128 çıktı, `Dropout=0.2`) | `Attention + Mean + Max` (3 × 128 = **384 özet değeri**) | **`384 → 64 → 4 Nöron`**<br>(384 giriş nöronu → 64 gizli nöron `ReLU` → 4 çıkış nöronu `Sigmoid`) |
| **★ 2D CNN** (`openMicCnn4c`) | **207.076** | `1 × 498 × 64` | `(x − μ)/σ` + **6 Evrişim Katmanı (`Conv2d 3×3`)**:<br>• Blok 1: 2× `32 filtre` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2×2)`<br>• Blok 2: 2× `64 filtre` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2×2)`<br>• Blok 3: 2× `64 filtre` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2×2)` | Zaman ekseninde `Mean + Max` × 8 Frekans bölgesi (2 × 64 × 8 = **1024 özet değeri**) | **`1024 → 64 → 4 Nöron`**<br>(1024 giriş nöronu → 64 gizli nöron `ReLU` → 4 çıkış nöronu `Sigmoid`) |

- **Ortak Eğitim Hiperparametreleri:** `Batch Size = 32`, Optimizer = `AdamW (lr = 0.001, weight_decay = 0.01)`, `CosineAnnealingLR`, `35 Epoch` (`Patience = 10`), Gradient Clipping = `2.0`.

---

## 6. Seçilen Modellerin Resmî Test Kümesi Sonuçları (1.595 Kesit, 1.856 Bilinen Etiket)

### A. Genel Model Karşılaştırması

| Model | En İyi Epoch | Validation Loss | Test Macro F1 ↑ | Test Micro F1 ↑ | Test ROC-AUC ↑ | Genel Accuracy ↑ | Test MSE (Brier) ↓ | Test MAE ↓ | Test BCE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RNN** (`openMicRnn4c`) | 26 | 0.3096 | 0.8706 | 0.8729 | 0.8987 | %83.62 | 0.1190 | 0.2072 | 0.4024 |
| **LSTM** (`openMicLstm4c`) | 27 | 0.3256 | 0.8772 | 0.8807 | 0.9004 | %84.27 | 0.1235 | 0.1942 | 0.4310 |
| **★ 2D CNN** (`openMicCnn4c`) | **32** | **0.2248** | **0.9133** | **0.9108** | **0.9489** | **%88.47** | **0.0861** | **0.1563** | **0.2896** |

### B. Sınıf Bazında Resmî Test Metrikleri ve 2×2 Karışıklık Matrisi (Confusion Matrix)

| Model | Sınıf | Seçilen Threshold | Precision | Recall | F1 Score | ROC-AUC | Accuracy | Specificity (TNR) | TN (Doğru Yok) | FP (Yanlış Alarm) | FN (Kaçırılan) | TP (Doğru Var) | Test MSE ↓ | Test MAE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **★ 2D CNN** | **Gitar** | **0.54** (`0.5394`) | **0.9468** | **0.9336** | **0.9401** | **0.9673** | **%92.2** | **%90.0** | 135 | 15 | 19 | 267 | **0.0628** | **0.1309** |
| **★ 2D CNN** | **Piyano** | **0.51** (`0.5103`) | **0.9308** | **0.9439** | **0.9373** | **0.9577** | **%91.3** | **%84.6** | 110 | 20 | 16 | 269 | **0.0663** | **0.1243** |
| **★ 2D CNN** | **Vokal** | **0.45** (`0.4524`) | **0.9045** | **0.8884** | **0.8964** | **0.9558** | **%87.7** | **%86.0** | 129 | 21 | 25 | 199 | **0.0890** | **0.1518** |
| **★ 2D CNN** | **Keman** | **0.51** (`0.5062`) | **0.8541** | **0.9061** | **0.8793** | **0.9149** | **%84.5** | **%74.3** | 176 | 61 | 37 | 357 | **0.1264** | **0.2181** |
| **LSTM** | Gitar | 0.37 (`0.3701`) | 0.9010 | 0.9231 | 0.9119 | 0.9381 | %88.3 | %80.7 | 121 | 29 | 22 | 264 | 0.0954 | 0.1466 |
| **LSTM** | Piyano | 0.44 (`0.4352`) | 0.9091 | 0.9474 | 0.9278 | 0.9340 | %89.9 | %79.2 | 103 | 27 | 15 | 270 | 0.0888 | 0.1371 |
| **LSTM** | Vokal | 0.52 (`0.5244`) | 0.8660 | 0.7500 | 0.8038 | 0.8818 | %78.1 | %82.7 | 124 | 26 | 56 | 168 | 0.1558 | 0.2367 |
| **LSTM** | Keman | 0.36 (`0.3579`) | 0.7916 | **0.9543** | 0.8654 | 0.8476 | %81.5 | %58.2 | 138 | 99 | 18 | 376 | 0.1539 | 0.2563 |
| **RNN** | Gitar | 0.40 (`0.4028`) | 0.9267 | 0.8846 | 0.9052 | 0.9346 | %87.8 | %86.7 | 130 | 20 | 33 | 253 | 0.0928 | 0.1726 |
| **RNN** | Piyano | 0.50 (`0.5047`) | 0.8967 | 0.9439 | 0.9197 | 0.9302 | %88.7 | %76.2 | 99 | 31 | 16 | 269 | 0.0885 | 0.1578 |
| **RNN** | Vokal | 0.49 (`0.4854`) | 0.8622 | 0.7545 | 0.8048 | 0.8687 | %78.1 | %82.0 | 123 | 27 | 55 | 169 | 0.1528 | 0.2448 |
| **RNN** | Keman | 0.42 (`0.4212`) | 0.8134 | 0.8959 | 0.8527 | 0.8615 | %80.7 | %65.8 | 156 | 81 | 41 | 353 | 0.1419 | 0.2535 |

### C. Piyano ve Gitar Ortak Etiketli Kesitlerde Çapraz Denetim (`src/model/test/evaluatePianoGuitar.py`)
- Resmî test kümesinde hem Piyano hem Gitar etiketi aynı anda bilinen kesitlerde:
  - **Piyano VAR (`1`), Gitar YOK (`0`) olan 18 test kesitinde:** Üç modelin de (**2D CNN, LSTM, RNN**) yanlış gitar alarmı **`0 / 18` (%0 False Positive)** olmuştur!
  - **Gitar VAR (`1`), Piyano YOK (`0`) olan 24 test kesitinde:** **2D CNN `23 / 24` (%95.8)** gitarı doğru yakalarken (sadece 1 gitar kaçırdı), LSTM ve RNN `21 / 24` (%87.5) gitarı yakalamıştır.

---

## 7. Sıkça Sorulabilecek Teknik Kavramlar ve Soru-Cevap Rehberi

### S1: VGGish nedir? Biz kendi modellerimizde VGGish kullandık mı?
- **Cevap:** **Hayır, kendi modellerimizde (2D CNN, LSTM, RNN) VGGish kesinlikle KULLANMADIK.** Bizim modellerimiz ham ses dalgasından çıkarılan `498 × 64` Log-Mel spektrogramları üzerinde **sıfırdan (from scratch)** eğitildi.
- **VGGish nedir?** Google'ın YouTube videolarından oluşan devasa **AudioSet** (2 milyon ses) veri kümesi üzerinde önceden eğittiği (*pretrained*) hazır bir derin ses modelidir. OpenMIC-2018 veri setinin yazarları, arşiv dosyasının (`openmic-2018.npz`) içine her ses kesitinin hazır VGGish özellik vektörlerini (`X` matrisi, `10 × 128` boyutunda) referans olarak koymuştur.
- **Biz neden VGGish'i ölçtük (`compareRepresentations.py`)?** Sadece bilimsel bir kıyaslama (benchmark) yapmak için! *"Acaba sıfırdan eğittiğimiz kendi 2D CNN modelimiz, Google'ın milyonlarca sesle eğittiği hazır VGGish temsilini yakalayabiliyor mu?"* sorusunu test ettik. Doğrulama kümesinde (0.5 eşiğinde):
  - Düz Log-Mel özeti + Lojistik Regresyon: **`0.8479`** Macro F1
  - Google'ın hazır **VGGish** modeli: **`0.9284`** Macro F1
  - Sıfırdan eğittiğimiz kendi **2D CNN** modelimiz: **`0.9301`** Macro F1!
  Yani hiçbir hazır ağırlık kullanmadan sıfırdan eğittiğimiz 2D CNN modelimiz, bu 4 odak sınıfta Google'ın hazır VGGish temsilini yakalayıp geçmiştir.

### S2: Neden 2D CNN en yüksek sonucu (`0.9133 F1`) verdi? LSTM ile RNN arasındaki fark neden az (`0.8772` vs. `0.8706`) çıktı?
- **Neden 2D CNN en başarılı çıktı?**
  - Polifonik müzikte bir enstrümanın kimliği (tınısı / *timbre*), 10 saniye boyunca hangi sırayla çaldığından çok, **aynı salisedeki harmonik katların dikey frekans diziliminde** ve mızrap/çekiç/yay vuruşunun (*transient attack*) oluşturduğu **2 boyutlu yerel zaman-frekans dokusunda** gizlidir.
  - RNN ve LSTM her zaman adımında (`t = 1..498`) 64 Mel frekans bandını tek bir düz vektör olarak okurken, **2D CNN** `3×3` boyutundaki 2 boyutlu evrişim filtreleriyle hem zaman hem frekans komşuluklarını birlikte tarar ve farklı notalardaki (frekanslardaki) aynı enstrüman dokusunu yakalar.
- **LSTM neden Keman'da RNN'i geçti ama genel farkları neden sadece `0.66 puan` kaldı?**
  - **Keman farkı:** Keman, gitar veya piyano gibi anlık vuruşlu değil, yayın tel üzerinde kesintisiz sürtünmesiyle uzayan (*sustained*) bir sestir. **LSTM**, içindeki unutma ve hafıza kapıları (*forget/input gates & cell state*) sayesinde 498 zaman adımı boyunca bu kesintisiz yay sürekliliğini koruyarak Keman sınıfında **%95.4 Recall ve `0.8654` F1** ile standart RNN'in (`0.8527` F1) belirgin şekilde önüne geçmiştir.
  - **Genel farkın az olma sebebi:** Normalde 498 adımlık uzun bir dizinin sadece son adımını veya düz ortalamasını alsaydık standart RNN dizinin başını unuturdu (*vanishing gradient*) ve LSTM ile aralarında büyük fark açılırdı. Ancak biz 2. eğitimde hem RNN'in hem LSTM'in sonuna **`Attention + Mean + Max Pooling`** ekledik. Bu katman 498 adımın tamamına aynı anda bakıp enstrümanın en güçlü duyulduğu anları doğrudan çekip aldığı için standart RNN'in unutma dezavantajını büyük ölçüde telafi etti ve RNN'i de `%87.06` F1 seviyesine taşıdı.

### S3: Olasılık Tepki Dağılımı ve Threshold (Karar Eşiği) Grafikleri (`presentation3.pptx` Slayt 8) ne anlatıyor?
- Modelimiz her enstrüman için `0.00` (%0) ile `1.00` (%100) arasında bir olasılık üretir.
- Slayt 8'deki grafiklerde **mavi çubuklar** enstrümanın gerçekte **olmadığı (`0`)** test kesitlerini, **kırmızı çubuklar** ise gerçekte **var olduğu (`1`)** test kesitlerini gösterir.
- Örneğin **Gitar** ve **Piyano** grafiklerinde:
  - Enstrüman gerçekte yokken modelin verdiği skorların neredeyse tamamı **`0.00 – 0.35`** aralığında (sol uçta) toplanmıştır.
  - Enstrüman gerçekte varken ise skorlar **`0.65 – 1.00`** aralığında (sağ uçta) toplanmıştır.
  - Ortadaki mor kesikli **Threshold** çizgisi (`Gitar: 0.54`, `Piyano: 0.51`, `Keman: 0.51`, `Vokal: 0.45`), mavi (Yok) ve kırmızı (Var) dağılımların birbirinden en temiz ayrıldığı optimum karar sınırını gösterir.

### S4: Sunumdaki Metriklerin (Precision, Recall, F1, ROC-AUC, MSE, MAE, BCE) anlamları nedir?
- **Precision (Kesinlik = `TP / (TP + FP)`):** Model *"Bu şarkıda Gitar VAR"* dediğinde, bunun yüzde kaçının gerçekten doğru olduğudur (Yanlış alarm vermeme kalitesi — 2D CNN Gitar: **%94.68**).
- **Recall (Duyarlılık = `TP / (TP + FN)`):** Gerçekte Gitar olan şarkıların yüzde kaçını kaçırmadan yakalayabildiğidir (2D CNN Gitar: **%93.36**, Piyano: **%94.39**).
- **F1 Score:** Precision ve Recall'un harmonik ortalamasıdır (`2 * P * R / (P + R)`). Dengesiz veri setlerinde en adil başarı ölçütüdür (2D CNN Macro F1: **`0.9133`**).
- **ROC-AUC:** Modelin seçilen tek bir eşikten bağımsız olarak, tüm olası eşiklerde `Var (1)` ile `Yok (0)` sınıflarını birbirinden ayırma gücüdür (`0.50` rastgele yazı-tura, `1.00` kusursuz ayrım — 2D CNN Ortalama ROC-AUC: **`0.9489`**, Gitar: **`0.9673`**).
- **MSE (*Mean Squared Error* / Brier Skoru):** Modelin ürettiği olasılık (`0.0 – 1.0`) ile gerçek etiket (`0` veya `1`) arasındaki farkın karesinin ortalamasıdır: $\frac{1}{N}\sum (p_i - y_i)^2$. Sıfıra ne kadar yakınsa modelin olasılıkları o kadar keskin ve güvenilirdir (2D CNN: **`0.0861`** vs. LSTM `0.1235`).
- **MAE (*Mean Absolute Error*):** Tahmin olasılığı ile gerçek etiket arasındaki mutlak farkın ortalamasıdır: $\frac{1}{N}\sum |p_i - y_i|$ (2D CNN: **`0.1563`**).
- **BCE (*Binary Cross-Entropy Loss*):** Modelin eğitimde minimize ettiği logaritmik olasılık kaybıdır; yanlış ama çok emin tahminleri ağır cezalandırır (2D CNN Test BCE: **`0.2896`**).

### S5: Gerçek Şarkılarda (MP3 Yüklemelerinde) Modeller Nasıl Davranıyor?
Uzun bir MP3 şarkı yüklendiğinde (`src/model/predictAudio.py` & `web/index.html`), şarkı 5 saniye kaydırmalı **10 saniyelik pencerelere** bölünür, sessiz giriş/çıkışlar elenir ve tüm pencerelerin **75. yüzdelik dilimi (`0.75 quantile`)** alınarak şarkı geneli skoru hesaplanır:
- **Tolgahan Baş - Sigara (Akustik Gitar + Vokal Cover, 214 sn, 42 pencere):**
  - **2D CNN:** Vokal **`%98.7` (VAR)**, Gitar **`%87.9` (VAR)**, Keman **`%26.0` (YOK)**, Piyano **`%5.4` (YOK)** -> %100 doğru! (Eski 1. nesil CNN burada kemana `%54.7` ile yanlış alarm veriyordu).
- **Bulutsuzluk Özlemi ft. Şebnem Ferah - Sözlerimi Geri Alamam (Harbiye Açıkhava Canlı Rock Konseri, 500 sn, 100 pencere):**
  - **2D CNN:** Vokal **`%99.4` (VAR)**, Gitar **`%85.8` (VAR)**, Keman **`%33.3` (YOK)**, Piyano **`%4.4` (YOK)** -> %100 doğru!
- **İbrahim Tatlıses - Mutlu Ol Yeter (Yaylılar + Vokal + Ud/Bağlama, 264 sn, 52 pencere):**
  - **2D CNN:** Vokal **`%98.6` (VAR)**, Keman **`%78.8` (VAR)**, Gitar **`%48.6` (YOK — eşik `%53.9`)**, Piyano **`%10.6` (YOK)**.
  - **LSTM:** Vokal **`%97.2` (VAR)**, Keman **`%87.7` (VAR)**, Gitar **`%19.8` (YOK)**, Piyano **`%42.7` (YOK)**.
  - *Çok Önemli Nitel Bulgu:* Sadece yaylıların (keman grubunun) çaldığı `20–40 sn` ve `135–155 sn` sololarında 2D CNN gitara **`%0.5`** (sıfır) vermektedir. Ancak şarkıda **Ud / Bağlama** (mızraplı telli sazlar) devreye girdiğinde, OpenMIC veri setinde ud/bağlama sınıfı olmadığı için 2D CNN'in `3×3` yerel filtreleri gerçek bir *"mızrap-tel darbesi"* yakalamakta ve gitar olasılığını `%48.6`'ya (yine de `%53.9` eşiğinin altında kalarak **YOK** kararına) yükseltmektedir. LSTM ise zamansal sürekliliğe (uzun yaylı ve vokal akışına) odaklandığı için arka plandaki mızraplı sazı `%19.8`'de bastırmaktadır.

---

## 8. Güncel Klasör ve Dosya Haritası

- **`presentation3.pptx`** (Kök dizin): En güncel 16 slaytlık beyaz/mor temalı, renkli grafikli ve sadeleştirilmiş PowerPoint sunumu (`src/buildPresentation3.py` ile üretilir).
- **`src/data/`**: `prepareSplits.py` (sanatçı ayrık bölme), `audioFeatures.py` (`22050 Hz`, `498×64` Log-Mel), `prepareFeatures.py` (`1.90 GB` önbellek), `inspectFeatures.py`.
- **`src/model/`**:
  - `train/trainLstm.py`, `trainCnn.py`, `trainRnn.py`: Seçilen 4 sınıflı modellerin eğitim kodları ve mimari tanımları (`InstrumentCnn`, `InstrumentLstm`, `InstrumentRnn`).
  - `evaluateModels.py`, `validation/selectThresholds.py`, `test/evaluateTest.py`: Doğrulama eşik seçimi ve resmî test değerlendirmesi.
  - `validation/compareRepresentations.py`: Log-Mel özeti vs. Google VGGish referans karşılaştırması.
  - `test/evaluatePianoGuitar.py`: Piyano ve gitar ortak etiketli kesitlerde hata denetimi.
  - `predictAudio.py`: Tekil ses dosyası / şarkı pencereleme ve çoklu nesil (`models/`, `old/`, `try/`) çıkarım motoru.
- **`web/`**: `index.html`, `serveApp.py`, `buildWebApp.py` — Sıfır bağımlılıklı HTML/JS arayüzü ve yerel Python tahmin sunucusu (`http://127.0.0.1:8000`).
- **`models/`**: Seçilen 4 sınıflı ana model ağırlıkları (`openMicCnn4cBest.pt`, `openMicLstm4cBest.pt`, `openMicRnn4cBest.pt`) ve temsil karşılaştırma ağırlıkları (`logMelFourSources.npz`, `vggishFourSources.npz`).
- **`old/`**: 1. eğitimdeki (normalizasyonsuz 20 sınıflı) tarihsel temel modeller ve karşılaştırma arşivi.
- **`try/`**: 3. eğitimdeki (yeni mimariyle 12.006 kesit × 20 sınıf maskeli) deneysel modeller ve test raporu (`try/docs/testResults.md`).
- **`docs/`**: Tüm deney raporları (`docs/project/plans.md`, `docs/project/courseRequirements.md`, `docs/data/openMicDataset.md`, `docs/model/modelValidation.md`, `docs/model/testResults.md`, `docs/model/testFigures.pdf`, `docs/model/baseline20Classes.md`, `docs/experiments/representationResults.md`).
