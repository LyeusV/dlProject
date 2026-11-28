# 1. Aşama Deney Kayıtları: 20 Sınıflı Temel Modeller (19.997 Kesit) ve Darboğaz Analizi

Bu belge, projenin ilk aşamasında OpenMIC-2018 veri setinin tamamı (**19.997 geçerli kesit: 12.006 eğitim, 2.906 doğrulama, 5.085 resmî test**) ve **20 sınıfın tamamı** üzerinde yürütülen temel (baseline) deneyleri, ölçülen tüm doğrulama/test metriklerini ve bu sonuçlardan yola çıkılarak 2. aşamadaki **4 odak sınıf (`guitar`, `piano`, `violin`, `voice`) + normalize mimari** tasarımına geçiş gerekçelerini kayıt altına alır.

---

## 1. Veri Büyüklüğü ve Başlangıç Mimari Kararı

- **Ders veri büyüklüğü şartı ($\ge 10.000$ örnek):** OpenMIC-2018 v1.0.0 toplam **20.000 adet 10 saniyelik gerçek müzik kesiti** içerir. Sanatçı ayrıklığı denetiminde (`src/data/prepareSplits.py`) test kümesinde de yer alan sanatçı `15155`'e ait 3 eğitim kesiti ayrılmış, geriye **19.997 kesit** (%99,985) kalmıştır.
- **Mimari gelişim sırası:** Proje ilk planlandığında ([gptProjectMemory.md](../project/gptProjectMemory.md)) zaman-frekans örüntülerini yakalamak üzere **sıfırdan eğitilen 2D CNN** hedeflenmiştir. Ardından ders yönergesindeki ([courseRequirements.md](../project/courseRequirements.md)) zamansal modellerin karşılaştırılması şartı doğrultusunda aynı 498 × 64 log-Mel önbelleği (`dataset/logMelCache/`, 14.912 eğitim+doğrulama kesiti, 1,90 GB) üzerinde **Standart RNN**, **LSTM** ve **2D CNN** eşit koşullarda (`hidden=64`, `batch_size=16`, `Adam lr=0,001`, `seed=42`, `patience=10`) eğitilmiştir.

---

## 2. 20 Sınıfın Tamamında Etiket Dağılımı (12.006 Eğitim + 2.906 Doğrulama Kesiti)

OpenMIC-2018'de 12.006 eğitim kesiti × 20 sınıf = 240.120 hücrenin yalnızca 24.818'i (%10,34), 2.906 doğrulama kesiti × 20 sınıf = 58.120 hücrenin ise 5.922'si (%10,19) etiketlenmiştir:

| Sınıf | Eğitim var | Eğitim yok | Eğitim bilinmeyen | Doğrulama var | Doğrulama yok | Doğrulama bilinmeyen | Eğitim pozitif oranı (bilinen içinde) |
|---|---:|---:|---:|---:|---:|---:|---:|
| accordion | 307 | 932 | 10.767 | 67 | 227 | 2.612 | %24,8 |
| banjo | 474 | 929 | 10.603 | 118 | 219 | 2.569 | %33,8 |
| bass | 319 | 828 | 10.859 | 96 | 182 | 2.628 | %27,8 |
| cello | 511 | 695 | 10.800 | 87 | 171 | 2.648 | %42,4 |
| clarinet | 337 | 1.113 | 10.556 | 59 | 235 | 2.612 | %23,2 |
| cymbals | 646 | 393 | 10.967 | 168 | 92 | 2.646 | %62,2 |
| drums | 666 | 415 | 10.925 | 162 | 80 | 2.664 | %61,6 |
| flute | 388 | 813 | 10.805 | 83 | 237 | 2.586 | %32,3 |
| **guitar** | **647** | **293** | **11.066** | **205** | **69** | **2.632** | **%68,8** |
| mallet_percussion | 422 | 642 | 10.942 | 100 | 159 | 2.647 | %39,7 |
| mandolin | 508 | 944 | 10.554 | 144 | 241 | 2.521 | %35,0 |
| organ | 418 | 774 | 10.814 | 64 | 203 | 2.639 | %35,1 |
| **piano** | **750** | **337** | **10.919** | **135** | **83** | **2.688** | **%69,0** |
| saxophone | 680 | 731 | 10.595 | 150 | 175 | 2.581 | %48,2 |
| synthesizer | 683 | 324 | 10.999 | 140 | 75 | 2.691 | %67,8 |
| trombone | 512 | 1.101 | 10.393 | 122 | 304 | 2.480 | %31,7 |
| trumpet | 664 | 1.047 | 10.295 | 163 | 256 | 2.487 | %38,8 |
| ukulele | 445 | 1.041 | 10.520 | 111 | 238 | 2.557 | %29,9 |
| **violin** | **634** | **498** | **10.874** | **145** | **124** | **2.637** | **%56,0** |
| **voice** | **611** | **346** | **11.049** | **153** | **80** | **2.673** | **%63,8** |
| **Toplam** | **10.622** | **14.196** | **215.302** | **2.472** | **3.450** | **52.198** | **%42,8** |

---

## 3. 1. Aşama Eğitim Geçmişi ve Doğrulama Sonuçları (12.006 Eğitim / 2.906 Doğrulama Kesiti)

### A. Pilot ve Önbellek Hızlanma Ölçümleri
- **Pilot koşu (`openMicLstmPilot01`):** 512 eğitim ve 256 doğrulama kesitinde 3 epoch'ta doğrulama kaybı `0,6280`'den `0,5927`'ye düşmüş, Macro F1 `0,4369` olmuştur (toplam 1 dk 12 sn).
- **Tam veri önbelleksiz referans (`openMicLstmFull01`, Epoch 1):** 12.006 eğitim ve 2.906 doğrulama kesitinde ham OGG dosyalarından anlık dönüşümle tek epoch **500,4 saniye** (8 dk 24 sn) sürmüştür (Eğitim kaybı `0,5735`, doğrulama kaybı `0,5492`, Macro F1 `0,4893`).
- **Paylaşılan log-Mel önbelleği (`src/data/prepareFeatures.py`):** 14.912 kesitin 156 NumPy dosyasına (`1,90 GB`) yazılması 5 dk 57 sn sürmüş; önbellek sonrası RTX 3070 Laptop üzerinde tam veri epoch süresi **500,4 saniyeden 14,7 saniyeye (~34 kat hızlanma)** inmiştir.
- **Erken durdurma sabrı deneyi (`openMicLstmFull02` vs `openMicLstmFull03`):** Sabır 2 (`Full01`) 1. epoch'ta (`0,4893`), sabır 5 (`Full02`) 10. epoch'ta (`0,6061`), sabır 10 (`Full03`) ise 47. epoch'ta **`0,6409`** doğrulama Macro F1 skoruna ulaşmıştır.

### B. Üç Modelin 20 Sınıflı Doğrulama Karşılaştırması (@0,5 Eşiği)

| Model | Koşu | Parametre | En iyi epoch | Eğitim kaybı | Doğrulama kaybı | Doğrulama Macro F1 (@0,5) | Tamamlanan epoch | Toplam süre |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Standart RNN** | `openMicRnnFull01` | 9.620 | 14 | 0,4802 | 0,5170 | 0,6078 | 24 | 92,1 sn |
| **LSTM** | `openMicLstmFull03` | 34.580 | 47 | 0,3544 | 0,5298 | 0,6409 | 57 | 244,9 sn |
| **2D CNN** | `openMicCnnFull01` | 28.436 | 9 | 0,4214 | 0,4708 | **0,6822** | 19 | 78,4 sn |
| *Sınıf sıklığı referansı* | *Sabit öncül tahmin* | — | — | — | *0,6295* | *0,2745* | — | — |

### C. Sınıf Bazında 20 Sınıflı Doğrulama F1 Skorları (@0,5 Eşiği)

| Sınıf | Bilinen | Pozitif | RNN F1 | LSTM F1 | CNN F1 |
|---|---:|---:|---:|---:|---:|
| accordion | 294 | 67 | 0,3400 | 0,4848 | 0,3529 |
| banjo | 337 | 118 | 0,5244 | 0,6087 | 0,6732 |
| bass | 278 | 96 | 0,5241 | 0,4533 | 0,5658 |
| cello | 258 | 87 | 0,5888 | 0,6422 | 0,6567 |
| clarinet | 294 | 59 | 0,1609 | 0,2617 | 0,3333 |
| cymbals | 260 | 168 | 0,8863 | 0,8947 | 0,8562 |
| drums | 242 | 162 | 0,9150 | 0,9286 | 0,9408 |
| flute | 320 | 83 | 0,3949 | 0,4421 | 0,4841 |
| **guitar** | **274** | **205** | **0,9260** | **0,8866** | **0,9412** |
| mallet_percussion | 259 | 100 | 0,5000 | 0,5990 | 0,5792 |
| mandolin | 385 | 144 | 0,4549 | 0,5211 | 0,6340 |
| organ | 267 | 64 | 0,3788 | 0,3585 | 0,5210 |
| **piano** | **218** | **135** | **0,9236** | **0,9466** | **0,9357** |
| saxophone | 325 | 150 | 0,6942 | 0,6602 | 0,6787 |
| synthesizer | 215 | 140 | 0,8889 | 0,8786 | 0,9314 |
| trombone | 426 | 122 | 0,5286 | 0,5527 | 0,5862 |
| trumpet | 419 | 163 | 0,5857 | 0,6145 | 0,6345 |
| ukulele | 349 | 111 | 0,3137 | 0,4271 | 0,6290 |
| **violin** | **269** | **145** | **0,7601** | **0,7841** | **0,8086** |
| **voice** | **233** | **153** | **0,8667** | **0,8727** | **0,9022** |

---

## 4. 1. Aşama Resmî Test Sonuçları (5.085 Kesit, 10.522 Bilinen Etiket) ve Neden Yanıltıcı Olduğu

1. aşamada doğrulama kümesinde saf F1 maksimizasyonuyla seçilen eşikler 5.085 resmî test kesitinde uygulandığında aşağıdaki toplu tablo ve sınıf bazında sonuçlar elde edilmiştir:

| Model | Macro F1 | Micro F1 | mAP | Accuracy |
|---|---:|---:|---:|---:|
| **RNN** (`openMicRnnFull01`) | 0,6735 | 0,6872 | 0,6411 | 0,6584 |
| **LSTM** (`openMicLstmFull03`) | 0,6796 | 0,7025 | 0,6663 | 0,6935 |
| **2D CNN** (`openMicCnnFull01`) | **0,7060** | **0,7295** | **0,7137** | **0,7339** |

### 1. Aşama 2D CNN Resmî Test Sınıf Detayları (`openMicCnnFull01Best.pt`)

| Sınıf | Bilinen | Seçilen Eşik | Precision | Recall | F1 | AP | AUC | TN | FP | FN | TP | Yanlış Pozitif Oranı (FPR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| accordion | 538 | 0,3182 | 0,3610 | 0,6435 | 0,4625 | 0,3834 | 0,7238 | 292 | 131 | 41 | 74 | %31,0 |
| banjo | 478 | 0,3506 | 0,4444 | 0,7714 | 0,5640 | 0,5407 | 0,7640 | 203 | 135 | 32 | 108 | %39,9 |
| bass | 463 | 0,2449 | 0,5381 | 0,7910 | 0,6405 | 0,7266 | 0,8565 | 238 | 91 | 28 | 106 | %27,7 |
| cello | 485 | 0,3592 | 0,7325 | 0,7876 | 0,7591 | 0,7721 | 0,8393 | 194 | 65 | 48 | 178 | %25,1 |
| clarinet | 640 | 0,2787 | 0,2978 | 0,7737 | 0,4300 | 0,3363 | 0,7039 | 253 | 250 | 31 | 106 | **%49,7** |
| cymbals | 436 | 0,2384 | 0,9196 | 0,9630 | 0,9408 | 0,9695 | 0,9591 | 114 | 25 | 11 | 286 | %18,0 |
| drums | 424 | 0,4515 | 0,8701 | 0,9640 | 0,9147 | 0,9261 | 0,9038 | 106 | 40 | 10 | 268 | %27,4 |
| flute | 562 | 0,3205 | 0,4103 | 0,7314 | 0,5257 | 0,4339 | 0,6850 | 203 | 184 | 47 | 128 | **%47,5** |
| **guitar** | **436** | **0,4688** | **0,8903** | **0,9650** | **0,9262** | **0,9709** | **0,9542** | **116** | **34** | **10** | **276** | **%22,7** |
| mallet_percussion | 478 | 0,1703 | 0,5533 | 0,9100 | 0,6882 | 0,7235 | 0,7766 | 112 | 155 | 19 | 192 | **%58,1** |
| mandolin | 627 | 0,3825 | 0,4444 | 0,6839 | 0,5388 | 0,4990 | 0,7254 | 269 | 165 | 61 | 132 | %38,0 |
| organ | 431 | 0,3283 | 0,5031 | 0,6612 | 0,5714 | 0,5714 | 0,7971 | 231 | 79 | 41 | 80 | %25,5 |
| **piano** | **415** | **0,4862** | **0,9218** | **0,9509** | **0,9361** | **0,9530** | **0,9357** | **107** | **23** | **14** | **271** | **%17,7** |
| saxophone | 629 | 0,3296 | 0,5825 | 0,9377 | 0,7186 | 0,7581 | 0,7838 | 119 | 205 | 19 | 286 | **%63,3** |
| synthesizer | 380 | 0,5920 | 0,9476 | 0,8769 | 0,9109 | 0,9455 | 0,9100 | 99 | 13 | 33 | 235 | %11,6 |
| trombone | 720 | 0,4250 | 0,5741 | 0,5439 | 0,5586 | 0,6092 | 0,7598 | 400 | 92 | 104 | 124 | %18,7 |
| trumpet | 785 | 0,4325 | 0,6167 | 0,6730 | 0,6436 | 0,6967 | 0,7598 | 334 | 133 | 104 | 214 | %28,5 |
| ukulele | 590 | 0,3323 | 0,5448 | 0,8022 | 0,6489 | 0,6617 | 0,8253 | 286 | 122 | 36 | 146 | %29,9 |
| **violin** | **631** | **0,4735** | **0,8326** | **0,9086** | **0,8689** | **0,8881** | **0,8595** | **165** | **72** | **36** | **358** | **%30,4** |
| **voice** | **374** | **0,4688** | **0,8221** | **0,9286** | **0,8721** | **0,9086** | **0,8865** | **105** | **45** | **16** | **208** | **%30,0** |

---

## 5. 1. Aşamadan 2. Aşamaya Geçişte Tespit Edilen 4 Kritik Bulgu (Rapor ve Sunum Özeti)

Sunumda ve raporda **"1. Aşama (20 Sınıf, Ham Mimari) -> Kök Neden Analizi -> 2. Aşama (4 Odak Sınıf, Normalize ve Dengeli Mimari)"** hikayesi şu sayısal kanıtlarla sunulacaktır:

1. **Ham Desibel Girişi (`[-100, +49]` dB) ve Kapı Doyumu:**
   - 1. aşamada ağlara standart sapması `~16,8` dB olan ham log-Mel değerleri doğrudan verildiği için RNN ve LSTM'de `tanh`/`sigmoid` kapıları doyuma ulaşmış, doğrulama kaybı `0,47–0,53` bandında (sabit öncül kaybı `0,6295`'in yalnızca `~0,10` altında) kalmıştır.
   - 2. aşamada Mel bandı standardizasyonu `(x - mean) / std`, `BatchNorm2d` ve `LayerNorm` eklendiğinde doğrulama kaybı **`0,2248`** seviyesine inmiştir.
2. **OpenMIC Pozitif Seçim Yanlılığı ve Eşik Çökmesi:**
   - Tabloda görüldüğü üzere `mallet_percussion (0,1703)`, `clarinet (0,1408 LSTM)`, `guitar (0,2069 LSTM)` gibi sınıflarda saf F1 maksimizasyonu eşikleri dibe çekmiş; gerçek bir kesit verildiğinde **RNN ortalama 10,0 enstrüman, LSTM 8,48 enstrüman, CNN 6,70 enstrüman** aynı anda çalıyor tahmini üretmiştir.
   - Piyano olduğu bilinen 135 doğrulama kesitinin **%55,6'sında 1. aşama CNN modeli "Gitar var"** demiştir.
   - 2. aşamada kayıp fonksiyonuna `pos_weight = N_neg / N_pos` ve eşik seçimine özgüllük (Specificity) dengesi eklenerek gitar yanlış pozitif oranı **%22,7'den (34/150) %10,0'a (15/150)** indirilmiştir.
3. **3 ve 4 Kaynaklı Temsil Deneyinin (`compareRepresentations.py`) Bulgusu:**
   - Piyano/gitar karışmasını incelemek için önce 3 kaynakta (`guitar`, `piano`, `voice`) yapılan lojistik regresyon deneyinde:
     - Standartlaştırılmış **Log-Mel özeti:** Gitar F1 `0,9256`, Piyano F1 `0,9314`, Vokal F1 `0,8765` (Macro F1 **`0,9112`**), ancak gitar yanlış pozitif oranı **26/69 (%37,7)** ve sadece piyano olan 6 kesitte **2/6** yanlış alarm.
     - **VGGish özeti:** Gitar F1 `0,9586`, Piyano F1 `0,9670`, Vokal F1 `0,9521` (Macro F1 **`0,9592`**), gitar yanlış pozitif oranı **9/69 (%13,0)** ve sadece piyano olan 6 kesitte **0/6** yanlış alarm.
   - 4 kaynağa (`guitar`, `piano`, `violin`, `voice`) genişletilip `pos_weight` eklendiğinde ([representationResults.md](../experiments/representationResults.md)) Log-Mel özeti yanlış alarmları **15/69**'a, 2. aşama **2D CNN** modelimiz ise doğrulamada **10/69 (%14,5)** ve resmî testte **15/150 (%10,0)** seviyesine düşürerek VGGish kalitesini yakalamıştır.
