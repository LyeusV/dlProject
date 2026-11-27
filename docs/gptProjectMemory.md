# Project Memory — Çoklu Müzik Enstrümanı Tespiti

## 1. Projenin amacı ve bağlamı
Bu proje bir derin öğrenme seçmeli dersi için geliştirilecektir. Ödev şartı CNN, DNN, RNN veya LSTM algoritmalarından en az birini kullanmak ve en az 10.000 veri örneğiyle çalışmaktır.

Amaç, bir MP3/WAV müzik dosyasında aynı anda bulunan farklı enstrümanları ve vokali tespit etmektir. Tek enstrüman sınıflandırması yerine multi-label classification yapılacaktır. Örneğin gitar, piyano, keman ve vokal aynı anda pozitif tahmin edilebilmelidir.

Proje ileride kapsamlı bir otomatik müzik transkripsiyonu sistemine dönüşebilir; ancak mevcut ders projesi gereksiz büyütülmemelidir.

**Türkçe proje adı:** Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı Tespiti ve Sınıflandırılması

**İngilizce proje adı:** Deep Learning Based Multi-Label Musical Instrument Recognition

## 2. İlk sürümün kapsamı
- Kullanıcı MP3 veya WAV dosyası yükler.
- Sistem şarkının tamamını analiz eder ve desteklenen enstrümanların tahmin skorlarını gösterir.
- Birden fazla enstrüman aynı anda tespit edilebilir.
- İsteğe bağlı olarak yaklaşık enstrüman aktivite zaman çizelgesi gösterilir.
- Ses kaynaklarını ayırma, nota çıkarma, MIDI ve tablature üretimi ilk sürüme dahil değildir.

## 3. Veri seti
**Tercih: OpenMIC-2018**
- 20.000 adet 10 saniyelik gerçek müzik kesiti.
- 20 sınıf, vokal dahil.
- Çoklu etiketli, karışık müzik kayıtları.
- Resmî kaynak: https://github.com/cosmir/openmic-2018
- Veri indirme: https://zenodo.org/records/1432913

Sınıflar (veri setindeki İngilizce isimleri): accordion, banjo, bass, cello, clarinet, cymbals, drums, flute, guitar, mallet_percussion, mandolin, organ, piano, saxophone, synthesizer, trombone, trumpet, ukulele, violin, voice.

**Önemli:** Etiketler kısmi olarak gözlemlenmiştir. Etiketi bilinmeyen sınıflar negatif kabul edilmemelidir. Eğitim ve değerlendirmede Y_mask kullanılmalıdır. Y_true içindeki yumuşak etiketlerin nasıl kullanılacağı veri seti dokümantasyonuna göre belirlenmelidir. Resmî train/test ayrımı korunmalı, validation eğitim kümesinden oluşturulmalıdır; aynı kaynağa ait örneklerin bölümler arasında sızması önlenmelidir.

NSynth alternatif olarak konuşuldu ancak ağırlıklı olarak tek nota kayıtlarından oluştuğu için gerçek karışık müzik analizi açısından OpenMIC tercih edildi. İndirmeden önce ham seslerin erişilebilirliği, lisans, dosya biçimleri ve sınıf dağılımları doğrulanmalıdır.

## 4. Teknik tercihler
| Bileşen | Tercih |
|---|---|
| Dil | Python |
| Model | Sıfırdan eğitilen 2D CNN |
| Framework | PyTorch |
| Ses işleme | Librosa / gerektiğinde torchaudio |
| Girdi özelliği | Log-Mel Spectrogram |
| Çıkış | 20 bağımsız sınıf logiti |
| Aktivasyon (çıkarım) | Sigmoid |
| Loss | Masked Binary Cross Entropy (BCEWithLogitsLoss) |
| Arayüz | Streamlit |
| Donanım | Windows 11, RTX 3070 Laptop GPU, 8 GB VRAM |

CNN, ödev şartını karşılar. Softmax kullanılmamalıdır çünkü sınıflar birbirini dışlamaz. BCEWithLogitsLoss kullanırken modelin çıkışına ayrıca sigmoid uygulanmamalıdır; sigmoid yalnızca tahmin aşamasında uygulanır.

Masked loss yaklaşımı: reduction='none' ile örnek ve sınıf başına loss hesaplanır, maske ile çarpılır ve bilinen etiket sayısına bölünür. Hiç bilinen etiketi olmayan batch için sıfıra bölme önlenir.

Örnekleme frekansı, Mel bant sayısı, FFT boyutu, hop length, batch size ve CNN katmanları henüz kesinleştirilmedi. Eğitim ve çıkarım aynı ön işleme ayarlarını kullanmalıdır. GPU belleğine göre batch size ayarlanabilir.

## 5. İşlem hattı
```text
MP3 / WAV
    -> Ses yükleme ve yeniden örnekleme
    -> 10 saniyelik kesitlere ayırma
    -> Log-Mel spektrogram
    -> 2D CNN
    -> Sigmoid (20 sınıf skoru)
    -> Kesit tahminlerini birleştirme
    -> Şarkı genelinde enstrüman listesi
    -> Opsiyonel zaman çizelgesi
```

Son kısa kesit için padding uygulanabilir. Şarkı düzeyinde skor birleştirme (max, top-k ortalaması veya benzeri) ve sınıf eşikleri validation sonuçlarına göre seçilmelidir. Basit ortalama, yalnızca kısa süre çalan enstrümanları gözden kaçırabilir; max ise yanlış pozitiflere duyarlı olabilir.

OpenMIC kesin aktivite başlangıç/bitiş zamanlarını etiketlemediği için zaman çizelgesi yalnızca kesit bazlı yaklaşık tahmindir; hassas nota veya aktivite tespiti olarak sunulmamalıdır.

## 6. Eğitim ve değerlendirme
- Veri setini incele, örnek sesleri ve spektrogramları görselleştir.
- Bilinen ve bilinmeyen etiketlerin dağılımını kontrol et.
- Basit CNN ile başlangıç modeli oluştur.
- Eğitim sırasında validation loss ve metrikleri takip et; en iyi checkpoint'i kaydet.
- Macro F1, Micro F1, mAP ve sınıf başına precision/recall/F1 raporla; bilinmeyen etiketleri değerlendirme dışında tut.
- Eşikleri validation üzerinde belirle, test kümesini model seçimi için kullanma.
- Model ağırlıkları, sınıf sırası, ön işleme ayarları ve eşikleri birlikte kaydet.
- Gerçek şarkılarda ayrıca nitel demo yap; demo sonuçlarını ölçülmüş test başarısıyla karıştırma.

## 7. Örnek uygulama çıktısı (temsili)
| Kaynak | Tahmin skoru |
|---|---:|
| Gitar | %98 |
| Piyano | %94 |
| Vokal | %97 |
| Keman | %89 |
| Davul | %8 |
| Flüt | %3 |

Bu değerler gerçek model sonuçları değildir. Bağımsız sigmoid skorlarının toplamının %100 olması gerekmez; skorlar kalibre edilmiş olasılık olmak zorunda değildir.

## 8. Uzun vadeli vizyon
1. **Instrument Recognition:** Şarkıdaki enstrümanları tespit et (mevcut ders projesi).
2. **Instrument Activity Detection:** Hangi enstrümanın ne zaman çaldığını daha hassas belirle.
3. **Music Source Separation:** Gitar, piyano, vokal vb. kaynakları bağımsız ses dosyalarına ayır.
4. **Automatic Music Transcription:** Her enstrümanın notalarını, başlangıç ve bitişlerini, sürelerini ve akorlarını çıkar.
5. **Music Notation & Tablature Generation:** Tempo, ritim, ölçü, nota kâğıdı, gitar tabları, MIDI ve potansiyel olarak MusicXML çıktıları üret.

Bu aşamalar ayrı problemler ve gerekirse ayrı modeller gerektirir. Enstrüman tespit modeli tek başına ses ayırma veya nota çıkarma yapamaz. Gitarda aynı nota farklı tel/perde kombinasyonlarıyla çalınabileceği için tablature üretimi ayrıca çözülmelidir.

## 9. Codex için çalışma yönergesi
- Bu belgeyi proje bağlamı olarak kullan; mevcut repo varsa önce yapısını incele.
- İlk aşamada yalnızca ders projesi kapsamına odaklan.
- Modüler bir yapı kur: veri hazırlama, model, eğitim, değerlendirme, inference ve arayüz birbirinden ayrılabilsin.
- Önce veri seti erişimini ve etiket yapısını doğrula, ardından çalışan küçük bir eğitim denemesi yap.
- Hazır önceden eğitilmiş bir modeli tek başına kullanmak yerine kendi CNN modelimizi eğitmek temel hedeftir.
- Büyük veri indirme ve uzun eğitim işlemlerinden önce kullanıcıya planı ve kaynak gereksinimlerini bildir.
- Henüz kod yazıldığı, veri indirildiği veya model eğitildiği varsayılmamalıdır. Bu belge fikir ve planlama aşamasını aktarır.
- Kesinleşmemiş hiperparametreler ve mimari ayrıntılar uygulama sırasında gerekçeli olarak seçilebilir.
