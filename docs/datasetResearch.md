# Enstrüman ve vokal tespiti için veri seti seçimi

**Ders projesi için OpenMIC-2018 ile ilerlemeyi öneriyorum.** Kullanıcının sorusu “Bu kayıtta hangi enstrümanlar ve vokal duyuluyor?” OpenMIC'te dinleyiciler bu soruyu gerçek müzikten alınan 10 saniyelik kesitler için yanıtlamış. Vokal dahil 20 sınıf ve 20.000 kesit var. Böylece 10.000 örnek şartı için kayıtları yapay biçimde çoğaltmak gerekmiyor. [OpenMIC makalesi](https://brianmcfee.net/papers/ismir2018_openmic.pdf)

## Üç veri setinin projedeki yeri

| Veri seti | Örnek ve etiket | Projedeki karşılığı |
|---|---|---|
| OpenMIC-2018 | 20.000 kesit. Dinleyiciler belirli enstrümanların varlığını veya yokluğunu işaretlemiş. Yerel sınıf sayımları ve etiket eşikleri [veri denetiminde](datasetAudit.md) yer alıyor. | Kesit düzeyinde eğitim ve ölçüm için ilk tercih. 2,6 GB arşivde OGG sesleri, etiketler ve eğitim/test listeleri birlikte geliyor. [Makale](https://brianmcfee.net/papers/ismir2018_openmic.pdf) · [Arşiv](https://zenodo.org/records/1432913) |
| MTG-Jamendo | Enstrüman alt kümesinde 25.135 tam kayıt ve bölme öncesinde 41 etiket var. Vokal de etiketler arasında. Etiketleri parçayı yükleyen kişi veriyor. | Tam şarkı düzeyinde alternatif. Piyano yalnızca son nakaratta çalıyorsa şarkının piyano etiketi giriş bölümünü eğitmek için yanıltıcı olur. [Resmî depo](https://github.com/MTG/mtg-jamendo-dataset) · [Makale](https://repositori.upf.edu/bitstream/handle/10230/42015/bogdanov_ICML2019__Jamendo.pdf) |
| Slakh2100 | MIDI'den üretilmiş 2.100 enstrümantal miks, ayrı enstrüman sesleri ve zamanla hizalı MIDI içeriyor. | Gelecekte enstrüman bazında nota başlangıcı ve süresi çalışmak için aday. Gerçek şarkı vokali için ayrıca veri gerekir. [Slakh2100-redux](https://zenodo.org/records/4599666) |

## İlk sürümün geliştirme sırası

Yerel denetimde resmî eğitim ve test arasında ortak kaynak parça bulunmadı. Bir sanatçı kimliği iki kümede de görülüyor. Ayrıntılar [veri denetiminde](datasetAudit.md) yer alıyor. 14.915 eğitim kesitinin yaklaşık yüzde 15'ini sanatçı bazında doğrulamaya ayırınca eğitim için yaklaşık 12.700 kesit kalır. 5.085 test kesiti final ölçümüne saklanabilir. [Yazarların örnek çalışması](https://github.com/cosmir/openmic-2018/blob/master/examples/modeling-baseline.ipynb)

1. **Veriyi denetle.** Arşiv indirildikten sonra birkaç OGG kesitini dinle, dosya anahtarlarını etiketlerle eşleştir. Her sınıf için bilinen pozitif, bilinen negatif ve bilinmeyen etiketleri say. Dağıtımın lisansı CC BY 4.0. Demoda ses kullanırken ilgili kaydın metadata dosyasındaki lisansını kontrol et. [Arşiv ve lisans bilgileri](https://zenodo.org/records/1432913)
2. **Küçük bir eğitim denemesi yap.** Eğitim listesinden kaynak kaydı çakışmayacak biçimde doğrulama kümesi ayır. Log-Mel spektrogramını girdi alan küçük bir PyTorch 2D CNN, her kesit için 20 bağımsız skor üretsin. Eğitim kaybına ve ölçümlere yalnızca etiketi bilinen sınıfları kat. Böylece örneğin gitarı doğrulanan bir kesit, piyano hakkında bilgi yokken modele “piyano yok” öğretmez.
3. **Kesit başarısını ölç.** Karar eşiklerini doğrulama verisiyle seç. Son modeli yayımlanan test listesinde sınıf başına precision, recall ve F1 ile değerlendir. Macro F1 ve mAP raporla. Vokalin ve az örnekli enstrümanların sonucunu ayrı göster.
4. **Tam kayıt demosunu bağla.** MP3/WAV dosyasını aynı ön işlemeyle kesitlere ayır. Her kesitin başlangıç zamanını ve sınıf skorlarını sakla. Streamlit bu çıktılardan kayıt genelinde tahmin edilen enstrümanları göstersin. Seyrek duyulan bir enstrüman için en yüksek birkaç kesit skorunun ortalamasını dene. OpenMIC'in ölçtüğü başarı kesit düzeyindedir. Tam şarkı başarısını sayısallaştırmak için ayrıca tam şarkı etiketleri gerekir.

**Genişleme noktası:** Ses okuma ve zaman damgalı kesit üretimini modelden, modeli de arayüzden ayrı tutmak yeterli. İleride aynı ses ve zaman bilgisi, nota yüksekliği ve sürelerini tahmin eden ayrı bir modele verilebilir. Akor, ölçü, vokal melodisi ve gitarın tel/perde seçimi için ayrıca uygun referanslar gerekir. Bu dönemin teslimi, enstrüman ve vokal varlığını ölçebilen model ile onun demosudur.

Bu araştırma yayımlanan verilere ve belgelere dayanıyor. Yerel ses ve etiket denetimi ilk uygulama adımıdır.

## NSynth değerlendirmesi

NSynth, tek nota düzeyinde perde ve tını çalışmaları için 305.979 örnek içeriyor. Ders projesinde ise gerçek müzik kesitlerinde birden fazla enstrüman ve vokal birlikte duyulabiliyor. Bu nedenle ana veri seti olarak OpenMIC-2018 seçildi. [NSynth veri açıklaması](https://magenta.tensorflow.org/datasets/nsynth) · [OpenMIC veri incelemesi](datasetAudit.md)
