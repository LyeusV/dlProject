# OpenMIC-2018 veri incelemesi

**Derin Öğrenmeye Giriş · Analiz bölümü için çalışma notu**

Örnek birimi 10 saniyelik müzik kesitidir. İnsanların bir kesitte duydukları enstrüman ve vokal için verdiği yanıtlar, denetimli ve çok etiketli bir sınıflandırma problemi tanımlar. Kısmi etiketleme nedeniyle her kesitte yalnızca bazı sınıflar hakkında yargı vardır. Aşağıdaki sayılar indirilen v1.0.0 arşivindeki etiket dosyalarından hesaplandı. [OpenMIC-2018 veri arşivi](https://zenodo.org/records/1432913)

## Veri hazırlama ve sayım birimleri

| İncelenen veri | İşlem öncesi | İşlem veya kontrol | İnceleme sonucu |
|---|---:|---|---:|
| Bireysel yanıt CSV’si | 233.944 satır | Yanıt alanı sayımı | 107.870 var, 126.073 yok, 1 boş |
| Birleştirilmiş etiket CSV’si | 41.534 satır | Benzersiz kesit anahtarı ve sınıf çiftlerini sayma | 41.268 çift, 266 ek satır |
| NPZ etiket matrisi | 400.000 hücre | `Y_mask` ile gözlenmiş hücreleri seçme | 41.268 bilinen (%10,32), 358.732 bilinmeyen (%89,68) |
| Kesitler | 20.000 | En az bir gözlenmiş etiketi olan kesitleri sayma | 20.000 (%100) |

Aynı çift için birden çok CSV satırı bulunabiliyor. Resmî NPZ her kesit ve sınıf için tek bir hedef sunduğu için sınıf sayımında bu matrisi kullandık. Maskesi açık hücreleri, yazarların örneğindeki `Y_true >= 0.5` kuralıyla var veya yok olarak saydık. Bilinen etiketlerin hiçbirinde tam 0,5 değeri yoktu. Maskesi kapalı tüm hücrelerdeki 0,5 değeri etiket eksikliğine karşılık geliyor. Ham dosyalarda değişiklik ve kesit silme işlemi yapılmadı. [Yazarların etiket işleme örneği](https://github.com/cosmir/openmic-2018/blob/master/examples/modeling-baseline.ipynb)

Ek satırlar 244 farklı kesit-sınıf çiftinde toplandı. Bunlardan 15'inde aynı çiftin CSV satırları 0,5 eşiğinin iki tarafına düşüyor. Resmî NPZ matrisini kullanmak bu çiftlerin eğitimde tekrar tekrar sayılmasını önler. Kesitlerin 8.476'sında yalnızca bir sınıf etiketli. Ortalama kesit başına 2,06 bilinen etiket düşüyor.

## Eğitim ve test bölümlerinin denetimi

| Resmî bölüm | Kesit | Tüm kesitlere oranı | Var | Yok | Bilinmeyen |
|---|---:|---:|---:|---:|---:|
| Eğitim havuzu | 14.915 | %74,575 | 13.097 | 17.649 | 267.554 |
| Test | 5.085 | %25,425 | 4.517 | 6.005 | 91.178 |

İki bölümün birleşimi NPZ'deki 20.000 benzersiz kesiti kapsıyor. Kaynak parça kimliklerinde ve kesit anahtarlarında bölümler arası çakışma sıfır. Metadata 6.827 farklı sanatçı kimliği içeriyor. Eğitim havuzunda 5.119, testte 1.709 farklı sanatçı kimliği var. Yazarların bölümler için belirttiği sanatçı ayrıklığını metadata ile sınadığımızda tek istisna bulduk. Christian Cummings (kimlik 15155) eğitimde üç, testte bir kayıtla yer alıyor. İlgili test kesiti `074658_372480`. Eğitim öncesinde tam sanatçı ayrıklığı istenirse üç eğitim kaydını o deneyin dışında bırakıp ayrı bir satırda raporlamak mümkün. Doğrulama kümesi ayrılırken aynı sanatçıya ait parçalar birlikte tutulmalı.

## Sınıflara göre gözlenen etiketler

Kapsama her sınıf için bilinen etiket sayısının 20.000 kesite oranıdır. Son sütun, yalnızca o sınıf için değerlendirilen kesitler içindeki pozitif oranıdır. Örneğin 988 kesitte vokal varlığı işaretlenmiş ve 18.436 kesitte vokal hakkında etiket bulunmuyor. Bu dağılımdan tüm arşivde vokal duyulan kesitlerin oranı çıkarılamaz.

| Sınıf | Var | Yok | Bilinmeyen | Kapsama (%) | Bilinenler içinde var (%) |
|---|---:|---:|---:|---:|---:|
| accordion | 489 | 1.582 | 17.929 | 10,36 | 23,61 |
| banjo | 732 | 1.486 | 17.782 | 11,09 | 33,00 |
| bass | 549 | 1.339 | 18.112 | 9,44 | 29,08 |
| cello | 824 | 1.125 | 18.051 | 9,74 | 42,28 |
| clarinet | 533 | 1.852 | 17.615 | 11,93 | 22,35 |
| cymbals | 1.111 | 624 | 18.265 | 8,68 | 64,03 |
| drums | 1.106 | 641 | 18.253 | 8,73 | 63,31 |
| flute | 647 | 1.437 | 17.916 | 10,42 | 31,05 |
| guitar | 1.138 | 512 | 18.350 | 8,25 | 68,97 |
| mallet_percussion | 733 | 1.069 | 18.198 | 9,01 | 40,68 |
| mandolin | 845 | 1.619 | 17.536 | 12,32 | 34,29 |
| organ | 603 | 1.287 | 18.110 | 9,45 | 31,90 |
| piano | 1.170 | 550 | 18.280 | 8,60 | 68,02 |
| saxophone | 1.135 | 1.230 | 17.635 | 11,82 | 47,99 |
| synthesizer | 1.091 | 511 | 18.398 | 8,01 | 68,10 |
| trombone | 863 | 1.897 | 17.240 | 13,80 | 31,27 |
| trumpet | 1.146 | 1.770 | 17.084 | 14,58 | 39,30 |
| ukulele | 738 | 1.687 | 17.575 | 12,13 | 30,43 |
| violin | 1.173 | 860 | 17.967 | 10,16 | 57,70 |
| voice | 988 | 576 | 18.436 | 7,82 | 63,17 |
| **Tüm kesit-sınıf çiftleri** | **17.614** | **23.654** | **358.732** | **10,32** | **42,68** |

2.982 kesitte en az iki sınıf pozitif etiketlenmiş (%14,91). Bu kesitler çok etiketli öğrenmeye doğrudan örnek sağlar. Hiç pozitif etiketi bulunmayan 6.155 kesit de bilinen negatif yargılar içeriyor. Bu kesitlerin tamamını sessiz saymak veya silmek, eldeki gözlemin ötesine geçer.

## Raporda kullanılabilecek örnek

`000046_3840` kesitinin birleştirilmiş etiket CSV’sinde klarnet için 0,17105, flüt ve trompet için 0 değerleri yer alıyor. Bu üç yargı resmî eşik kuralıyla negatif sayılır. Kesit anahtarı ile aynı sesin hangi sınıflarda değerlendirildiği izlenebilir. Eğitimde kayıp ve testte metrikler yalnızca gözlenmiş hücreler üzerinden hesaplanacak. Log-Mel dönüşümü ön işleme tercihidir. Modellerin bu gösterimden hangi örüntüleri öğrendiği eğitim ve deney sonuçları elde edildiğinde anlatılacak.

## Kaynakça

1. Humphrey, E. J., Durand, S. ve McFee, B. (2018). *OpenMIC-2018: An Open Dataset for Multiple Instrument Recognition*. ISMIR 2018. [Makale](https://brianmcfee.net/papers/ismir2018_openmic.pdf)
2. Humphrey, E. J., Durand, S. ve McFee, B. (2018). *OpenMIC-2018*, v1.0.0. Zenodo. DOI 10.5281/zenodo.1432913. [Veri seti, indirme ve lisans bilgileri](https://zenodo.org/records/1432913)
3. OpenMIC geliştiricileri. *OpenMIC-2018 baseline model tutorial*. [Etiket maskesi, sınıf sırası ve bölümleme](https://github.com/cosmir/openmic-2018/blob/master/examples/modeling-baseline.ipynb)

## Eğitim için sütun seçimi

Analiz birimi bir ses kesitidir. Metadata CSV başlığındaki alanları şu şekilde kullanacağız.

| Kullanım | Alanlar |
|---|---|
| Ses, bölüm ve hedef satırını eşleştirme | `sample_key` |
| Sanatçı ve kaynak parça çakışmasını denetleme | `artist_id`, `track_id` |
| Kesitin kaynak parçadaki başlangıcını izleme | `start_time` |
| Eğitim tablosundan çıkarılan albüm ve sanatçı bilgileri | `album_id`, `album_title`, `album_url`, `artist_name`, `artist_url`, `artist_website` |
| Kaynakta saklanan lisans ve hak bilgileri | `license_image_file`, `license_image_file_large`, `license_parent_id`, `license_title`, `license_url`, `track_copyright_c`, `track_copyright_p` |
| Eğitim tablosundan çıkarılan açıklama ve içerik bilgileri | `tags`, `track_title`, `track_comments`, `track_composer`, `track_explicit`, `track_explicit_notes`, `track_genres`, `track_information`, `track_instrumental`, `track_language_code`, `track_lyricist`, `track_publisher` |
| Eğitim tablosundan çıkarılan teknik, katalog ve kullanım bilgileri | `track_bit_rate`, `track_date_created`, `track_date_recorded`, `track_disc_number`, `track_duration`, `track_favorites`, `track_file`, `track_image_file`, `track_interest`, `track_listens`, `track_number`, `track_url` |

Bireysel yanıt dosyasındaki `sample_key, worker_id, worker_trust, channel, instrument, response` ve toplu yanıt dosyasındaki `sample_key, instrument, relevance, num_responses` etiketlerin kaynağını denetlemeye yarar. Eğitim örneği hazırlanırken kesit anahtarıyla ses dosyası ve resmî NPZ satırı eşleştirilecek. Model girdisi sesten hesaplanan log-Mel dizisi olacak. Hedefler için sınıf sırasını class-map.json belirleyecek. Bilinen hücrelerde Y_true >= 0.5 pozitif, daha küçük değer negatif kabul edilecek. Y_mask kapalıysa o hücre kayıp ve metrik hesabı dışında kalacak.
## Sütun rehberi

🎧 Model girdisi · 🎯 Öğrenme hedefi ve maske · 🔑 Eşleştirme · 🔍 Denetim · ➖ Eğitim dışında

| Kaynak | Alan | Karar |
|---|---|---|
| Ses | 🎧 10 saniyelik kesit | RNN ve LSTM için zaman sıralı log-Mel girdisi üretilecek. |
| NPZ | 🎯 `Y_true` | 20.000 × 20 uzlaşma skoru. Bilinen hücrelerde 0,5 ve üzeri pozitif hedef. |
| NPZ | 🎯 `Y_mask` | 20.000 × 20 gözlem işareti. Bilinmeyenleri kayıp ve metriklerden çıkarır. |
| NPZ | 🔑 `sample_key` | 20.000 ses ve etiket satırını eşleştirir. |
| NPZ | ➖ `X` | 20.000 × 10 × 128 hazır VGGish özelliği. Bu deneyde iki modelin ortak girdisi özgün sesten üretilecek. |
| class-map.json | 🔑 Sınıf adı ve indeksi | 20 hedef sütununun anlamını belirler. Gitar 8, piyano 12, vokal 19 numaralı sütundadır. |
| Resmî bölüm listeleri | 🔑 Başlıksız kesit anahtarı | Eğitim havuzunu ve ayrılmış testi tanımlar. |

### Metadata dosyasının 41 sütunu

| Sütun | Açıklama | Kullanım |
|---|---|---|
| `track_id` | Parça kimliği | 🔍 Parça tekrarını denetleme |
| `album_id` | Albüm kimliği | ➖ |
| `album_title` | Albüm adı | ➖ |
| `album_url` | Albüm bağlantısı | ➖ |
| `artist_id` | Sanatçı kimliği | 🔍 Bölümleme |
| `artist_name` | Sanatçı adı | ➖ |
| `artist_url` | Sanatçı sayfası | ➖ |
| `artist_website` | Sanatçı sitesi | ➖ |
| `license_image_file` | Lisans görseli | ➖ |
| `license_image_file_large` | Büyük lisans görseli | ➖ |
| `license_parent_id` | Üst lisans kimliği | ➖ |
| `license_title` | Lisans adı | ➖ |
| `license_url` | Lisans bağlantısı | ➖ |
| `tags` | Katalog etiketleri | ➖ |
| `track_bit_rate` | Kaynak kaydın bit hızı | ➖ |
| `track_comments` | Parça yorumları | ➖ |
| `track_composer` | Besteci | ➖ |
| `track_copyright_c` | Telif bilgisi | ➖ |
| `track_copyright_p` | Fonogram hakları | ➖ |
| `track_date_created` | Katalog kaydının oluşturulma tarihi | ➖ |
| `track_date_recorded` | Kayıt tarihi | ➖ |
| `track_disc_number` | Disk numarası | ➖ |
| `track_duration` | Kaynak parçanın süresi | ➖ |
| `track_explicit` | İçerik uyarısı | ➖ |
| `track_explicit_notes` | İçerik uyarısı açıklaması | ➖ |
| `track_favorites` | Favorilere eklenme sayısı | ➖ |
| `track_file` | Kaynak dosya adı | ➖ |
| `track_genres` | Müzik türleri | ➖ |
| `track_image_file` | Parça görseli | ➖ |
| `track_information` | Parça açıklaması | ➖ |
| `track_instrumental` | Enstrümantal kayıt işareti | ➖ |
| `track_interest` | İlgi göstergesi | ➖ |
| `track_language_code` | Dil kodu | ➖ |
| `track_listens` | Dinlenme sayısı | ➖ |
| `track_lyricist` | Söz yazarı | ➖ |
| `track_number` | Albümdeki sıra | ➖ |
| `track_publisher` | Yayımcı | ➖ |
| `track_title` | Parça adı | ➖ |
| `track_url` | Parça bağlantısı | ➖ |
| `sample_key` | Kesit anahtarı | 🔑 Ses ve etiket eşleştirme |
| `start_time` | Kaynak parçada başlangıç zamanı | 🔍 Kesitin yerini izleme |

Kimliklerin sayısal büyüklüğü müzikal anlam taşımaz. Tür, başlık, katalog etiketleri ve enstrümantal kayıt işareti cevaba ipucu verebilir. Dinlenme ve beğeni sayıları dinleyici davranışını ölçer. Dosya kalitesini kontrol ederken orijinal şarkının katalog bilgisi yerine kesitin ölçülen süresi, kanal sayısı ve örnekleme hızı kullanılır. Lisans ve atıf alanları kaynak arşivinde korunur.

### Etiket CSV’lerindeki tüm sütunlar

| Dosya | Sütun | Kullanım |
|---|---|---|
| Bireysel | 🔑 `sample_key` | Yanıtı kesitle eşleştirir. |
| Bireysel | 🔍 `worker_id` | Yanıt veren kişiyi ayırt eder. |
| Bireysel | 🔍 `worker_trust` | Yanıt verenin güven puanını gösterir. |
| Bireysel | 🔍 `channel` | Yanıtın toplandığı kanalı belirtir. |
| Bireysel | 🔍 `instrument` | Hangi sınıfın sorulduğunu gösterir. |
| Bireysel | 🔍 `response` | Bir kişinin yanıtını verir. |
| Birleştirilmiş | 🔑 `sample_key` | Yargıyı kesitle eşleştirir. |
| Birleştirilmiş | 🔍 `instrument` | Yargının ait olduğu sınıfı gösterir. |
| Birleştirilmiş | 🔍 `relevance` | Dinleyici yanıtlarından elde edilen varlık skorunu verir. |
| Birleştirilmiş | 🔍 `num_responses` | Yargıya katkı veren yanıt sayısını gösterir. |

Bu dosyalar etiketlerin nasıl oluştuğunu incelemek içindir. Her yanıtı ayrı eğitim örneği yapmak çok yanıt verilen kesitleri fazladan ağırlıklandırır. Eğitim hedefleri NPZ’den okunarak yukarıda ölçülen yinelenen CSV satırlarının etkisi önlenir.

### Gerçek bir eğitim örneği

Eğitim listesindeki `001383_134400` kesitinde toplu etiketler gitar 1, flüt 0 ve klarnet 0 olarak kayıtlıdır. Piyano için yargı bulunmaz. Modelin bu kesitteki hatası hesaplanırken gitar, flüt ve klarnet tahminleri puanlanır. Bu etiketler kesitin tamamına aittir. Gitarın hangi saniyede çaldığı veya ayrı gitar kanalı verilmez.

### Sanatçı neden raporda geçiyor?

Aynı sanatçının gitar ve piyano kayıtları eğitimde birlikte bulunabilir. Her biri kendi sesi ve etiketleriyle öğrenmeye katkı verir. Sanatçı kimliği listeleri hazırlarken kayıtları birlikte tutmak için kullanılır. Böylece doğrulama skoru, eğitimde karşılaşılmayan sanatçılardaki başarıyı ölçer. Benzer kayıt koşullarının skoru etkileyebilmesi bu tercihin gerekçesidir. Bu etkinin büyüklüğünü ölçmedik. Resmî testte de bulunan tek sanatçının eğitim havuzundaki üç kesiti bu deneyin dışında tutuldu. Kaynak sesler arşivde duruyor.

