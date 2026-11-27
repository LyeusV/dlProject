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
