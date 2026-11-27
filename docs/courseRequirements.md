# Derin Öğrenmeye Giriş — proje ve rapor gereksinimleri

Bu kayıt, öğretim elemanının öğrenci tarafından aktarılan yönergesini ve bu yönergeyi müzik projesine uygulamak için önerilen deneyleri içerir. Dersin önceki proje notundaki veri büyüklüğü şartı en az 10.000 örnektir. Projenin konusu **Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı Tespiti ve Sınıflandırılması**. İlk teslimde kullanıcı bir MP3 veya WAV kaydını yükler ve sistem desteklenen enstrümanlar ile vokal için varlık tahminleri üretir. Nota, akor, ölçü, tablatür ve vokal melodisi çıkarımı gelecek çalışmaları oluşturur.

## Teslim düzeni

Kapakta öğrencinin adı ve soyadı, öğrenci numarası, dersin adı, Yeşim Hoca'nın tam adı ve proje konusu yer alacak. Öğrenci bilgileri, öğretim elemanının tam adı ve teslim tarihi henüz paylaşılmadı. Kapaktan sonra bölümler aşağıdaki sırayı izler. Kaynakça raporun en sonunda yer alır.

| Bölüm | Öğretim elemanının istediği içerik | Bu projede sunulacak karşılığı |
|---|---|---|
| 1. Planlama | Amaç, kapsam, hedefler, çözülecek problem ve seçim nedeni. Hedef kitle, faydalar, özgün değer. Teknoloji, donanım, yazılım, insan kaynağı ve altyapı. Tek kişilik projede de iş paketleri, görev dağılımı, Gantt şeması ve literatür taraması. | Aynı anda duyulan enstrümanları tespit etme ihtiyacı. Veri inceleme, ön işleme, eğitim, değerlendirme, arayüz ve raporlama paketleri. Takvim kesinleşince her pakete süre ve sorumlu atanacak. |
| 2. Analiz | İhtiyaçlar, işlevsel ve işlevsel olmayan gereksinimler, roller, kullanım senaryoları, girdiler ve çıktılar, iş kuralları ve kısıtlar. Kullanım senaryosu, aktivite ve veri akış diyagramları. Veri seti açıklaması ve örnekleri. | Ses yükleyen kullanıcının adımları, kabul edilen dosya türleri, aynı kesitte birden çok pozitif etiket, örnek sesin log-Mel gösterimi ve karşılık gelen etiketler. Veri sayıları ve temizleme tablosu bu bölüme girer. |
| 3. Tasarım | Sistem mimarisi, modüller ve ilişkiler. Dil, teknoloji, kütüphane, framework, algoritma ve varsa veritabanı yönetim sistemi için gerekçeler. Projenin niteliğine göre sınıf, sıralama, bileşen ve mimari diyagramları. Veritabanı için ER diyagramı, tablolar, birincil ve yabancı anahtarlar ve ilişkiler. Değerlendirme metrikleri. Arayüz varsa ekran tasarımları ve prototipleri. | Ses okuma, kesitleme, ortak ön işleme, tahmin ve sonuç gösterme akışı. Modelin eğitim ve çıkarım girdileri. Streamlit ekran taslağı. Dosya tabanlı saklama seçilirse bu kararın gerekçesi ve ses anahtarı ile etiketlerin eşleşmesi açıklanacak. |
| 4. Gerçekleştirim | Önce performans metrikleri, sonuçlar ve grafikler, ardından ayrıntılı yorum. Kullanılan dil, çalışma ortamı ve çalışan projenin tüm kodları bu bölümde yer alır. | Deney koşulları, ROC eğrileri, karışıklık matrisleri, CNN sonuçları ve sınıf bazında hatalar. Sonrasında gerçek yazılım sürümleri, donanım ve teslim edilen kod. |

## Model ve değerlendirme kararları

Yönerge, zamansal veride RNN ve LSTM karşılaştırması, görüntü işlemede CNN sonuçları istiyor. Sınıflandırma için sunumda ve raporda ROC eğrileri ve karışıklık matrisi gibi grafikler bulunmalı. Regresyon projelerinde tahmin grafikleri isteniyor. Bu projenin görevi çok etiketli sınıflandırmadır.

**Proje kararı.** Ses işleme için yönergede ayrı bir algoritma şartı belirtilmiyor. Her 10 saniyelik ses kesitinin log-Mel spektrogramını 2D CNN ve LSTM ile işleyip kesit düzeyinde enstrüman ve vokal varlığını tahmin edeceğiz. Proje deneyi her iki mimariyi sıfırdan ve özdenetimli ön eğitimle karşılaştırır. Yönergedeki basit RNN–LSTM kıyasının sese uygulanıp uygulanmadığı açık değildir.

**Öğrenme yaklaşımı** kısmi etiketlerle denetimli öğrenmedir. Log-Mel dönüşümünü ekip belirler. Model eğitim sırasında bu temsildeki ayırt edici örüntüleri öğrenir. Kayıp ve değerlendirme yalnızca ilgili enstrüman için bilinen etiketleri kullanır. Etiketlerdeki uzlaşma skorunun eğitim ve ikili değerlendirmede nasıl kullanılacağı deneyden önce kayda geçirilir.

**Sonuç tabloları** her deney için macro F1, micro F1, mAP ve sınıf bazında precision, recall, F1 ile bilinen örnek sayısını içerecek. Her enstrüman ve vokal için bilinen etiketlerle ayrı bir ROC eğrisi ve AUC değeri hesaplanacak. Pozitif veya negatif örneğin bulunmadığı sınıfta AUC tanımsız olarak işaretlenecek. Her sınıf için 2 × 2 karışıklık matrisi gösterilecek. Karar eşikleri doğrulama verisiyle seçilecek, son testte sabit tutulacak. Tam şarkı demosu kesit bazlı test sonuçlarından ayrı sunulacak.

## Sunum ve rapor için tutulacak kayıtlar

| Aşama | Deney sırasında kaydedilecek kanıt |
|---|---|
| Edinim | Veri seti adı ve sürümü, yazarlar, indirme adresi, DOI, lisans, indirme tarihi, arşiv dosyası ve doğrulanan sağlama toplamı. |
| Denetim ve temizlik | Her denetim için girişteki kesit sayısı, saptanan sorun, uygulanan işlem, benzersiz çıkarılan kesit sayısı, kalan sayı ve başlangıca göre kalan yüzde. Aynı kesitte birden çok hata varsa toplam çıkarmada bir kez sayılır. Sıfır çıkarma da ölçüm sonucu olarak kaydedilir. |
| Etiketler | Her sınıf ve veri bölümü için pozitif, negatif ve bilinmeyen kesit sayısı. Pozitif oranının paydası bilinen etiketler, bilinmeyen oranının paydası bölümdeki tüm kesitlerdir. Bir kesit birden fazla sınıfta sayılabilir. Etiket maskeleme ile kesit çıkarma ayrı kaydedilir. |
| Veri bölme | Eğitim, doğrulama ve test kesit sayıları ve yüzdeleri. Doğrulama seçim yöntemi, kullanılan rastgelelik tohumu ve bölümler arası kaynak çakışma kontrolü. |
| Eğitim ve test | Kod sürümü, ortam, hiperparametreler, kayıp ve metrik geçmişi, en iyi kontrol noktası, eşikler, sonuç tabloları ve grafiklerin üretildiği deney. |

Rapor her iddia için dayanağı belirtir. Yayın istatistikleri kaynak gösterilerek aktarılır. Yerel temizlik, öğrenilen model başarısı ve süre gibi deney bulguları ancak ölçüm kaydıyla raporlanır.

## Kaynakça için başlangıç kayıtları

- Humphrey, E. J., Durand, S. ve McFee, B. (2018). *OpenMIC-2018: An Open Data-set for Multiple Instrument Recognition*. ISMIR. [Makale](https://brianmcfee.net/papers/ismir2018_openmic.pdf)
- OpenMIC-2018, v1.0.0. Veri dağıtımı, arşiv ve lisans bilgileri. DOI 10.5281/zenodo.1432913. [Zenodo kaydı](https://zenodo.org/records/1432913)
- OpenMIC-2018 proje deposu. Veri yapısı, sınıf eşlemesi ve örnek deney. [Yazarların deposu](https://github.com/cosmir/openmic-2018)
