"""Build docs/reports/projectReport.docx, and with --pdf also the PDF, from the recorded results and project source code."""
import json
import re
import sys

from src.data.prepareFeatures import ROOT
from src.report.reportKit import Report, finish

FIG = ROOT / "docs/reports/figures"
OUT = ROOT / "docs/reports/projectReport.docx"
TR = {"guitar": "Gitar", "piano": "Piyano", "violin": "Keman", "voice": "Vokal"}
REFERENCES = dict(
    openmic="Humphrey, E. J., Durand, S. ve McFee, B. (2018). OpenMIC-2018: An open data-set for multiple instrument recognition. Proceedings of the 19th International Society for Music Information Retrieval Conference (ISMIR), 438-444.",
    zenodo="Humphrey, E. J., Durand, S. ve McFee, B. (2018). OpenMIC-2018 (v1.0.0) [Veri seti]. Zenodo. https://doi.org/10.5281/zenodo.1432913",
    bosch="Bosch, J. J., Janer, J., Fuhrmann, F. ve Herrera, P. (2012). A comparison of sound segregation techniques for predominant instrument recognition in musical audio signals. Proceedings of the 13th International Society for Music Information Retrieval Conference (ISMIR), 559-564.",
    han="Han, Y., Kim, J. ve Lee, K. (2017). Deep convolutional neural networks for predominant instrument recognition in polyphonic music. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 25(1), 208-221. https://doi.org/10.1109/TASLP.2016.2632307",
    gururani="Gururani, S., Sharma, M. ve Lerch, A. (2019). An attention mechanism for musical instrument recognition. Proceedings of the 20th International Society for Music Information Retrieval Conference (ISMIR), 83-90. https://arxiv.org/abs/1907.04294",
    hershey="Hershey, S., Chaudhuri, S., Ellis, D. P. W., Gemmeke, J. F., Jansen, A., Moore, R. C. ve diğerleri (2017). CNN architectures for large-scale audio classification. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 131-135. https://doi.org/10.1109/ICASSP.2017.7952132",
    gemmeke="Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M. ve Ritter, M. (2017). Audio Set: An ontology and human-labeled dataset for audio events. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 776-780. https://doi.org/10.1109/ICASSP.2017.7952261",
    kong="Kong, Q., Cao, Y., Iqbal, T., Wang, Y., Wang, W. ve Plumbley, M. D. (2020). PANNs: Large-scale pretrained audio neural networks for audio pattern recognition. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 28, 2880-2894. https://doi.org/10.1109/TASLP.2020.3030497",
    mcfee="McFee, B., Salamon, J. ve Bello, J. P. (2018). Adaptive pooling operators for weakly labeled sound event detection. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 26(11), 2180-2193. https://doi.org/10.1109/TASLP.2018.2858559",
    dokuz="Dokuz, Y. ve Tüfekci, Z. (2020). LSTM hiperparametrelerinin ses tanıma performansına olan etkilerinin araştırılması. Avrupa Bilim ve Teknoloji Dergisi, Özel Sayı, 161-168. https://doi.org/10.31590/ejosat.araconf21",
    elman="Elman, J. L. (1990). Finding structure in time. Cognitive Science, 14(2), 179-211. https://doi.org/10.1207/s15516709cog1402_1",
    lstm="Hochreiter, S. ve Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735",
    schuster="Schuster, M. ve Paliwal, K. K. (1997). Bidirectional recurrent neural networks. IEEE Transactions on Signal Processing, 45(11), 2673-2681. https://doi.org/10.1109/78.650093",
    park="Park, D. S., Chan, W., Zhang, Y., Chiu, C.-C., Zoph, B., Cubuk, E. D. ve Le, Q. V. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. Interspeech 2019, 2613-2617. https://doi.org/10.21437/Interspeech.2019-2680",
    fma="Defferrard, M., Benzi, K., Vandergheynst, P. ve Bresson, X. (2017). FMA: A dataset for music analysis. Proceedings of the 18th International Society for Music Information Retrieval Conference (ISMIR). https://arxiv.org/abs/1612.01840",
    batchnorm="Ioffe, S. ve Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. https://arxiv.org/abs/1502.03167",
    layernorm="Ba, J. L., Kiros, J. R. ve Hinton, G. E. (2016). Layer normalization. https://arxiv.org/abs/1607.06450",
    adamw="Loshchilov, I. ve Hutter, F. (2019). Decoupled weight decay regularization. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1711.05101",
    sgdr="Loshchilov, I. ve Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1608.03983",
    pytorch="Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G. ve diğerleri (2019). PyTorch: An imperative style, high-performance deep learning library. Advances in Neural Information Processing Systems (NeurIPS). https://arxiv.org/abs/1912.01703",
    numpy="Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P. ve diğerleri (2020). Array programming with NumPy. Nature, 585, 357-362. https://doi.org/10.1038/s41586-020-2649-2",
    scipy="Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T. ve diğerleri (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. Nature Methods, 17, 261-272. https://doi.org/10.1038/s41592-019-0686-2",
    roc="Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861-874. https://doi.org/10.1016/j.patrec.2005.10.010",
)


def rows_of(path, section, columns):
    """Read selected columns of the first Markdown table after a heading, with Turkish decimals and class names."""
    text = (ROOT / path).read_text(encoding="utf8")
    lines = text[text.index(section):].splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("|"))
    rows = []
    for line in lines[first + 2:]:
        if not line.startswith("|"): break
        cells = [cell.strip().replace("*", "") for cell in line.strip("|").split("|")]
        rows.append([re.sub(r"^(\d+)\.(\d{4})$", r"\1,\2", TR.get(cells[c], {"CNN": "2D CNN"}.get(cells[c], cells[c]))) for c in columns])
    return rows


def planning(r):
    r.h1("1. Planlama")
    r.h2("1.1. Projenin Konusu ve Amacı")
    r.p("Bu projede, bir müzik kaydında gitar, piyano, keman ve vokal bulunup bulunmadığını tahmin eden bir derin öğrenme sistemi geliştirilmiştir. Bir kayıtta aynı anda birden fazla ses kaynağı duyulabildiği için problem multi-label classification olarak ele alınmıştır. Sistem her kaynak için birbirinden bağımsız bir skor üretmekte ve bu skoru validation verisiyle belirlenmiş threshold değeriyle karşılaştırarak var veya yok kararı vermektedir.",
        "Projenin amacı, aynı ses temsili üzerinde sıfırdan eğitilen RNN, LSTM ve 2D CNN mimarilerinin başarımını karşılaştırmak ve en başarılı modeli kullanıcının kendi ses dosyasıyla deneyebileceği bir web arayüzünde sunmaktır.")
    r.h2("1.2. Problem Tanımı ve Seçilme Nedeni")
    r.p("Müzik kayıtlarının büyük bölümünde birden fazla enstrüman birlikte çalmaktadır. Seslerin aynı anda duyulması, enstrümanların frekans bileşenlerinin üst üste binmesine yol açmakta ve kaynakların ayırt edilmesini zorlaştırmaktadır. Tek enstrümanlı kayıtlarla eğitilen bir sınıflandırıcı bu durumu temsil etmemektedir. Müzik arşivlerinde enstrüman bilgisi çoğunlukla bulunmamakta, elle etiketleme ise her kaydın dinlenmesini gerektirmektedir.",
        "Konunun seçilmesinde üç neden etkili olmuştur. Birincisi, problemin gerçek müzik kayıtlarıyla çalışmaya ve sonucu dinleyerek denetlemeye elverişli olmasıdır. İkincisi, ses verisinin hem zamansal bir dizi hem de iki boyutlu bir zaman-frekans matrisi olarak ele alınabilmesi ve bu sayede RNN, LSTM ve 2D CNN mimarilerinin aynı girdi üzerinde karşılaştırılabilmesidir. Üçüncüsü, kullanılan veri setindeki eksik etiketlerin, loss hesabından değerlendirmeye kadar özel bir çözüm gerektirmesidir.")
    r.h2("1.3. Kapsam ve Hedefler")
    r.p("Çalışma iki deney aşamasından oluşmaktadır. İlk aşamada OpenMIC-2018 veri setindeki 20 sınıfın tamamı kullanılmış ve modeller 12.006 kesitle eğitilmiştir. İkinci aşamada gitar, piyano, keman ve vokal sınıflarına odaklanılmış, bu sınıflardan en az birinin etiketi bilinen 3.604 kesitle eğitim yapılmıştır. Web arayüzünde ikinci aşamanın modelleri esas alınmaktadır.",
        "Ses kaynaklarının ayrı kanallara ayrılması, nota ve akor çıkarımı, tablatür üretimi ve enstrümanların kesin başlangıç ve bitiş zamanlarının belirlenmesi proje kapsamı dışındadır.")
    r.table("goals", "Proje hedefleri ve ulaşılan sonuçlar", ["Kod", "Hedef", "Sonuç"], [
        ["H1", "Eğitimde en az 10.000 veri örneği kullanmak", "20 sınıflı deneyde 12.006 eğitim kesiti kullanılmıştır."],
        ["H2", "RNN, LSTM ve 2D CNN mimarilerini aynı koşullarda karşılaştırmak", "Üç mimari aynı veri bölümleri, feature ve hyperparameter değerleriyle eğitilmiştir."],
        ["H3", "Eksik etiketleri loss ve metrik hesabının dışında tutmak", "Y_mask ile yalnızca bilinen etiketler hesaba katılmıştır."],
        ["H4", "Test verisini model ve threshold seçiminden ayırmak", "Seçimler validation kümesinde yapılmış, test kümesinde sabit tutulmuştur."],
        ["H5", "Kullanıcının ses dosyasını analiz eden bir arayüz geliştirmek", "Yerel sunucuyla çalışan web arayüzü tamamlanmıştır."]], [1.2, 6.5, 8.3])
    r.h2("1.4. Hedef Kitle ve Beklenen Faydalar")
    r.p("Sistemin hedef kitlesi müzik arşivi düzenleyen kişiler, müzik öğrencileri ve eğitmenleri, içerik üreticileri ile müzik verisi üzerinde çalışan araştırmacılardır. Arşiv düzenleyen bir kullanıcı kayıtları içerdiği ses kaynaklarına göre ön elemeden geçirebilir. Müzik öğrencisi bir kaydın hangi bölümünde hangi kaynağın öne çıktığını zaman çizelgesi üzerinden inceleyebilir. Araştırmacı ise üç mimarinin aynı kayda verdiği tepkileri yan yana karşılaştırabilir.",
        "Kayıtlar kullanıcının bilgisayarında çalışan sunucuda işlendiğinden ses dosyalarının dış bir servise gönderilmesi gerekmemektedir.")
    r.h2("1.5. Özgün Değer")
    r.p("Projenin özgün yönü, kısmi etiketli bir veri setinde etiket kuralının ve mimari seçiminin etkisini birlikte incelemesidir. Bilinmeyen etiketlerin maskelendiği eğitim ile bu etiketlerin negatif kabul edildiği eğitim aynı test etiketleri üzerinde karşılaştırılmıştır. Threshold seçiminde yalnızca F1 değil, specificity de dikkate alınmıştır. Ayrıca birinci aşama, ikinci aşama ve 20 sınıflı yeni mimariye ait modeller aynı arayüzde aynı kayıt üzerinde çalıştırılabilmektedir.")
    r.h2("1.6. Literatür Taraması")
    r.p("Çok enstrümanlı kayıtlarda enstrüman tanıma, müzik bilgi erişimi alanının temel problemlerinden biridir. Bosch ve arkadaşları, baskın enstrümanın tanınmasında ses ayrıştırma tekniklerinin etkisini incelemiştir {cite:bosch}. Han ve arkadaşları aynı problemde Mel-spectrogram girdisi alan derin bir CNN kullanmış ve IRMAS veri setinde 0,602 micro F1 ile 0,503 macro F1 değerlerine ulaşmıştır {cite:han}. Bu çalışmada eğitim örnekleri tek bir baskın enstrümanla etiketlenmiştir.",
        "Humphrey ve arkadaşları, bu alandaki etiketli ve çok enstrümanlı veri eksikliğini gidermek üzere OpenMIC-2018 veri setini yayımlamıştır {cite:openmic}. Veri setindeki kayıtlar, Free Music Archive üzerindeki müziklerden oluşan FMA koleksiyonuyla aynı kaynağa dayanmaktadır {cite:fma}. Gururani ve arkadaşları, OpenMIC etiketlerinin kesitin tamamına ait olmasından yola çıkarak attention mekanizması önermiş ve bu yaklaşımın 20 enstrümanın genelinde sınıflandırma metriklerini iyileştirdiğini bildirmiştir {cite:gururani}. McFee ve arkadaşları da zayıf etiketli ses olaylarında pooling işleminin sonucu belirleyen bir tasarım kararı olduğunu göstermiştir {cite:mcfee}. Bu projedeki RNN ve LSTM modellerinde attention, mean ve max pooling birlikte kullanılmıştır.",
        "Ses sınıflandırmada CNN mimarilerinin yaygınlaşmasında büyük ölçekli veri setleri etkili olmuştur. Gemmeke ve arkadaşlarının Audio Set çalışması geniş bir ses olayı etiketi sunmuş {cite:gemmeke}, Hershey ve arkadaşları CNN mimarilerini büyük ölçekli ses sınıflandırmada karşılaştırmıştır {cite:hershey}. Kong ve arkadaşlarının PANNs çalışması, bu ölçekte önceden eğitilmiş ağların farklı ses görevlerine aktarılabildiğini ortaya koymuştur {cite:kong}. OpenMIC-2018 arşivinde her kesit için hazır VGGish vektörleri de bulunmaktadır. Projede bu vektörler yalnızca karşılaştırma amacıyla kullanılmış, sunulan modeller sıfırdan eğitilmiştir.",
        "Zamansal modeller tarafında RNN, önceki adımların bilgisini gizli durumda taşımaktadır {cite:elman}. LSTM, uzun dizilerde gradient akışını korumak üzere bellek hücresi ve gate yapısını kullanmaktadır {cite:lstm}. Schuster ve Paliwal dizinin iki yönde okunmasını sağlayan bidirectional yapıyı önermiştir {cite:schuster}. Dokuz ve Tüfekci, LSTM hyperparameter değerlerinin konuşma tanıma başarımına etkisini incelemiş ve uygun değerlerin eğitim verisine bağlı olduğunu belirtmiştir {cite:dokuz}. Park ve arkadaşlarının SpecAugment yöntemi, spectrogram üzerinde zaman ve frekans bölgelerinin maskelenmesine dayanmaktadır {cite:park}. Bu projede eğitim sırasında aynı yaklaşımın sadeleştirilmiş bir biçimi uygulanmıştır.")
    r.h2("1.7. Kullanılacak Kaynaklar ve Teknolojik Altyapı")
    r.table("resources", "Donanım, yazılım ve insan kaynağı", ["Kaynak", "Kullanılan", "Kullanım amacı"], [
        ["İşlemci", "Intel Core i7-12700H", "Ses çözme ve feature çıkarma"],
        ["Ekran kartı", "NVIDIA GeForce RTX 3070 Laptop, 8 GB", "Model eğitimi ve inference"],
        ["Bellek", "40 GB RAM", "Feature matrislerinin bellekte tutulması"],
        ["Depolama", "2,6 GB arşiv, yaklaşık 1,9 GB log-Mel cache", "Ses, etiket ve feature dosyaları"],
        ["İşletim sistemi", "Windows 11", "Geliştirme ve çalıştırma ortamı"],
        ["Dil ve framework", "Python 3.12, PyTorch 2.11, CUDA 12.8", "Model geliştirme ve eğitim"],
        ["Kütüphaneler", "NumPy, SciPy, SoundFile, Matplotlib", "Sayısal işlem, sinyal işleme, ses okuma, grafik"],
        ["Arayüz", "HTML, CSS, JavaScript, Python http.server", "Web arayüzü ve yerel sunucu"],
        ["Sürüm kontrolü", "Git ve GitHub", "Kod, model ve belge sürümleri"],
        ["İnsan kaynağı", "Bir öğrenci", "Tüm iş paketlerinin yürütülmesi"]], [3, 6.8, 6.2])
    r.h2("1.8. İş Paketleri ve Görev Dağılımı")
    r.p("Proje tek kişi tarafından yürütülmüştür. {tab:packages} içindeki bütün iş paketlerinin sorumlusu Ömer Faruk Çağdaş'tır.")
    r.table("packages", "İş paketleri", ["Kod", "İş paketi", "Çıktı"], [
        ["İP1", "Planlama ve literatür taraması", "Konu, kapsam, veri seti kararı ve kaynaklar"],
        ["İP2", "Veri setinin edinilmesi ve denetlenmesi", "Bütünlük kontrolü, etiket sayıları ve veri bölümleri"],
        ["İP3", "Ses ön işleme", "Log-Mel dönüşümü ve cache dosyaları"],
        ["İP4", "20 sınıflı modellerin eğitilmesi", "RNN, LSTM ve 2D CNN için ilk sonuçlar"],
        ["İP5", "Dört sınıflı modellerin eğitilmesi", "Seçilen checkpoint dosyaları ve threshold değerleri"],
        ["İP6", "Karşılaştırma deneyleri ve hata analizi", "Etiket kuralı, ses temsili ve piyano-gitar analizleri"],
        ["İP7", "Web arayüzünün geliştirilmesi", "Yerel sunucu ve web sayfası"],
        ["İP8", "Sunum ve kurulum belgelerinin hazırlanması", "Proje sunumu, kurulum adımları ve bağımlılık listesi"],
        ["İP9", "Proje raporunun hazırlanması", "Bu rapor"]], [1.2, 6.6, 8.2])
    r.h2("1.9. Gantt Şeması")
    r.p("{tab:gantt} haftalık çalışma takvimini göstermektedir. Tarihler, projenin sürüm kontrol kayıtlarına göre düzenlenmiştir. Model geliştirme ve arayüz çalışmaları ilk haftada yoğunlaşmış, sunum ve kurulum belgeleri ikinci haftada tamamlanmış, rapor son haftada hazırlanmıştır.")
    weeks = {"İP1": [0, 4], "İP8": [0, 1], "İP9": [4]}
    names = ["Planlama ve literatür taraması", "Veri setinin edinilmesi ve denetlenmesi", "Ses ön işleme", "20 sınıflı modellerin eğitilmesi", "Dört sınıflı modellerin eğitilmesi", "Karşılaştırma deneyleri ve hata analizi", "Web arayüzünün geliştirilmesi", "Sunum ve kurulum belgeleri", "Proje raporu"]
    r.table("gantt", "Gantt şeması, 2026", ["İş paketi", "23-29 Kasım", "30 Kasım-6 Aralık", "7-13 Aralık", "14-20 Aralık", "21-27 Aralık"],
            [[f"İP{i} {name}", *("#" if w in weeks.get(f"İP{i}", [0]) else "" for w in range(5))] for i, name in enumerate(names, 1)], [6, 2, 2, 2, 2, 2], range(1, 6), "#")
    r.h2("1.10. Riskler ve Önlemler")
    r.table("risks", "Proje riskleri", ["Risk", "Olası etki", "Uygulanan önlem"], [
        ["Etiketlerin büyük bölümünün bilinmemesi", "Yanlış negatiflerle eğitim", "Y_mask ile maskelenmiş loss"],
        ["Aynı sanatçının farklı bölümlere düşmesi", "Data leakage ve yüksek görünen skor", "Sanatçı kimliğine göre bölme"],
        ["Pozitif etiketlerin fazla olması", "Yüksek false positive oranı", "pos_weight ve dengeli threshold seçimi"],
        ["Overfitting", "Yeni kayıtlarda düşük başarım", "Dropout, weight decay, maskeleme ve validation ile checkpoint seçimi"],
        ["Ses dönüşümünün eğitimi yavaşlatması", "Deney sayısının sınırlanması", "Log-Mel cache"],
        ["Eğitim ve inference adımlarının farklılaşması", "Arayüzde tutarsız sonuç", "Ortak ses parametreleri ve Mel filtreleri"]], [5, 4.8, 6.2])


def analysis(r):
    r.h1("2. Analiz")
    r.h2("2.1. İhtiyaç Analizi")
    r.p("Kullanıcı açısından temel ihtiyaç, bir müzik dosyasını yükleyip hangi ses kaynaklarının bulunduğunu kısa sürede görebilmektir. Tek bir karar bu ihtiyacı karşılamaya yetmemektedir. Kullanıcının skorun threshold değerine ne kadar yakın olduğunu, kararın kaydın hangi bölümünden kaynaklandığını ve farklı modellerin aynı kayda nasıl yanıt verdiğini de görebilmesi gerekmektedir.",
        "Geliştirici açısından ihtiyaç, veri hazırlama, eğitim, threshold seçimi ve test adımlarının ayrı komutlarla yeniden çalıştırılabilmesidir. Her sonucun hangi checkpoint ve hangi threshold değerleriyle üretildiği izlenebilmelidir.")
    r.h2("2.2. Kullanıcı Rolleri")
    r.table("roles", "Kullanıcı rolleri", ["Rol", "Yetki ve sorumluluk", "Erişim yolu"], [
        ["Kullanıcı", "Ses dosyası yükler, hazır kesitleri dinler, model seçer, sonuçları ve zaman çizelgesini inceler.", "Web arayüzü"],
        ["Geliştirici", "Veriyi hazırlar, modelleri eğitir, threshold değerlerini belirler, test değerlendirmesini çalıştırır.", "Komut satırı"]], [2.5, 10, 3.5])
    r.p("Sistem yerel bilgisayarda tek kullanıcıyla çalıştığından hesap ve oturum yönetimi bulunmamaktadır.")
    r.h2("2.3. Fonksiyonel Gereksinimler")
    r.table("functional", "Fonksiyonel gereksinimler", ["Kod", "Gereksinim", "Öncelik"], [[f"FG-{i:02d}", *row] for i, row in enumerate([
        ["Sistem MP3, WAV, OGG ve FLAC biçimindeki ses dosyalarını kabul etmelidir.", "Yüksek"],
        ["Sistem her ses dosyasını mono kanala ve 22.050 Hz sample rate değerine dönüştürmelidir.", "Yüksek"],
        ["Sistem 10 saniyeden uzun kayıtları 5 saniye adımlı, 10 saniyelik pencerelere ayırmalıdır.", "Yüksek"],
        ["Sistem gitar, piyano, keman ve vokal için ayrı skor ve var veya yok kararı üretmelidir.", "Yüksek"],
        ["Sistem aynı kaydı 2D CNN, LSTM ve RNN modelleriyle analiz etmelidir.", "Yüksek"],
        ["Kullanıcı sonuçları gösterilecek modeli seçebilmelidir.", "Orta"],
        ["Kullanıcı kaydı dinleyebilmeli ve bir zaman aralığı seçerek o aralığın skorlarını görebilmelidir.", "Orta"],
        ["Sistem pencere skorlarını zaman çizelgesinde göstermelidir.", "Orta"],
        ["Sistem hazır test kesitlerinde veri setindeki gerçek etiketi tahminle birlikte göstermelidir.", "Orta"],
        ["Sistem her başarılı analizi yerel geçmiş dosyasına kaydetmelidir.", "Düşük"],
        ["Geliştirici üç modeli komut satırından eğitebilmeli ve yarım kalan eğitimi sürdürebilmelidir.", "Yüksek"],
        ["Sistem threshold değerlerini validation kümesinde seçmeli ve checkpoint kimliğiyle birlikte saklamalıdır.", "Yüksek"],
        ["Sistem test metriklerini, ROC eğrilerini ve confusion matrix grafiklerini üretmelidir.", "Yüksek"]], 1)], [1.5, 12.3, 2.2])
    r.h2("2.4. Fonksiyonel Olmayan Gereksinimler")
    r.table("nonfunctional", "Fonksiyonel olmayan gereksinimler", ["Kod", "Alan", "Gereksinim ve karşılanma durumu"], [[f"FOG-{i:02d}", *row] for i, row in enumerate([
        ["Performans", "Dört dakikalık bir kaydın analizi birkaç saniyeyi geçmemelidir. RTX 3070 üzerinde 240 saniyelik yapay bir ses sinyali dokuz modelle 0,8 saniyede analiz edilmiştir."],
        ["Tutarlılık", "Eğitim ve inference aynı ses parametrelerini, Mel filtrelerini ve sınıf sırasını kullanmalıdır. Parametreler ortak modülde tanımlanmıştır."],
        ["Tekrarlanabilirlik", "Veri bölme ve eğitimde sabit seed kullanılmalıdır. Seed değeri 42 olarak belirlenmiştir."],
        ["İzlenebilirlik", "Test değerlendirmesi doğru checkpoint ile yapılmalıdır. Checkpoint dosyasının SHA-256 değeri kayıtla uyuşmazsa değerlendirme durdurulmaktadır."],
        ["Gizlilik", "Ses dosyası dış servise gönderilmemelidir. Sunucu varsayılan olarak yalnızca 127.0.0.1 adresini dinlemektedir."],
        ["Kullanılabilirlik", "Temel işlem dosya seçme veya sürükle bırak ile başlatılabilmelidir. Arayüz Türkçedir."],
        ["Taşınabilirlik", "Ekran kartı bulunmayan bilgisayarda da çalışabilmelidir. CUDA bulunamadığında CPU kullanılmaktadır."],
        ["Bakım kolaylığı", "Veri, model, değerlendirme ve arayüz kodları ayrı modüllerde bulunmalıdır."]], 1)], [1.7, 3, 11.3])
    r.h2("2.5. Kullanım Senaryoları")
    r.p("Sistemde kullanıcı ve geliştirici olmak üzere iki aktör bulunmaktadır. Aktörlerin sistemle etkileşimi {fig:useCase} üzerinde gösterilmiştir.")
    r.figure("useCase", FIG / "useCase.png", "Use Case diyagramı", 14)
    r.table("scenario1", "UC-01 Ses dosyası yükleme senaryosu", ["Alan", "Açıklama"], [
        ["Aktör", "Kullanıcı"], ["Ön koşul", "Yerel sunucu çalışmaktadır ve model dosyaları mevcuttur."],
        ["Ana akış", "Kullanıcı dosyayı seçer veya sayfaya sürükler. Sistem dosyayı çözer, pencerelere ayırır ve modelleri çalıştırır. Sonuç yeni bir kayıt olarak açılır."],
        ["Alternatif akış", "Dosya 100 MB sınırını aşarsa veya çözülemezse hata iletisi gösterilir ve geçmişe kayıt eklenmez."],
        ["Son koşul", "Dört kaynağın skoru ve kararı ekrandadır, analiz sonucu yerel geçmişe yazılmıştır."]], [3, 13])
    r.table("scenario2", "UC-05 Zaman aralığı seçme senaryosu", ["Alan", "Açıklama"], [
        ["Aktör", "Kullanıcı"], ["Ön koşul", "Bir kayıt açılmış ve analiz edilmiştir."],
        ["Ana akış", "Kullanıcı dalga biçimi üzerinde sürükleyerek veya başlangıç ve bitiş saniyesini girerek aralık belirler. Sistem bu aralıkla kesişen pencerelerin skorlarını yeniden özetler ve seçilen bölümü çalar."],
        ["Alternatif akış", "Kullanıcı kaydın tamamına döner ve kayıt düzeyindeki skorlar yeniden gösterilir."],
        ["Son koşul", "Skorlar seçilen aralığa aittir."]], [3, 13])
    r.table("scenario3", "UC-09 ve UC-10 Threshold belirleme ve test senaryosu", ["Alan", "Açıklama"], [
        ["Aktör", "Geliştirici"], ["Ön koşul", "Üç modelin eğitimi tamamlanmıştır."],
        ["Ana akış", "Geliştirici threshold seçim komutunu çalıştırır. Değerler checkpoint kimliğiyle kaydedilir. Ardından test komutu aynı değerlerle metrikleri ve grafikleri üretir."],
        ["Alternatif akış", "Checkpoint veya sınıf sırası kayıttan farklıysa test işlemi hata vererek durur."],
        ["Son koşul", "Test sonuçları ve grafikleri belge klasörüne yazılmıştır."]], [3, 13])
    r.h2("2.6. Aktivite Diyagramı")
    r.p("Bir ses dosyasının yüklenmesinden sonucun gösterilmesine kadar yürütülen adımlar {fig:activity} ile verilmiştir.")
    r.figure("activity", FIG / "activity.png", "Ses analizi için Activity diyagramı", 12)
    r.h2("2.7. Veri Akış Diyagramları")
    r.p("{fig:context} sistemin dış varlıklarla veri alışverişini göstermektedir. {fig:dataFlow} aynı sistemi veri bölme, log-Mel çıkarma, model eğitme, değerlendirme ve ses analizi süreçlerine ayırmaktadır.")
    r.figure("context", FIG / "contextFlow.png", "Data Flow diyagramı, düzey 0", 14)
    r.figure("dataFlow", FIG / "dataFlow.png", "Data Flow diyagramı, düzey 1", 14.5)
    r.h2("2.8. Veri Seti")
    r.h3("2.8.1. Veri Setinin Tanıtımı")
    r.p("Projede OpenMIC-2018 v1.0.0 veri seti kullanılmıştır {cite:zenodo}. Veri seti, her biri 10 saniye süren 20.000 gerçek müzik kesitinden ve 20 ses sınıfından oluşmaktadır. Arşiv CC BY 4.0 lisansıyla dağıtılmaktadır. Etiketler dinleyici yanıtlarının birleştirilmesiyle elde edilmiştir ve her bilinen etiket 0 ile 1 arasında bir skor taşımaktadır. Projede 0,5 ve üzerindeki skorlar pozitif, daha düşük skorlar negatif kabul edilmiştir.",
        "Tek nota kayıtlarından oluşan NSynth veri seti de değerlendirilmiş, ancak birden fazla kaynağın birlikte duyulduğu gerçek müziği temsil etmediği için kullanılmamıştır.")
    r.table("fields", "Veri setinden kullanılan alanlar", ["Kaynak", "Alan", "Boyut veya tür", "Kullanım"], [
        ["audio", "OGG dosyası", "10 saniye", "Log-Mel girdisinin üretilmesi"],
        ["openmic-2018.npz", "Y_true", "20.000 × 20", "Hedef skorlar"],
        ["openmic-2018.npz", "Y_mask", "20.000 × 20", "Bilinen etiketlerin seçilmesi"],
        ["openmic-2018.npz", "sample_key", "20.000", "Ses ve etiketin eşleştirilmesi"],
        ["openmic-2018.npz", "X", "20.000 × 10 × 128", "VGGish karşılaştırması"],
        ["metadata CSV", "artist_id, track_id", "Kimlik", "Veri bölme ve çakışma kontrolü"],
        ["class-map.json", "Sınıf adı ve indeksi", "20 sınıf", "Çıkış sırasının belirlenmesi"],
        ["partitions", "Eğitim ve test listesi", "14.915 ve 5.085", "Yayımlanan bölümlerin korunması"]], [3.5, 4, 3.5, 5])
    r.h3("2.8.2. Veri Denetimi ve Temizleme")
    r.p("Arşivin MD5 değeri yayımlanan değerle karşılaştırılmış ve eşleştiği görülmüştür. 20.000 ses dosyasının tamamı baştan sona çözülmüş, dosya kaynaklı eleme gerekmemiştir. Kayıtların sample rate ve kanal yapısı farklı olduğundan bütün sesler ortak biçime dönüştürülmüştür.")
    r.table("audit", "Veri denetimi sonuçları", ["Kontrol", "Sonuç", "İşlem"], [
        ["Eksik veya fazladan ses", "0", "Eleme yapılmadı"], ["Çözülemeyen kayıt", "0", "Eleme yapılmadı"],
        ["Süresi 10 saniyeden farklı kayıt", "0", "Eleme yapılmadı"], ["Tamamen sessiz kayıt", "0", "Eleme yapılmadı"],
        ["Birebir kopya dosya", "0", "Eleme yapılmadı"],
        ["44.100 Hz dışındaki kayıt", "969", "22.050 Hz değerine dönüştürme"],
        ["Stereo kayıt", "19.682", "Kanal ortalamasıyla mono kanala dönüştürme"],
        ["Eğitim ve testte ortak sanatçı", "1 sanatçı, 3 eğitim kesiti", "3 kesit deney dışında bırakıldı"]], [6, 4.5, 5.5])
    r.h3("2.8.3. Veri Bölümleri")
    r.p("Aynı sanatçının kayıtları benzer üretim özellikleri taşıyabildiği için validation kümesi sanatçı kimliğine göre ayrılmıştır. Böylece bir sanatçının kayıtları yalnızca tek bir bölümde yer almaktadır. Yayımlanan test listesi değiştirilmemiştir.")
    r.table("splits", "Veri bölümleri", ["Bölüm", "Kesit", "Oran", "Sanatçı", "Odak etiketi bilinen kesit", "Bilinen odak etiketi"], [
        ["Eğitim", "12.006", "%60,03", "4.094", "3.604", "4.116"], ["Validation", "2.906", "%14,53", "1.024", "863", "994"],
        ["Test", "5.085", "%25,43", "1.709", "1.595", "1.856"], ["Deney dışı", "3", "%0,02", "1", "-", "-"],
        ["Toplam", "20.000", "%100", "6.827", "6.062", "6.966"]], [2.6, 2.2, 2.2, 2.2, 3.6, 3.2], range(1, 6))
    r.p("Deney dışında bırakılan sanatçı test kümesinde de bulunduğundan toplam sanatçı sayısına bir kez dahil edilmiştir.")
    r.h3("2.8.4. Etiket Dağılımı")
    r.p("Veri setindeki 400.000 kesit-sınıf çiftinin yalnızca 41.268 tanesi, yani %10,32 kadarı etiketlidir. Etiketin bulunmaması ilgili enstrümanın kesitte olmadığı anlamına gelmemekte, bu enstrüman için bilgi bulunmadığını göstermektedir. {fig:labels} 20 sınıftaki bilinen etiketleri, {tab:focusLabels} ise dört odak sınıfın bölümlere göre dağılımını vermektedir.")
    r.figure("labels", FIG / "labelCounts.png", "20 sınıfta bilinen pozitif ve negatif etiket sayıları", 13)
    r.table("focusLabels", "Odak sınıflarda pozitif ve negatif etiket sayıları", ["Sınıf", "Eğitim pozitif", "Eğitim negatif", "Validation pozitif", "Validation negatif", "Test pozitif", "Test negatif", "Eğitimde pozitif oranı"], [
        ["Gitar", "647", "293", "205", "69", "286", "150", "%68,8"], ["Piyano", "750", "337", "135", "83", "285", "130", "%69,0"],
        ["Keman", "634", "498", "145", "124", "394", "237", "%56,0"], ["Vokal", "611", "346", "153", "80", "224", "150", "%63,8"],
        ["Toplam", "2.642", "1.474", "638", "356", "1.189", "667", "%64,2"]], [2, 2, 2, 2.1, 2.1, 1.9, 1.9, 2.4], range(1, 8))
    r.p("Dört odak sınıfta pozitif etiketler negatiflerden fazladır. Ağırlıksız bir loss, modelin pozitif karara yönelmesine neden olabileceği için bu dağılım tasarım aşamasında dikkate alınmıştır.")
    r.h3("2.8.5. Veri Örnekleri")
    r.table("samples", "Veri setinden örnek kesitler", ["sample_key", "Sanatçı ve parça", "Bilinen etiketler"], [
        ["001383_134400", "Parsley Flakes, Remember, Forget", "guitar 1,000; clarinet 0,000; flute 0,000"],
        ["000046_3840", "Nicky Cook, Yosemite", "clarinet 0,171; flute 0,000; trumpet 0,000"],
        ["003904_138240", "Michael Chapman, Sometimes", "guitar 1,000; drums 0,000; violin 0,000; voice 0,000"],
        ["065662_19200", "Kimiko Ishizaka, Variatio 20 a 2 Clav.", "piano 1,000; guitar 0,180; drums 0,000; voice 0,000"],
        ["028863_15360", "Mr. Kindhoover, aspiration", "violin 1,000; guitar 0,000; voice 0,000"],
        ["153477_80640", "Svitanya, I Dumaj Zlato", "voice 1,000; violin 0,172; guitar 0,000; piano 0,000"]], [3.2, 5.8, 7])
    r.p("İlk örnekte piyano etiketi bulunmamaktadır. Bu nedenle modelin söz konusu kesitteki piyano tahmini loss ve metrik hesabına katılmamaktadır. {fig:spectrograms} tablodaki dört kesitin model girdisi olarak kullanılan log-Mel spectrogram görüntülerini göstermektedir.")
    r.figure("spectrograms", FIG / "spectrograms.png", "Dört odak sınıftan örnek log-Mel spectrogram görüntüleri", 15)
    r.h2("2.9. Giriş ve Çıkış Verileri")
    r.table("io", "Sistemin giriş ve çıkış verileri", ["Süreç", "Giriş", "Çıkış"], [
        ["Veri hazırlama", "OGG dosyaları, metadata, yayımlanan bölüm listeleri", "Bölüm listeleri, 498 × 64 boyutlu log-Mel matrisleri"],
        ["Eğitim", "Log-Mel matrisleri, Y_true, Y_mask", "Checkpoint, loss ve F1 geçmişi"],
        ["Değerlendirme", "Checkpoint, validation ve test verisi", "Threshold değerleri, metrikler, grafikler"],
        ["Ses analizi", "Kullanıcının ses dosyası", "Kaynak başına yüzde skor, threshold, karar ve pencere skorları"]], [3, 6.3, 6.7])
    r.h2("2.10. İş Kuralları")
    r.table("rules", "İş kuralları", ["Kod", "Kural"], [[f"İK-{i:02d}", text] for i, text in enumerate([
        "Etiketi bilinmeyen kesit-sınıf çifti loss ve metrik hesabına katılmaz.",
        "Skoru 0,5 ve üzerinde olan bilinen etiket pozitif sayılır.",
        "Bir sanatçının kayıtları yalnızca bir veri bölümünde bulunur.",
        "Checkpoint, 0,5 threshold ile hesaplanan validation macro F1 değerine göre seçilir.",
        "Threshold yalnızca validation kümesinde belirlenir ve test sırasında değiştirilmez.",
        "Kayıt düzeyindeki skor, pencere skorlarının 75. yüzdelik değeridir.",
        "Birden fazla penceresi olan kayıtta RMS değeri 0,003 altında kalan pencereler analize alınmaz.",
        "Skor ilgili sınıfın threshold değerine eşit veya ondan büyükse karar var, aksi halde yok olur."], 1)], [2, 14])
    r.h2("2.11. Sistem Kısıtları")
    r.p("Etiketler 10 saniyelik kesitin tamamına aittir ve enstrümanın kesit içindeki zamanını göstermez. Bu nedenle arayüzdeki zaman çizelgesi pencere düzeyinde yaklaşık bilgi sunmaktadır. Ana modeller dört kaynakla sınırlıdır. Bağlama ve ud gibi enstrümanlar veri setinin 20 sınıfı arasında bulunmadığından bu sesler için ayrı bir karar üretilememektedir. Yüklenen dosya en fazla 100 MB olabilir. Tam kayıt düzeyinde doğrulanmış etiket bulunmadığı için uzun kayıtlardaki başarım sayısal olarak ölçülmemiştir.")


def design(r):
    r.h1("3. Tasarım")
    r.h2("3.1. Sistem Mimarisi")
    r.p("Sistem sunum, servis, model, veri işleme ve dosya katmanlarından oluşmaktadır. Web arayüzü ve komut satırı aynı inference modülünü kullanmaktadır. Bu düzen, iki erişim yolunun aynı kayıt için aynı sonucu üretmesini sağlamaktadır.")
    r.figure("architecture", FIG / "architecture.png", "Sistem mimarisi", 14.5)
    r.h2("3.2. Modüller ve Bileşenler")
    r.table("modules", "Yazılım modülleri", ["Modül", "Sorumluluk"], [
        ["src/data/prepareSplits.py", "Sanatçı kimliğine göre eğitim ve validation listelerini oluşturur."],
        ["src/data/audioFeatures.py", "Ses parametrelerini, Mel filtrelerini ve log-Mel dönüşümünü tanımlar."],
        ["src/data/prepareFeatures.py", "Log-Mel matrislerini NumPy dosyalarına yazar ve cache bütünlüğünü denetler."],
        ["src/data/inspectFeatures.py", "Etiket sayılarını ve örnek spectrogram görüntüsünü üretir."],
        ["src/model/train/trainLstm.py", "Üç model sınıfını ve ortak eğitim döngüsünü içerir."],
        ["src/model/evaluateModels.py", "Threshold seçimini ve test değerlendirmesini yürütür."],
        ["src/model/validation/compareRepresentations.py", "Log-Mel ve VGGish özetlerini doğrusal modelle karşılaştırır."],
        ["src/model/test/evaluatePianoGuitar.py", "Piyano ve gitar etiketi birlikte bilinen kesitleri inceler."],
        ["src/model/predictAudio.py", "Ses dosyasını pencerelere ayırır ve modelleri çalıştırır."],
        ["web/serveApp.py", "Web sayfasını sunar ve analiz isteklerini yanıtlar."],
        ["web/buildWebApp.py", "Hazır test kesitlerinin sonuçlarıyla web sayfasını üretir."]], [6.6, 9.4])
    r.p("Bileşenler arasındaki bağımlılıklar {fig:component} üzerinde gösterilmiştir. Eğitim, değerlendirme ve inference bileşenleri aynı model sınıflarını kullanmaktadır.")
    r.figure("component", FIG / "component.png", "Component diyagramı", 15)
    r.h2("3.3. Teknoloji Seçimleri ve Gerekçeleri")
    r.table("technology", "Teknoloji seçimleri", ["Teknoloji", "Sürüm", "Seçim gerekçesi"], [
        ["Python", "3.12.10", "Ses işleme ve derin öğrenme kütüphanelerinin aynı dilde bulunması"],
        ["PyTorch {cite:pytorch}", "2.11.0", "Maskelenmiş loss ve özel pooling katmanının doğrudan yazılabilmesi, CUDA desteği"],
        ["NumPy {cite:numpy}", "2.5.4", "Matris işlemleri ve memory-mapped cache dosyaları"],
        ["SciPy {cite:scipy}", "1.18.1", "Polyphase resampling, pencere fonksiyonu ve doğrusal modelin optimizasyonu"],
        ["SoundFile", "0.14.0", "MP3, WAV, OGG ve FLAC dosyalarının okunması"],
        ["Matplotlib", "3.11.2", "ROC eğrisi ve confusion matrix grafikleri"],
        ["http.server", "Python ile birlikte", "Yerel ve tek kullanıcılı arayüz için ek sunucu bağımlılığı gerektirmemesi"],
        ["HTML, CSS, JavaScript", "-", "Arayüzün derleme adımı olmadan tarayıcıda çalışması"]], [4.2, 3, 8.8])
    r.h2("3.4. Ses Ön İşleme Tasarımı")
    r.p("Ses kanallarının ortalaması alınarak mono sinyal elde edilmekte ve sinyal polyphase resampling ile 22.050 Hz değerine dönüştürülmektedir. Ardından 1.024 örneklik Hann penceresi 441 örnek hop length ile kaydırılmaktadır. Bu değer 20 milisaniyelik adıma karşılık gelmektedir. Padding uygulanmadığından 10 saniyelik kesitten 498 frame elde edilmektedir.",
        "Her frame için güç spektrumu hesaplanmakta, 0 ile 11.025 Hz arasındaki değerler 64 üçgen Mel filtresinde toplanmakta ve logaritmik ölçeğe geçirilmektedir. Logaritma öncesinde güç değerlerine 10⁻¹⁰ alt sınırı uygulanmaktadır. Sonuç, zaman ve frekans eksenlerinden oluşan 498 × 64 boyutunda bir matristir.",
        "Eğitim ve validation kesitlerinin log-Mel matrisleri bir kez hesaplanarak 156 NumPy dosyasına yazılmaktadır. Dosya adlarında feature kodunun ve kaynak dosyaların özeti bulunduğundan dönüşüm değiştiğinde eski cache kullanılmamaktadır. İlk LSTM deneyinde bu düzen epoch süresini 500,4 saniyeden 14,7 saniyeye düşürmüştür.")
    r.h2("3.5. Model Mimarileri")
    r.p("Üç model de standardization uygulanmış log-Mel matrisini almakta ve dört sınıf için birer logit üretmektedir. Sınıflar birbirini dışlamadığı için softmax yerine her çıkışa ayrı sigmoid uygulanmaktadır. Mel bantlarının ortalama ve standart sapması yalnızca eğitim kümesinden hesaplanmakta ve model içinde buffer olarak saklanmaktadır.")
    r.figure("networks", FIG / "networks.png", "Model mimarileri", 16)
    r.table("models", "Model yapılarının karşılaştırılması", ["Özellik", "RNN", "LSTM", "2D CNN"], [
        ["Girdi", "498 × 64", "498 × 64", "1 × 498 × 64"], ["Feature katmanları", "2 katman, bidirectional tanh RNN", "2 katman, bidirectional LSTM", "6 adet 3 × 3 convolution"],
        ["Gizli boyut", "Yön başına 64", "Yön başına 64", "32, 64 ve 64 filtre"], ["Normalization", "LayerNorm", "LayerNorm", "BatchNorm2d ve LayerNorm"],
        ["Pooling", "Attention, mean ve max", "Attention, mean ve max", "Zaman ekseninde mean ve max"], ["Classifier", "384, 64, 4", "384, 64, 4", "1.024, 64, 4"],
        ["Parametre sayısı", "75.589", "200.005", "207.076"]], [3.4, 4.2, 4.2, 4.2])
    r.p("RNN ve LSTM, matrisi 498 adımlık bir dizi olarak okumaktadır. Bidirectional yapı, her adımda önceki ve sonraki frame bilgisinin kullanılmasını sağlamaktadır. Son katmanda attention pooling öne çıkan zaman adımlarını ağırlıklandırmakta, mean pooling kesitin genelini, max pooling ise kısa süreli güçlü yanıtları özetlemektedir. LSTM, standart RNN ile aynı düzende kullanılarak gate yapısının etkisi incelenmiştir.",
        "2D CNN, matrisi tek kanallı bir görüntü gibi işlemektedir. 3 × 3 filtreler komşu zaman adımlarını ve Mel bantlarını birlikte değerlendirmektedir. Üç max pooling işleminden sonra sekiz frekans bölgesi korunmakta, zaman ekseni mean ve max pooling ile özetlenmektedir. Convolution katmanlarında batch normalization {cite:batchnorm}, dizi modellerinde layer normalization {cite:layernorm} kullanılmıştır.")
    r.h2("3.6. Eğitim Tasarımı")
    r.p("Loss fonksiyonu olarak binary cross-entropy kullanılmıştır. Loss her kesit ve sınıf için ayrı hesaplanmakta, Y_mask değeri kapalı olan hücreler çıkarıldıktan sonra kalan değerlerin ortalaması alınmaktadır. Pozitif etiketlerin fazlalığını dengelemek için her sınıfın pozitif örneklerine negatif örnek sayısının pozitif örnek sayısına oranı ağırlık olarak uygulanmıştır. Bu değer gitar için 0,453, piyano için 0,449, keman için 0,785 ve vokal için 0,566 olmuştur.",
        "Eğitim sırasında her örnekte 48 frame uzunluğunda bir zaman bölgesi ve 8 Mel bandı genişliğinde bir frekans bölgesi sıfırlanmaktadır. Optimizasyonda AdamW {cite:adamw}, learning rate değişiminde cosine annealing {cite:sgdr} kullanılmıştır.")
    r.table("hyper", "Hyperparameter değerleri", ["Parametre", "Birinci aşama, 20 sınıf", "İkinci aşama, 4 sınıf"], [
        ["Optimizer", "Adam", "AdamW, weight decay 0,01"], ["Başlangıç learning rate", "0,001", "0,001"], ["Learning rate schedule", "Yok", "Cosine annealing"],
        ["Batch size", "16", "32"], ["Hidden size", "64", "64"], ["Epoch sayısı", "Early stopping ile RNN 24, LSTM 57, 2D CNN 19", "En fazla 35"], ["Early stopping patience", "10", "10"],
        ["Gradient clipping", "Yok", "2,0"], ["Dropout", "Yok", "0,10 ile 0,25 arası"], ["Seed", "42", "42"]], [5, 5.5, 5.5])
    r.h2("3.7. Threshold Seçimi")
    r.p("Threshold her model ve sınıf için validation kümesinde ayrı belirlenmektedir. Yalnızca F1 değerini en yükseğe çıkaran bir seçim, pozitif oranı yüksek sınıflarda düşük threshold değerlerine ve çok sayıda false positive karara yol açabilmektedir. Bu nedenle 0,35 ile 0,75 arasındaki adaylar için F1 değerine 0,65, recall ve specificity ortalamasına 0,35 ağırlık verilmiştir. En yüksek toplamı veren değer seçilmekte ve test aşamasında sabit tutulmaktadır.")
    lock = json.loads((ROOT / "docs/model/validationThresholds.json").read_text())
    r.table("thresholds", "Seçilen threshold değerleri", ["Model", *TR.values()], [[{"CNN": "2D CNN"}.get(a, a), *(f"{t:.4f}".replace(".", ",") for t in v["thresholds"])] for a, v in lock.items()], [4, 3, 3, 3, 3], range(1, 5))
    r.h2("3.8. Sınıf Diyagramı")
    r.p("Model sınıfları PyTorch nn.Module sınıfından türetilmiştir. RNN ve LSTM modelleri aynı pooling sınıfını kullanmaktadır. {fig:classes} model, veri ve sunucu sınıflarını göstermektedir.")
    r.figure("classes", FIG / "classDiagram.png", "Class diyagramı", 14.5)
    r.h2("3.9. Sıralama Diyagramı")
    r.p("{fig:sequence} web arayüzünden yüklenen bir dosyanın analiz sırasını göstermektedir. Tarayıcı dosyayı tek bir HTTP isteğiyle göndermekte, sunucu sonucu JSON olarak döndürmektedir.")
    r.figure("sequence", FIG / "sequence.png", "Ses analizi için Sequence diyagramı", 15)
    r.h2("3.10. Veri Modeli")
    r.p("Projede veri tabanı yönetim sistemi kullanılmamıştır. Veri seti salt okunur dosyalar halinde dağıtılmaktadır. Eğitimde büyük matrislerin sırayla okunması yeterlidir ve arayüz tek kullanıcıyla çalışmaktadır. Bu nedenle etiketler NPZ, metadata CSV, feature matrisleri NumPy, threshold değerleri ve analiz geçmişi JSON biçiminde saklanmaktadır.",
        "Dosyalar arasındaki ilişkiler, birincil ve yabancı anahtarlarıyla birlikte {fig:er} üzerinde mantıksal bir model olarak gösterilmiştir. Bu varlıklar fiziksel veri tabanı tabloları değildir.")
    r.figure("er", FIG / "entityRelation.png", "Dosya tabanlı veri modelinin ER diyagramı", 15)
    r.table("entities", "Mantıksal varlıklar ve anahtarları", ["Varlık", "Birincil anahtar", "Yabancı anahtar", "Kaynak"], [
        ["Clip", "sample_key", "-", "Metadata CSV ve bölüm listeleri"], ["Instrument", "instrument", "-", "class-map.json"],
        ["Label", "sample_key, instrument", "sample_key, instrument", "openmic-2018.npz"],
        ["IndividualResponse", "sample_key, instrument, worker_id", "sample_key, instrument", "Bireysel yanıt CSV dosyası"],
        ["ModelRun", "architecture", "-", "Checkpoint ve validationThresholds.json"], ["Threshold", "architecture, instrument", "architecture, instrument", "validationThresholds.json"],
        ["Analysis", "timestamp", "-", "uploadHistory.json"], ["Prediction", "timestamp, architecture, instrument", "timestamp, architecture, instrument", "uploadHistory.json"]], [3.3, 4.6, 4.1, 4])
    r.h2("3.11. Değerlendirme Metrikleri")
    r.p("Bütün metrikler yalnızca bilinen etiketler üzerinde hesaplanmaktadır. TP, FP, TN ve FN her sınıf için ayrı sayılmaktadır. Sınıf sayılarının farklı olması nedeniyle ana karşılaştırma ölçütü macro F1 olarak belirlenmiştir. ROC eğrisi ve AUC, threshold seçiminden bağımsız ayırma başarımını göstermektedir {cite:roc}.")
    r.table("metrics", "Değerlendirme metrikleri", ["Metrik", "Hesaplama", "Yorum"], [
        ["Accuracy", "(TP + TN) / (TP + TN + FP + FN)", "Doğru kararların bütün kararlara oranı"], ["Precision", "TP / (TP + FP)", "Var kararlarının doğruluk oranı"],
        ["Recall", "TP / (TP + FN)", "Gerçekte var olan kaynakların bulunma oranı"], ["Specificity", "TN / (TN + FP)", "Gerçekte olmayan kaynaklara yok denme oranı"],
        ["F1", "2 × TP / (2 × TP + FP + FN)", "Precision ve recall dengesini tek değerde özetler"], ["Macro F1", "Sınıf F1 değerlerinin ortalaması", "Her sınıfa eşit ağırlık verir"],
        ["Micro F1", "Toplam TP, FP ve FN ile F1", "Her etikete eşit ağırlık verir"], ["mAP", "Sınıf average precision değerlerinin ortalaması", "Skor sıralamasının kalitesini ölçer"],
        ["AUC", "ROC eğrisinin altındaki alan", "0,5 rastgele, 1 kusursuz ayrımı gösterir"], ["MSE", "Skor ve etiket farkının karesinin ortalaması", "Düşük değer daha iyidir"],
        ["MAE", "Skor ve etiketin mutlak farkının ortalaması", "Düşük değer daha iyidir"]], [2.6, 6.8, 6.6])
    r.h2("3.12. Kullanıcı Arayüzü Tasarımı")
    r.p("Arayüz tek sayfadan oluşmaktadır. Dosya yükleme alanı üstte, model seçimi ve hazır test kesitleri onun altında yer almaktadır. Kayıt seçildiğinde oynatıcı, dalga biçimi ve aralık seçimi görünmektedir. {fig:web} çalışan uygulamanın giriş ve dinleme bölümünü göstermektedir.")
    r.figure("web", FIG / "webInterface.png", "Web arayüzünde dosya yükleme, model seçimi ve dinleme bölümü", 15)
    r.p("Sonuç bölümünde her kaynağın skoru çubuk ve yüzde olarak verilmektedir. Hazır test kesitlerinde gerçek etiket de gösterilmekte, etiketi bulunmayan kaynak bilinmiyor olarak işaretlenmektedir. Alt bölümde farklı modellerin aynı kesite ait skorları karşılaştırılmaktadır.")
    r.figure("webResults", FIG / "webResults.png", "Web arayüzünde tahmin sonuçları ve model karşılaştırması", 15)


def implementation(r):
    r.h1("4. Gerçekleştirim")
    r.h2("4.1. Performans Sonuçları")
    r.h3("4.1.1. Birinci Aşama: 20 Sınıflı Deney")
    r.p("Birinci aşamada tek katmanlı RNN, tek katmanlı LSTM ve üç convolution katmanlı 2D CNN eğitilmiştir. Girdi standardization uygulanmadan verilmiş, zaman ekseni mean pooling ile özetlenmiştir. Validation skorları 0,5 threshold ile, test skorları F1 değerini en yükseğe çıkaran validation threshold değerleriyle hesaplanmıştır.")
    r.table("stage1", "Birinci aşama sonuçları", ["Model", "Parametre", "En iyi epoch", "Validation loss", "Validation macro F1", "Test macro F1", "Test mAP"], [
        ["RNN", "9.620", "14", "0,5170", "0,6078", "0,6735", "0,6411"], ["LSTM", "34.580", "47", "0,5298", "0,6409", "0,6796", "0,6663"], ["2D CNN", "28.436", "9", "0,4708", "0,6822", "0,7060", "0,7137"]], [2.2, 2.2, 2, 2.3, 2.8, 2.3, 2.2], range(1, 7))
    r.p("2D CNN bu aşamada da en yüksek skoru almıştır. Aynı ayarlarla yeniden eğitilen CNN 0,6842 validation ve 0,7021 test macro F1 değerine ulaşmış, RNN ve LSTM skorları değişmemiştir. İki CNN koşusu arasındaki fark, tek koşuya ait küçük skor farklarının kesin bir üstünlük olarak yorumlanmaması gerektiğini göstermektedir.",
        "Sonuçlar incelendiğinde üç sorun belirlenmiştir. Log-Mel değerleri geniş bir dB aralığında ağa ölçeklenmeden verilmiştir. F1 odaklı seçim, threshold değerlerini bazı sınıflarda 0,14 düzeyine kadar düşürmüş ve validation kesiti başına ortalama 10,0 sınıf RNN, 8,5 sınıf LSTM tarafından var olarak bildirilmiştir. Mean pooling ise kesitin kısa bir bölümünde duyulan kaynakların etkisini azaltabilmektedir. İkinci aşamanın tasarımı bu gözlemlere göre yapılmıştır.")
    r.h3("4.1.2. İkinci Aşama: Eğitim Süreci")
    r.p("İkinci aşamada modeller dört odak sınıfla yeniden eğitilmiştir. {fig:learning} seçilen checkpoint kaydına kadar olan loss değerlerini, {fig:valF1} ise validation macro F1 gelişimini göstermektedir.")
    r.figure("learning", FIG / "learning.png", "Eğitim ve validation loss değerleri", 16)
    r.figure("valF1", FIG / "validationF1.png", "Validation macro F1 gelişimi", 13)
    r.table("validation", "İkinci aşama validation sonuçları", ["Model", "En iyi epoch", "Eğitim loss", "Validation loss", "Macro F1, threshold 0,5", "Macro F1, seçilen threshold", "Specificity"], [
        ["RNN", "26", "0,2622", "0,3096", "0,8747", "0,8831", "0,7823"], ["LSTM", "27", "0,1784", "0,3256", "0,8802", "0,8858", "0,7837"], ["2D CNN", "32", "0,1524", "0,2248", "0,9278", "0,9301", "0,8637"]], [2, 1.9, 2.1, 2.3, 2.8, 2.9, 2.2], range(1, 7))
    r.p("2D CNN modelinde validation loss eğitim boyunca genel olarak azalmış ve en düşük değerine son epochlarda ulaşmıştır. LSTM modelinde eğitim loss düşmeyi sürdürürken validation loss 0,30 ile 0,37 arasında dalgalanmıştır. Bu ayrışma LSTM modelinde overfitting belirtisi olarak değerlendirilmiştir. RNN modelinde iki değer birbirine daha yakın kalmış, ancak ulaşılan F1 değeri 2D CNN modelinin gerisinde olmuştur.",
        "Checkpoint kaydına kadar geçen toplam süre RNN için 29, LSTM için 38, 2D CNN için 165 saniyedir. Bu süreler feature matrislerinin önceden hesaplandığı duruma aittir.")
    r.h3("4.1.3. İkinci Aşama: Test Sonuçları")
    r.p("Test değerlendirmesi 1.595 kesit ve 1.856 bilinen etiket üzerinde yapılmıştır. Threshold değerleri validation aşamasında belirlenen haliyle kullanılmıştır.")
    overall = rows_of("docs/model/testResults.md", "| Model", range(7))
    errors = {"RNN": ["0,1212", "0,2322"], "LSTM": ["0,1191", "0,1996"], "2D CNN": ["0,0807", "0,1494"]}
    r.table("test", "Test kümesi genel sonuçları", ["Model", "Macro F1", "Micro F1", "mAP", "AUC", "Accuracy", "Specificity", "MSE", "MAE"], [row + errors[row[0]] for row in overall], [2, 1.8, 1.8, 1.7, 1.7, 1.9, 2.1, 1.6, 1.6], range(1, 9))
    r.p("2D CNN bütün metriklerde en iyi sonucu vermiştir. Macro F1 değeri 0,9133, AUC değeri 0,9489 ve accuracy değeri %88,47 olarak ölçülmüştür. LSTM ile RNN arasındaki macro F1 farkı 0,0066 düzeyindedir. Bütün etiketlere var diyen bir karşılaştırma kuralı aynı test etiketlerinde 0,7811 macro F1 ve %64,06 accuracy almaktadır. Pozitif etiketlerin fazla olması F1 değerini yükselttiğinden sonuçların specificity ve AUC ile birlikte yorumlanması gerekmektedir.")
    r.figure("classF1", FIG / "classF1.png", "Sınıflara göre test F1 değerleri", 14)
    r.table("classes", "Sınıflara göre test sonuçları", ["Model", "Sınıf", "Precision", "Recall", "F1", "AP", "AUC", "Specificity"],
            [[{"CNN": "2D CNN"}.get(a, a), *row] for a in ("CNN", "LSTM", "RNN") for row in rows_of("docs/model/testResults.md", f"## {a}", [0, 3, 4, 5, 6, 7, 8])], [2.1, 2, 2.1, 2, 1.8, 1.8, 1.8, 2.4], range(2, 8))
    r.p("2D CNN modelinin en başarılı olduğu sınıflar 0,9401 F1 ile gitar ve 0,9373 F1 ile piyanodur. En düşük F1 değeri 0,8793 ile kemanda görülmüştür. Keman sınıfında specificity değerinin 0,7426 olması, modelin keman bulunmayan bazı kesitlerde de var kararı verdiğini göstermektedir. LSTM keman sınıfında 0,9543 recall ile en az örneği kaçırmış, buna karşılık 99 false positive üretmiştir. Vokal sınıfında 2D CNN ile dizi modelleri arasındaki fark yaklaşık 0,09 F1 düzeyine çıkmaktadır.")
    r.figure("roc", FIG / "rocCurves.png", "Test kümesinde ROC eğrileri", 13.5)
    r.p("{fig:roc} incelendiğinde 2D CNN eğrisinin dört sınıfta da en yüksek AUC değerine sahip olduğu görülmektedir. Fark keman ve vokal sınıflarında belirgindir. Gitar ve piyano sınıflarında üç modelin eğrileri birbirine daha yakındır.")
    r.figure("matrices", FIG / "confusionMatrices.png", "Test kümesinde confusion matrix grafikleri", 14.5)
    r.p("{fig:matrices} her model ve sınıf için kesit sayılarını göstermektedir. 2D CNN, 286 gitar örneğinin 267 tanesini, 285 piyano örneğinin 269 tanesini bulmuştur. Gitar bulunmayan 150 kesitin 15 tanesinde ise yanlış var kararı vermiştir. LSTM ve RNN vokal örneklerinin sırasıyla 56 ve 55 tanesini kaçırırken 2D CNN 25 örneği kaçırmıştır.")
    r.figure("distribution", FIG / "scoreDistribution.png", "2D CNN test skorlarının dağılımı ve threshold değerleri", 14)
    r.p("{fig:distribution} pozitif ve negatif örneklerin skor dağılımını vermektedir. Gitar ve piyanoda skorların büyük bölümü iki uçta toplanmaktadır. Kemanda negatif örneklerin bir kısmının 0,5 ile 0,9 arasında kalması bu sınıftaki false positive sayısını açıklamaktadır.")
    r.h2("4.2. Karşılaştırma Deneyleri")
    r.h3("4.2.1. Eğitim Stratejilerinin Karşılaştırılması")
    r.p("Seçilen modelin yanında iki ek strateji denenmiştir. İlkinde ikinci aşamanın mimarisi 20 sınıfın tamamıyla eğitilmiştir. İkincisinde bilinmeyen etiketler maskelenmemiş, negatif kabul edilmiştir. {tab:strategies} dört stratejiyi aynı test etiketleri üzerinde karşılaştırmaktadır. Birinci aşama modelleri için threshold değerleri de ikinci aşamadaki yöntemle yeniden seçilmiştir. Bu satırdaki CNN, yeniden eğitilen modeldir.")
    r.table("strategies", "Dört odak sınıfta eğitim stratejileri", ["Strateji", "Eğitim kesiti", "2D CNN macro F1", "LSTM macro F1", "RNN macro F1", "2D CNN mAP", "LSTM mAP", "RNN mAP"], [
        ["Birinci aşama, 20 sınıf", "12.006", "0,8923", "0,8770", "0,8590", "0,9309", "0,9138", "0,8998"], ["Seçilen model, 4 sınıf", "3.604", "0,9133", "0,8772", "0,8706", "0,9671", "0,9278", "0,9306"],
        ["Yeni mimari, 20 sınıf", "12.006", "0,9141", "0,8610", "0,8521", "0,9644", "0,9283", "0,9144"], ["Bilinmeyen etiket negatif, 4 sınıf", "12.006", "0,8548", "0,7151", "0,7918", "0,9644", "0,9367", "0,9358"]], [3.7, 1.8, 1.8, 1.8, 1.8, 1.7, 1.7, 1.7], range(1, 8))
    r.p("Birinci aşamadan ikinci aşamaya geçişte 2D CNN macro F1 değeri 0,8923 düzeyinden 0,9133 düzeyine yükselmiştir. LSTM modelinde F1 değişmemiş, mAP artmıştır. Birinci aşamanın 20 sınıflı 0,7060 skoru ile ikinci aşamanın dört sınıflı 0,9133 skoru arasındaki farkın büyük bölümü değerlendirilen sınıfların değişmesinden kaynaklanmaktadır. Standardization, pooling, loss ağırlığı ve mimari değişiklikleri birlikte uygulandığından her birinin ayrı katkısı ölçülmemiştir.",
        "Yeni mimari 20 sınıfla eğitildiğinde 20 sınıftaki test macro F1 değeri 2D CNN için 0,7437, LSTM için 0,6905 ve RNN için 0,6835 olmuştur. Dört odak sınıfta 2D CNN skoru seçilen modele çok yakındır. LSTM ve RNN skorları ise düşmüştür. Üç mimaride birlikte yüksek sonuç verdiği ve 2D CNN için daha yüksek specificity sağladığı için dört sınıflı model ailesi seçilmiştir.",
        "Bilinmeyen etiketlerin negatif kabul edilmesi recall değerini düşürmüştür. 2D CNN modelinin gitar recall değeri %93,4 düzeyinden %71,3 düzeyine, LSTM modelininki %92,3 düzeyinden %48,6 düzeyine inmiştir. Aynı değişiklik 2D CNN gitar false positive sayısını 15 kesitten 1 kesite indirmiştir. mAP değerlerinin yüksek kalması, kaybın önemli bir bölümünün skorların düşük değerlere kaymasıyla ilişkili olduğunu göstermektedir. Bu deneyde eğitim kesiti sayısı ve eğitim süresi de farklı olduğundan sonuç yalnızca etiket kuralına bağlanamaz.")
    r.h3("4.2.2. Ses Temsillerinin Karşılaştırılması")
    r.p("Log-Mel ve hazır VGGish vektörleri zaman ekseninde ortalama, standart sapma ve maksimum ile özetlenmiş, her temsil için logistic regression eğitilmiştir. Sonuçlar validation kümesine aittir ve threshold değeri 0,5 olarak alınmıştır.")
    r.table("representations", "Validation kümesinde ses temsilleri, F1", ["Yöntem", "Gitar", "Piyano", "Keman", "Vokal", "Macro F1"], [
        ["Log-Mel özeti, logistic regression", "0,9082", "0,9091", "0,7097", "0,8647", "0,8479"], ["VGGish özeti, logistic regression", "0,9608", "0,9517", "0,8532", "0,9481", "0,9284"], ["2D CNN, sıfırdan eğitim", "0,9590", "0,9552", "0,8678", "0,9290", "0,9278"]], [5.5, 2, 2, 2, 2, 2.5], range(1, 6))
    r.p("2D CNN, aynı log-Mel girdisini kullanan doğrusal modelden belirgin biçimde daha yüksek sonuç almıştır. Büyük ölçekli veriyle önceden eğitilmiş VGGish temsili ile sıfırdan eğitilen 2D CNN aynı threshold değerinde birbirine çok yakın skorlar vermiştir.")
    r.h2("4.3. Hata Analizi")
    r.p("Piyano ve gitarın birbirine karıştırılıp karıştırılmadığını incelemek için iki etiketi de bilinen ve en az bir enstrümanı içeren test kesitleri ayrıca değerlendirilmiştir.")
    r.table("pianoGuitar", "Piyano ve gitar etiketi bilinen test kesitlerinde iki kararı da doğru olan kesitler", ["Gerçek etiket", "Kesit", "2D CNN", "LSTM", "RNN"], [
        ["Piyano var, gitar yok", "18", "17", "18", "17"], ["Gitar var, piyano yok", "24", "21", "17", "18"], ["İkisi de var", "1", "0", "0", "0"]], [6, 2.5, 2.5, 2.5, 2.5], range(1, 5))
    r.p("Yalnızca piyano bulunan 18 kesitte hiçbir model gitar bildirmemiştir. Yalnızca gitar bulunan 24 kesitte 2D CNN gitarı 23, LSTM ve RNN 21 kesitte bulmuştur. İki enstrümanın birlikte etiketlendiği tek test kesitinde üç model de gitarı bulmuş, piyanoyu kaçırmıştır. Tek örnek, birlikte çalan enstrümanlardaki başarım hakkında genelleme yapmaya yetmemektedir.")
    r.h2("4.4. Gerçek Kayıtlarla Deneme")
    r.p("Arayüz, veri seti dışındaki tam uzunluktaki kayıtlarla da denenmiştir. {tab:songs} 2D CNN modelinin kayıt düzeyindeki skorlarını göstermektedir. Kayıtlar için doğrulanmış etiket bulunmadığından bu sonuçlar performans ölçümüne dahil edilmemiştir.")
    history = json.loads((ROOT / "docs/reports/figures/songExamples.json").read_text(encoding="utf8"))
    r.table("songs", "2D CNN modelinin tam kayıtlardaki skorları", ["Kayıt", "Süre", "Pencere", "Gitar", "Piyano", "Keman", "Vokal"], history, [6, 1.6, 1.8, 1.8, 1.8, 1.8, 1.8], range(1, 7))
    r.p("Skorlar gitar için %53,9, piyano için %51,0, keman için %50,6 ve vokal için %45,2 threshold değerleriyle karşılaştırılmaktadır. Valse kaydında piyanonun yanında gitar için de %87,3 skor üretilmiş, RNN aynı kayıtta gitar bildirmemiştir. Mimariler arasındaki bu farklılık, kayıt düzeyindeki kararların dinlenerek denetlenmesi gerektiğini göstermektedir.")
    r.h2("4.5. Geliştirme ve Çalışma Ortamı")
    r.p("Proje Python 3.12.10 ile Windows 11 üzerinde geliştirilmiştir. Eğitim ve ölçümler NVIDIA GeForce RTX 3070 Laptop ekran kartında, PyTorch 2.11.0 ve CUDA 12.8 ile yapılmıştır. Kod düzenleme için Visual Studio Code, sürüm kontrolü için Git kullanılmıştır. Arayüz HTML, CSS ve JavaScript ile yazılmıştır.")
    r.table("commands", "Projenin çalıştırılma adımları", ["Adım", "Komut"], [
        ["Bağımlılıkların kurulması", "python -m pip install -r requirements.txt"], ["Veri bölümlerinin hazırlanması", "python -m src.data.prepareSplits"], ["Log-Mel cache üretimi", "python -m src.data.prepareFeatures"],
        ["RNN eğitimi", "python -m src.model.train.trainRnn --run openMicRnn4c --epochs 35 --patience 10"], ["LSTM eğitimi", "python -m src.model.train.trainLstm --run openMicLstm4c --epochs 35 --patience 10"], ["2D CNN eğitimi", "python -m src.model.train.trainCnn --run openMicCnn4c --epochs 35 --patience 10"],
        ["Threshold seçimi", "python -m src.model.validation.selectThresholds"], ["Test değerlendirmesi", "python -m src.model.test.evaluateTest"], ["Web arayüzünün başlatılması", "python -m web.serveApp"]], [5, 11])
    r.h2("4.6. Sonuç ve Gelecek Çalışmalar")
    r.p("Projede müzik kayıtlarında gitar, piyano, keman ve vokal varlığını tahmin eden bir sistem geliştirilmiş ve üç derin öğrenme mimarisi aynı koşullarda karşılaştırılmıştır. En yüksek test başarımı 0,9133 macro F1 ile 2D CNN modelinde elde edilmiştir. Bu sonuç, enstrümanların ayırt edilmesinde komşu zaman ve frekans bölgelerini birlikte işleyen filtrelerin bu veri üzerinde dizi modellerinden daha uygun olduğunu göstermektedir. LSTM ile RNN arasındaki farkın küçük kalmasında iki modelde de aynı pooling yapısının kullanılması etkili olmuş olabilir, ancak bu etki ayrı bir deneyle ölçülmemiştir.",
        "Sonuçlar tek seed ile yapılan eğitimlere ve veri setindeki bilinen etiketlere dayanmaktadır. Keman sınıfındaki false positive oranı ve birlikte çalan enstrümanlara ait etiketli örneklerin azlığı sistemin başlıca sınırlılıklarıdır.",
        "Gelecek çalışmalarda eğitimlerin farklı seed değerleriyle yinelenmesi, uygulanan değişikliklerin katkısının ayrı ayrı ölçülmesi, eksik etiketlerin dinlenerek tamamlanması ve Türk müziği enstrümanlarını içeren kayıtların eklenmesi planlanabilir. Kaynak ayırma ve nota çıkarımı da sistemin üzerine kurulabilecek ayrı çalışma alanlarıdır.")
    r.h2("4.7. Kaynak Kodlar")
    r.p("Projenin bütün kaynak kodlarına, eğitilmiş model dosyalarına ve kurulum adımlarına GitHub üzerinde https://github.com/LyeusV/dlProject adresinden de erişilebilmektedir.",
        "Bu bölümde veri hazırlama, eğitim, değerlendirme, inference ve web arayüzü kodları ile 20 sınıflı deneylerin kodları verilmiştir. old klasörü birinci aşamaya, try klasörü yeni mimarinin 20 sınıfla eğitildiği deneye aittir. Web sayfası buildWebApp.py tarafından üretildiği için üretilen HTML dosyası ayrıca eklenmemiştir. Sunum ve rapor belgelerini oluşturan yardımcı betikler sistemin çalışmasına katılmadığından listeye alınmamıştır.")
    files = [f"src/{name}.py" for name in (
        "data/audioFeatures", "data/prepareSplits", "data/prepareFeatures", "data/inspectFeatures", "model/train/trainLstm", "model/train/trainRnn", "model/train/trainCnn",
        "model/evaluateModels", "model/validation/selectThresholds", "model/validation/compareRepresentations", "model/test/evaluateTest", "model/test/evaluatePianoGuitar", "model/predictAudio")]
    files += ["web/serveApp.py", "web/buildWebApp.py", "try/src/trainAndEvaluate20c.py"]
    files += [f"old/src/{name}.py" for name in ("audioFeatures", "readCache", "historicalModels", "trainLstm", "trainRnn", "trainCnn", "evaluateValidation", "compareAudio", "serveApp")]
    for i, name in enumerate(files, 1):
        r.code(ROOT / name, f"4.7.{i}. {name}")


def main():
    topic = "Derin Öğrenme Tabanlı Çoklu Müzik Enstrümanı Tespiti ve Sınıflandırılması"
    report = Report("Derin Öğrenmeye Giriş | Proje Raporu", REFERENCES)
    report.cover(FIG / "universityLogo.png", ["T.C.", "NİĞDE ÖMER HALİSDEMİR ÜNİVERSİTESİ", "MÜHENDİSLİK FAKÜLTESİ", "BİLGİSAYAR MÜHENDİSLİĞİ BÖLÜMÜ"], "PROJE RAPORU", topic, [
        ("Hazırlayan:", "Ömer Faruk Çağdaş – 230610021"), ("Ders:", "Derin Öğrenmeye Giriş"), ("Danışman:", "Doç. Dr. Yeşim DOKUZ"), ("Tarih:", "25.12.2026")])
    for part in (planning, analysis, design, implementation):
        part(report)
    report.save(OUT, dict(title=topic, author="Ömer Faruk Çağdaş", subject="Derin Öğrenmeye Giriş proje raporu", comments=""))
    finish(OUT, "--pdf" in sys.argv)


if __name__ == "__main__":
    main()
