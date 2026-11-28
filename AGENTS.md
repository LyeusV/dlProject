# dlProject çalışma kuralları

Derin Öğrenmeye Giriş projesinin ilk hedefi, müzik kesitinde enstrüman ve vokal varlığını tahmin etmektir. Ders teslimleri için [yönergeyi](docs/project/courseRequirements.md), sıradaki işler için [planı](docs/project/plans.md) kullan.

- Proje dosyalarına İngilizce, ASCII ve camelCase ad ver. Araçların tanıdığı AGENTS.md ve .gitignore gibi standart adları koru.
- Eğitim, değerlendirme ve çıkarım kodlarını src içinde geliştir. HTML/JS kullanıcı arayüzü web içinde, yerel model çıktıları models içinde tutulur. Eğitim ve çıkarım aynı ses dönüşümünü ve sınıf sırasını kullanır.
- OpenMIC kaynaklarını dataset içinde özgün adlarıyla sakla. Bilinmeyen kesit-sınıf çiftlerini kayıp ve metriklerden maskele. Resmî testi model ve eşik seçimi tamamlanıncaya kadar ayır.
- Ölçülen veri sayılarını, ön işleme kararlarını, deney ayarlarını ve sonuçları docs içinde kaynak ve deney bilgisiyle kaydet. Büyük indirmeler ve uzun eğitimlerden önce süre ve kaynak beklentisini paylaş.
