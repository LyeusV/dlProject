# Seçilen LSTM için doğrulama sonuçları

openMicLstmFull03Best.pt (epoch 47), 2.906 doğrulama kesiti. Yalnızca bilinen etiketler puanlandı. Her iki yöntemde de eşik 0,5. Referans her sınıf için 12.006 eğitim kesitindeki bilinen etiketler arasında pozitif oranını kullanır. Pozitif tahmin yoksa precision ve F1 sıfır yazıldı.

- LSTM: macro F1 0.6409, kayıp 0.5298, accuracy %74.21
- Sınıf sıklığı: macro F1 0.2745, kayıp 0.6295, accuracy %66.78

| Sınıf | Bilinen | Gerçek var | Tahmin var | Precision | Recall | F1 | Referans F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| accordion | 294 | 67 | 65 | 0.492 | 0.478 | 0.485 | 0.000 |
| banjo | 337 | 118 | 112 | 0.625 | 0.593 | 0.609 | 0.000 |
| bass | 278 | 96 | 54 | 0.630 | 0.354 | 0.453 | 0.000 |
| cello | 258 | 87 | 131 | 0.534 | 0.805 | 0.642 | 0.000 |
| clarinet | 294 | 59 | 48 | 0.292 | 0.237 | 0.262 | 0.000 |
| cymbals | 260 | 168 | 174 | 0.879 | 0.911 | 0.895 | 0.785 |
| drums | 242 | 162 | 174 | 0.897 | 0.963 | 0.929 | 0.802 |
| flute | 320 | 83 | 107 | 0.393 | 0.506 | 0.442 | 0.000 |
| guitar | 274 | 205 | 192 | 0.917 | 0.859 | 0.887 | 0.856 |
| mallet_percussion | 259 | 100 | 107 | 0.579 | 0.620 | 0.599 | 0.000 |
| mandolin | 385 | 144 | 140 | 0.529 | 0.514 | 0.521 | 0.000 |
| organ | 267 | 64 | 42 | 0.452 | 0.297 | 0.358 | 0.000 |
| piano | 218 | 135 | 146 | 0.911 | 0.985 | 0.947 | 0.765 |
| saxophone | 325 | 150 | 159 | 0.642 | 0.680 | 0.660 | 0.000 |
| synthesizer | 215 | 140 | 140 | 0.879 | 0.879 | 0.879 | 0.789 |
| trombone | 426 | 122 | 153 | 0.497 | 0.623 | 0.553 | 0.000 |
| trumpet | 419 | 163 | 195 | 0.564 | 0.675 | 0.615 | 0.000 |
| ukulele | 349 | 111 | 81 | 0.506 | 0.369 | 0.427 | 0.000 |
| violin | 269 | 145 | 156 | 0.756 | 0.814 | 0.784 | 0.700 |
| voice | 233 | 153 | 177 | 0.814 | 0.941 | 0.873 | 0.793 |
