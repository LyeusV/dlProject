# Eğitim koşuları

| Model | Epoch | En iyi epoch | En iyi doğrulama macro F1 (@0,5) | Eğitim ve doğrulama (dk) | Duruş |
|---|---:|---:|---:|---:|---|
| CNN | 98 | 88 | 0.5016 | 28.27 | Erken durdurma |
| LSTM | 97 | 87 | 0.3303 | 7.45 | Erken durdurma |
| RNN | 100 | 97 | 0.2800 | 5.94 | Epoch üst sınırı |
