"""Twenty-class OpenMIC architectures from f93fa54."""
from torch import nn

from audioFeatures import BANDS


class InstrumentLstm(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.lstm = nn.LSTM(BANDS, hidden, batch_first=True)
        self.classifier = nn.Linear(hidden, outputs)

    def forward(self, features):
        sequence, _ = self.lstm(features)
        return self.classifier(sequence.mean(dim=1))


class InstrumentRnn(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.rnn = nn.RNN(BANDS, hidden, batch_first=True, nonlinearity="tanh")
        self.classifier = nn.Linear(hidden, outputs)

    def forward(self, features):
        sequence, _ = self.rnn(features)
        return self.classifier(sequence.mean(dim=1))


class InstrumentCnn(nn.Module):
    def __init__(self, hidden, outputs):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=(2, 1), padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 4)),
        )
        self.classifier = nn.Linear(hidden * 4, outputs)

    def forward(self, features):
        pooled = self.features(features.unsqueeze(1))
        return self.classifier(pooled.flatten(1))
