"""Three-block CNN. Return raw logits for numerically stable binary cross entropy."""
from torch import nn


class LivenessCNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        for inputs, outputs in ((3, 16), (16, 32), (32, 64)):
            blocks.extend([
                nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ])
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Linear(64 * 14 * 14, 1)

    def forward(self, crops):
        features = self.features(crops)
        return self.classifier(features.flatten(1)).squeeze(1)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
