import torch
import torch.nn as nn


class TeachingCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(1, 32, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Global average pooling
            nn.AdaptiveAvgPool2d(1)
        )

        self.classifier = nn.Linear(128, 10)

    def forward(self, x):

        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x


if __name__ == "__main__":

    model = TeachingCNN()
    model.eval()

    sample = torch.randn(2, 1, 28, 28)

    with torch.no_grad():
        output = model(sample)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(model)
    print("Output shape:", output.shape)
    print("Trainable parameters:", parameters)