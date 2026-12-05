from torch import nn

from model import BaseWavelength, MobileNetv3BaseWavelengthLite


class PredictHR(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.spatial = BaseWavelength(pretrained=pretrained)
        self.flatten = nn.Flatten(start_dim=1)

    def forward(self, x):
        return self.spatial(x)


class MobileNetv3PredictHR(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.spatial = MobileNetv3BaseWavelengthLite(pretrained=pretrained)
        self.flatten = nn.Flatten(start_dim=1)

    def forward(self, x):
        return self.spatial(x)
