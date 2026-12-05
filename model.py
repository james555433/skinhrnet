import torch.nn as nn
import torchvision.models as vision_models

from module import TimeDistributed


class BaseWavelength(nn.Module):
    def __init__(self, in_channels=3, time_steps=450, pretrained=True):
        super().__init__()
        del in_channels
        self.sequence = TimeDistributed(
            nn.Sequential(
                nn.Conv2d(2048, 1024, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(1024),
                nn.Conv2d(1024, 512, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(512),
                nn.Conv2d(512, 256, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(256),
                nn.Conv2d(256, 64, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(64),
                nn.Conv2d(64, 32, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=0),
                nn.ReLU(),
            ),
            time_steps=time_steps,
        )
        self.conv3d_1 = nn.Conv3d(
            in_channels=450, out_channels=450, kernel_size=(17, 1, 1), stride=1, padding=0
        )
        self.conv3d_2 = nn.Conv3d(
            in_channels=450, out_channels=450, kernel_size=(16, 1, 1), stride=1, padding=0
        )
        self.flatten = nn.Flatten(start_dim=1)

        weights = (
            vision_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )
        backbone = vision_models.resnet50(weights=weights)
        backbone = list(backbone.children())[:-2]
        self.td_res50 = TimeDistributed(
            nn.Sequential(*backbone), time_steps=time_steps
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.td_res50(x)
        x = self.sequence(x)
        x = self.conv3d_1(x)
        x = self.relu(x)
        x = self.conv3d_2(x)
        return self.flatten(x)


class MobileNetv3BaseWavelengthLite(nn.Module):
    def __init__(self, in_channels=3, time_steps=450, pretrained=True):
        super().__init__()
        del in_channels
        self.sequence = TimeDistributed(
            nn.Sequential(
                nn.Conv2d(576, 256, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(256),
                nn.Conv2d(256, 128, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(128),
                nn.Conv2d(128, 32, kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=0),
                nn.ReLU(),
            ),
            time_steps=time_steps,
        )
        self.conv3d_1 = nn.Conv3d(
            in_channels=450, out_channels=450, kernel_size=(17, 1, 1), stride=1, padding=0
        )
        self.conv3d_2 = nn.Conv3d(
            in_channels=450, out_channels=450, kernel_size=(16, 1, 1), stride=1, padding=0
        )
        self.flatten = nn.Flatten(start_dim=1)

        weights = (
            vision_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )
        backbone = vision_models.mobilenet_v3_small(weights=weights)
        backbone = list(backbone.children())[:-2]
        self.td_backbone = TimeDistributed(
            nn.Sequential(*backbone), time_steps=time_steps
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.td_backbone(x)
        x = self.sequence(x)
        x = self.conv3d_1(x)
        x = self.relu(x)
        x = self.conv3d_2(x)
        return self.flatten(x)
