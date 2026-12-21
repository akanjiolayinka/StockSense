import torch
import torch.nn as nn
import torch.nn.functional as F


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features, skip):
        features = F.interpolate(
            features, size=skip.shape[-2:], mode="bilinear", align_corners=False
        )
        return self.block(torch.cat((features, skip), dim=1))


class TaskDecoder(nn.Module):
    def __init__(self, output_channels, decoder_channels=128):
        super().__init__()
        channels = max(decoder_channels // 2, 16)
        self.up_layer3 = UpBlock(512, 256, channels * 2)
        self.up_layer2 = UpBlock(channels * 2, 128, channels)
        self.up_layer1 = UpBlock(channels, 64, channels // 2)
        self.up_stem = UpBlock(channels // 2, 64, channels // 2)
        self.head = nn.Sequential(
            nn.Conv2d(channels // 2, channels // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, output_channels, 1),
        )

    def forward(self, features, output_size):
        value = self.up_layer3(features["layer4"], features["layer3"])
        value = self.up_layer2(value, features["layer2"])
        value = self.up_layer1(value, features["layer1"])
        value = self.up_stem(value, features["stem"])
        value = F.interpolate(value, size=output_size, mode="bilinear", align_corners=False)
        return self.head(value)
