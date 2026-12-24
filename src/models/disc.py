import torch
from torch import nn, Tensor
import torch.nn.functional as F

from modules.stft import FeatureSpec

class STFTDiscriminator(nn.Module):
    """
    Convolutional discriminator for STFT features, adapted from https://arxiv.org/html/2210.13438v1
    """
    def __init__(self, channels: int):
        super().__init__()
        in_chnls = FeatureSpec.feat_count()
        self.convs = nn.ModuleList([
            nn.Conv2d(in_chnls, channels, (3, 9), (1, 1), (0, 4)),
            nn.Conv2d(channels, channels, (3, 9), (1, 2), (0, 4)),
            nn.Conv2d(channels, channels, (3, 9), (1, 2), (0, 4), (2, 1)),
            nn.Conv2d(channels, channels, (3, 9), (1, 2), (0, 4), (4, 1)),
            nn.Conv2d(channels, channels, (3, 3), (1, 1), (0, 1)),
        ])
        self.last_conv = nn.Conv2d(channels, 1, (3, 3), (1, 1), (0, 1))

    def features(self, spec: FeatureSpec) -> list[Tensor]:
        feat = spec.swapdims(-1, -3) # F, T, C -> C, T, F
        feats: list[Tensor] = []
        for layer in self.convs:
            feat = F.leaky_relu(layer(feat), 0.2)
            feats.append(feat)
        return feats

    def forward(self, spec: FeatureSpec) -> tuple[list[Tensor], Tensor]:
        features = self.features(spec)
        logits = self.last_conv(features[-1])
        logits = logits.swapdims(-1, -3).flatten(-2) # C(1), T, F -> F, T
        return features, logits
