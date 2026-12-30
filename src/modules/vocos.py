from torch import nn

from modules.convnext import *

class Vocos(nn.Sequential):
    def __init__(self,
                 layers: int,
                 channels: int,
                 kernel: int = 7,
                 hidden: int | None = None):
        scale = 1 / layers
        super().__init__(*[ConvNeXt1D(channels, kernel, hidden, scale) for _ in range(layers)])
        self.latency = (kernel - 1) * layers

class MyStack(nn.Sequential):
    def __init__(self,
                 layers: int,
                 slice: tuple[int, int],
                 bottleneck: tuple[int, int] = (0, 8),
                 time_kernel: tuple[int, int] = (7, 1),
                 hidden: int | None = None):
        scale = 1 / layers
        super().__init__(*[ConvNeXt2D(slice, bottleneck, time_kernel, scale) for _ in range(layers)])
        self.latency = (time_kernel[0] - 1) * layers
