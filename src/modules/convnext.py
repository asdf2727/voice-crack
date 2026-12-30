from torch import nn, Tensor

from modules.ffn import StandardFFN

class MyConv(nn.Module):
    def __init__(self,
                 slice: tuple[int, int],
                 bottleneck: tuple[int, int] = (0, 8),
                 time_kernel: tuple[int, int] = (7, 1),
                 scale: float = 1e-6):
        if bottleneck[0] == 0:
            bottleneck = (slice[0], bottleneck[1])
        super().__init__()
        if time_kernel[1] == 1:
            self.t_conv = nn.Conv1d(slice[1], bottleneck[1], time_kernel[0])
        else:
            self.t_conv = nn.Conv2d(slice[1], bottleneck[1], time_kernel, padding=(0, time_kernel[1] // 2))
        self.f_lin = nn.Linear(slice[0], bottleneck[0])
        self.ffn = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(bottleneck[1], slice[1], 1, groups=bottleneck[0]),
            nn.Linear(bottleneck[0], slice[0])
        )
        with torch.no_grad():
            self.ffn[-1].weight *= scale
            self.ffn[-1].bias *= scale
        self.latency = time_kernel[0] - 1

    def forward(self, x: Tensor) -> Tensor:
        """(B?, T, F, K) -> (B?, T, F, K)"""
        skip = x[..., self.latency:, :, :]
        x = x.swapdim(-2, -1) # (B?, T, K, F)
        x = self.f_lin(x)
        if isinstance(self.up_conv, nn.Conv1d):
            # conv is (B?, F, K, T)
            x = self.up_conv(x.swapdim(-3, -1).swapdim(-3, -1)
        else:
            # conv is (B?, K, T, F)
            x = self.up_conv(x.swapdim(-3, -2)).swapdim(-3, -2)
        x = self.ffn(x)
        return skip + x.swapdim(-2, -1)

class ConvNeXt2D(nn.Module):
    def __init__(self,
                 channels: int,
                 kernel: tuple[int, int] | int = 7,
                 hidden: int | None = None,
                 scale: float = 1e-6):
        if isinstance(kernel, int):
            kernel = (kernel, kernel)
        if hidden is None:
            hidden = 2 * channels
        super().__init__()
        self.dw_conv = nn.Conv2d(channels, channels, kernel, padding=(0, kernel[1] // 2), groups=channels)
        self.ffn = StandardFFN(channels, hidden, scale=scale)
        self.latency = kernel[1] - 1

    def forward(self, x: Tensor) -> Tensor:
        """(B?, T, F, K) -> (B?, T, F, K)"""
        return x[..., self.latency:, :, :] + self.ffn(self.dw_conv(x.movedim(-1, -3)).movedim(-3, -1))

class ConvNeXt1D(nn.Module):
    def __init__(self,
                 channels: int,
                 kernel: int = 7,
                 hidden: int | None = None,
                 scale: float = 1e-6):
        if hidden is None:
            hidden = 2 * channels
        super().__init__()
        self.dw_conv = nn.Conv1d(channels, channels, kernel, groups=channels)
        self.ffn = StandardFFN(channels, hidden, scale=scale)
        self.latency = kernel - 1

    def forward(self, x: Tensor) -> Tensor:
        """(B?, T, K) -> (B?, T, K)"""
        return x[..., self.latency:, :] + self.ffn(self.dw_conv(x.movedim(-2, -1)).movedim(-1, -2))
