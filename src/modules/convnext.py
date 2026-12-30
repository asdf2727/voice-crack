import torch
from torch import nn, Tensor

from .ffn import StandardFFN


class GroupedLinear(nn.Module):
    """Copied over from torch.nn.Linear, adapted to work with separate weights for each row"""
    def __init__(self, in_features: int, out_features: int, n_rows: int) -> None:
        super().__init__()
        bound = in_features ** -0.5
        self.weight = nn.Parameter(torch.empty((out_features, in_features, n_rows)).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(out_features, n_rows).uniform_(-bound, bound))

    def forward(self, x: Tensor) -> Tensor:
        return torch.einsum("...in,oin->...on", x, self.weight) + self.bias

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
        self.up_proj = nn.Linear(slice[0], bottleneck[0])
        self.act = nn.GELU()
        self.cnhl_gate = GroupedLinear(bottleneck[1], slice[1], bottleneck[0])
        self.down_proj = nn.Linear(bottleneck[0], slice[0])
        with torch.no_grad():
            self.down_proj.weight *= scale
            self.down_proj.bias *= scale
        self.latency = time_kernel[0] - 1

    def forward(self, x: Tensor) -> Tensor:
        """(B?, T, F, C) -> (B?, T, F, C)"""
        skip = x[..., self.latency:, :, :]
        x = x.swapdims(-2, -1) # (B?, T, K, F)
        if isinstance(self.t_conv, nn.Conv1d):
            # For time_kernel[1] == 1, the two operations are commutative, this configuration uses less compute
            x = self.up_proj(x)
            x = x.swapdims(-3, -1)
            shp = x.shape[0:-2]
            x = x.flatten(0, -3)
            x = self.t_conv(x) # conv is (B?*F, K, T)
            x = x.unflatten(0, shp).swapdims(-3, -1)
        else:
            x = self.t_conv(x.swapdims(-3, -2)).swapdims(-3, -2) # conv is (B?, K, T, F)
            x = self.up_proj(x)
        x = self.act(x)
        # The two linear layers are commutative, this configuration uses less compute.
        x = self.cnhl_gate(x)
        x = self.down_proj(x)
        return skip + x.swapdims(-2, -1)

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
        """(B?, T, F, C) -> (B?, T, F, C)"""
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
        """(B?, T, C) -> (B?, T, C)"""
        return x[..., self.latency:, :] + self.ffn(self.dw_conv(x.movedim(-2, -1)).movedim(-1, -2))
