import torch
from torch import nn, Tensor

from typing import Callable
import numpy as np
from matplotlib import pyplot, colors

def _wrap_angle(angle: Tensor) -> Tensor:
    return (angle + torch.pi).remainder(2 * torch.pi) - torch.pi

def _show_hsv(hsv: np.ndarray):
    rgb = colors.hsv_to_rgb(hsv)
    h, w = rgb.shape[:2]
    dpi = 100
    fig = pyplot.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(rgb, origin="lower", interpolation="none")
    pyplot.show()

class ComplexSpec(Tensor):
    __torch_function__ = torch._C._disabled_torch_function_impl
    def to_out_feats(self, eps: float = 1e-8) -> OutFeatureSpec:
        mag = self.abs().clamp_min(eps)
        log_mag = mag.log1p()
        unit_c = self / mag
        return torch.stack((
            log_mag,
            unit_c.real, unit_c.imag
        ), dim=-1).movedim(-2, -3).as_subclass(OutFeatureSpec)

    def to_in_feats(self, eps: float = 1e-8) -> InFeatureSpec:
        mag = self.abs().clamp_min(eps)
        log_mag = mag.log1p()
        unit_c = self / mag
        phs = self.angle()
        init_phs = torch.zeros_like(phs[..., :1])
        phs_diff = _wrap_angle(phs.diff(prepend=init_phs))
        return torch.stack((
            log_mag,
            unit_c.real, unit_c.imag,
            phs, phs_diff
        ), dim=-1).movedim(-2, -3).as_subclass(InFeatureSpec)

class OutFeatureSpec(Tensor):
    __torch_function__ = torch._C._disabled_torch_function_impl
    @property
    def log_mag(self) -> Tensor:
        return Tensor(self[..., 0])
    @property
    def unit_c_real(self) -> Tensor:
        return Tensor(self[..., 1])
    @property
    def unit_c_imag(self) -> Tensor:
        return Tensor(self[..., 2])
    @property
    def unit_c(self) -> Tensor:
        return torch.complex(self.unit_c_real, self.unit_c_imag)

    @property
    def phase(self) -> Tensor:
        return torch.atan2(self.unit_c_imag, self.unit_c_real)

    def to_complex(self) -> ComplexSpec:
        return torch.polar(self.log_mag.expm1(), self.phase).movedim(-2, -1).as_subclass(ComplexSpec)

    def to_in_feats(self) -> InFeatureSpec:
        phs = self.phase
        init_phs = torch.zeros_like(phs[..., :1, :])
        phs_diff = _wrap_angle(phs.diff(dim=-2, prepend=init_phs))
        return torch.cat((
            self, phs.unsqueeze(-1), phs_diff.unsqueeze(-1)
        ), dim=-1).as_subclass(InFeatureSpec)

class InFeatureSpec(OutFeatureSpec):
    @property
    def phase(self) -> Tensor:
        return Tensor(self[..., 3])
    @property
    def phase_diff(self) -> Tensor:
        return Tensor(self[..., 4])

    def _to_hsv(self) -> np.ndarray:
        log_mag = self.log_mag.cpu().numpy()
        phs_diff = self.phase_diff.cpu().numpy()
        abs_log_mag = np.abs(log_mag)
        log_mag_sign = (1 + np.sign(log_mag)) / 2
        h = ((phs_diff + np.pi * log_mag_sign) / (2 * np.pi) + 0.5) % 1
        s = np.ones_like(h)
        v = abs_log_mag / abs_log_mag.max()
        return np.stack([h, s, v], axis=-1).transpose(1, 0, 2)

    def show_hsv(self):
        _show_hsv(self._to_hsv())


class STFT(nn.Module):
    def __init__(self, n_fft: int, win_chunks: int = 1,
                 window: Callable[[int], Tensor] = torch.hamming_window):
        super().__init__()
        self.hop = n_fft // win_chunks
        self.n_fft = n_fft
        self.register_buffer("window", window(self.n_fft))

    @property
    def out_freq(self) -> int:
        return self.n_fft // 2 + 1

    def stft(self, x: Tensor) -> ComplexSpec:
        return torch.stft(
            x,
            self.n_fft,
            self.hop,
            self.n_fft,
            self.window,
            center=False,
            onesided=True,
            return_complex=True
        ).as_subclass(ComplexSpec)

    def forward(self, x: Tensor) -> InFeatureSpec:
        return self.stft(x).to_in_feats()


class ISTFT(nn.Module):
    def __init__(self, enc: STFT):
        super().__init__()
        self.hop = enc.hop
        self.n_fft = enc.n_fft
        self.register_buffer("window", enc.window.clone())

    @property
    def in_freq(self) -> int:
        return self.n_fft // 2 + 1

    def istft(self, x: Tensor, length: int | None = None) -> Tensor:
        return torch.istft(
            x,
            self.n_fft,
            self.hop,
            self.n_fft,
            self.window,
            center=False,
            onesided=True,
            length=length
        )

    def forward(self, x: OutFeatureSpec) -> Tensor:
        return self.istft(x.to_complex())
