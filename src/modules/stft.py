import torch
from torch import nn, Tensor

import numpy as np
from matplotlib import pyplot, colors

def _wrap_angle(angle: Tensor) -> Tensor:
    return (angle + torch.pi).remainder(2 * torch.pi) - torch.pi

def _show_hsv(hsv: np.ndarray):
    rgb = colors.hsv_to_rgb(hsv)
    h, w = rgb.shape[:2]
    dpi = 100
    fig = pyplot.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.imshow(rgb, origin="lower", interpolation="none")
    pyplot.show()

class ComplexSpec(Tensor):
    """(B?, T, F)"""
    __torch_function__ = torch._C._disabled_torch_function_impl
    def to_feats(self, eps: float = 1e-8) -> FeatureSpec:
        mag = self.abs().clamp_min(eps)
        log_mag = mag.log1p()
        unit_c = self / mag
        return torch.stack((
            log_mag,
            unit_c.real, unit_c.imag
        ), dim=-1).movedim(-2, -3).as_subclass(FeatureSpec)

class FeatureSpec(Tensor):
    """(B?, T, F, C)"""
    __torch_function__ = torch._C._disabled_torch_function_impl
    @property
    def log_mag(self) -> Tensor:
        """(B?, T, F)"""
        return Tensor(self[..., 0])
    @property
    def unit_c_real(self) -> Tensor:
        """(B?, T, F)"""
        return Tensor(self[..., 1])
    @property
    def unit_c_imag(self) -> Tensor:
        """(B?, T, F)"""
        return Tensor(self[..., 2])
    @property
    def unit_c(self) -> Tensor:
        """(B?, T, F)"""
        return torch.complex(self.unit_c_real, self.unit_c_imag)

    @staticmethod
    def feat_count() -> int:
        return 3

    @property
    def phase(self) -> Tensor:
        """(B?, T, F)"""
        return torch.atan2(self.unit_c_imag, self.unit_c_real)

    def to_complex(self) -> ComplexSpec:
        return torch.polar(self.log_mag.expm1(), self.phase).movedim(-2, -1).as_subclass(ComplexSpec)

    def _to_hsv(self) -> np.ndarray:
        log_mag = self.log_mag.cpu().detach().numpy()
        phase = self.phase
        init_phs = torch.zeros_like(phase[..., :1, :])
        phs_diff = _wrap_angle(phase.diff(dim=-2, prepend=init_phs)).cpu().detach().numpy()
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
                 window: Tensor | None = None):
        super().__init__()
        self.hop = n_fft // win_chunks
        self.n_fft = n_fft
        if window is None:
            window = torch.hann_window(n_fft, periodic=True)
            #window = torch.sin(torch.linspace(0, np.pi, n_fft))
        self.register_buffer('window', window)

    @property
    def freq(self) -> int:
        return self.n_fft // 2 + 1

    def stft(self, x: Tensor) -> FeatureSpec:
        """(B?, T) -> (B?, T, F, C)"""
        return torch.stft(
            x,
            self.n_fft,
            self.hop,
            self.n_fft,
            self.window,
            pad_mode='constant',
            onesided=True,
            return_complex=True
        ).as_subclass(ComplexSpec).to_feats()

    def istft(self, x: FeatureSpec) -> Tensor:
        """(B?, T, F, C) -> (B?, T)"""
        return torch.istft(
            x.to_complex(),
            self.n_fft,
            self.hop,
            self.n_fft,
            self.window,
            onesided=True
        )

    def forward(self, x: Tensor) -> FeatureSpec:
        """(B?, T) -> (B?, T, F, C)"""
        return self.stft(x)
