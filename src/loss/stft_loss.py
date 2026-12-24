import torch
from torch import Tensor

from modules.stft import FeatureSpec

def mag_phs_loss(target: FeatureSpec, output: FeatureSpec) -> tuple[Tensor, Tensor]:
    """
    Decouples magnitude and phase loss.
    Minimum is achieved when both losses are 0.
    However, if phase is unpredictable, magnitude is still optimised.
    Note that the standard ||c1-c2||^2 formulation does not have this property, as under random phase
    and constant magnitude, the minimum loss would be acheived with output 0.

    Interestingly enough, this loss formulation is equivalent to the standard ||c1-c2||^2 if we replace
    target.log_mag.square() with target.log_mag * output.log_mag. This implies that the fix changes the
    phase loss to be dependent on the target magnitude only instead of the geometric mean of both the
    target and output magnitudes, so the network can't "cheat" the phase loss by reducing the magnitude.
    """
    mag_loss = (target.log_mag - output.log_mag).square()
    phs_loss = 2 * target.log_mag.square() * (1.0 - torch.cos(target.phase - output.phase))
    return mag_loss.sum(dim=-1).mean(), phs_loss.sum(dim=-1).mean()
