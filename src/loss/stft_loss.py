import torch
from torch import Tensor

from modules.stft import InFeatureSpec, OutFeatureSpec

def mag_phs_loss(target: InFeatureSpec, output: OutFeatureSpec) -> tuple[Tensor, Tensor]:
    """
    Decouples magnitude and phase loss.
    Minimum is achieved when both losses are 0.
    However, if phase is unpredictable, magnitude is still optimised.
    Note that the standard ||c1-c2||^2 formulation does not have this property.
    """
    mag_loss = (target.log_mag - output.log_mag).square()
    phs_loss = 2 * target.log_mag.square() * (1.0 - torch.cos(target.phase - output.phase))
    return mag_loss.sum(dim=-1).mean(), phs_loss.sum(dim=-1).mean()
