import torch
from torch import nn, Tensor


def feature_match_loss(real: Tensor, fake: Tensor) -> Tensor:
    """
    L1 loss between real and fake features, agnostic to mismatch amplitude.
    This makes it robust for the moving target that is the discriminator.
    """
    return torch.abs(real - fake).sum(dim=-1).mean()

class GANLoss:
    @staticmethod
    def gen_loss(fake: Tensor) -> Tensor:
        """
        Computes the loss for the generator. To be fed a tensor coupled with the generator,
        computed with a frozen (no grad) discriminator.
        :param fake: the logits produced by the frozen discriminator with fake input.
        :return: The loss for the generator.
        """
        ...

    @staticmethod
    def disc_loss(real: Tensor, fake: Tensor) -> Tensor:
        """
        Computes the loss for the discriminator. To be fed a tensor decoupled from the generator,
        computed with a hot (with grad) discriminator.
        :param real: The logits produced by the discriminator with real input
        :param fake: The logits produced by the discriminator with fake input
        :return: The loss for the discriminator.
        """
        ...


class ClampedHingeLoss(GANLoss):
    """
    Clamped hinge loss, as per the vocos paper.
    paper link: https://arxiv.org/html/2306.00814v3
    implementation: https://github.com/gemelo-ai/vocos/blob/main/vocos/loss.py
    """
    @staticmethod
    def gen_loss(fake: Tensor) -> Tensor:
        return torch.clamp_min(1 - fake, 0).sum(dim=-1).mean()

    @staticmethod
    def disc_loss(real: Tensor, fake: Tensor) -> Tensor:
        return (torch.clamp_min(1 - real, 0).sum(dim=-1).mean() +
                torch.clamp_min(1 + fake, 0).sum(dim=-1).mean())
