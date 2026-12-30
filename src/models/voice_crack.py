import torch
from torch import nn, Tensor

from loss import *
from modules import *
from .disc import STFTDiscriminator

class VoiceCrack(nn.Module):
    def __init__(self,
                 n_fft: int,
                 win_chunks: int,
                 n_bottleneck: int | None = None,
                 enc_layers: int = 8,
                 dec_layers: int = 16,
                 disc_channels: int = 32,
                 stft_window: Tensor | None = None):
        super().__init__()
        self.n_fft = n_fft
        self.win_chunks = win_chunks
        self.enc_layers = enc_layers
        self.dec_layers = dec_layers
        self.n_bottleneck = n_bottleneck
        self.disc_channels = disc_channels
        self.step_cnt = 0

        self.stft = STFT(n_fft, win_chunks, stft_window)
        slice = (self.stft.freq, FeatureSpec.feat_count())
        self.enc_vocos = MyStack(self.enc_layers, slice)
        self.bottleneck = VAE(slice[0] * slice[1], latent_dim=n_bottleneck)
        self.dec_vocos = MyStack(self.dec_layers, slice)
        self.vae_prior = vae_loss.UnitPrior(self.bottleneck.latent_dim)
        self.disc = STFTDiscriminator(disc_channels)

    def _config_dict(self):
        return {
            "n_fft": self.n_fft,
            "win_chunks": self.win_chunks,
            "n_bottleneck": self.n_bottleneck,
            "enc_layers": self.enc_layers,
            "dec_layers": self.dec_layers,
            "disc_channels": self.disc_channels,
        }

    def save_model(self, path):
        torch.save({
            "config": self._config_dict(),
            "state": self.state_dict(),
            "step_cnt": self.step_cnt,
        }, path)

    @staticmethod
    def load_model(path) -> VoiceCrack:
        data = torch.load(path, weights_only=True)
        model = VoiceCrack(**data["config"])
        model.load_state_dict(data["state"])
        model.step_cnt = data["step_cnt"]
        return model

    def load_checkpoint(self, path):
        data = torch.load(path, weights_only=True)
        assert data["config"] == self._config_dict()
        self.load_state_dict(data["state"])
        self.step_cnt = data["step_cnt"]

    @property
    def latency(self):
        return self.enc_vocos.latency + self.dec_vocos.latency

    def _encode_spec(self, spec: FeatureSpec) -> Tensor:
        """(B?, T, F, C) -> (B?, T, F)"""
        return self.enc_vocos(spec).flatten(-2)

    def _decode_spec(self, latent: Tensor) -> FeatureSpec:
        """(B?, T, F) -> (B?, T, F, C)"""
        split = self.dec_vocos(latent.unflatten(-1, (-1, FeatureSpec.feat_count())))
        return split.as_subclass(FeatureSpec)

    def spec_to_latent(self, spec: FeatureSpec) -> tuple[Tensor, Tensor]:
        """(B?, T, F) -> (B?, T, F), (B?, T, F)"""
        encoded = self._encode_spec(spec)
        mean, log_var = self.bottleneck.split(encoded)
        return mean, log_var

    def latent_to_spec(self, mean: Tensor, log_var: Tensor) -> FeatureSpec:
        """(B?, T, F), (B?, T, F) -> (B?, T, F, C)"""
        sample = self.bottleneck.sample(mean, log_var)
        return self._decode_spec(sample)

    def forward(self, spec: FeatureSpec) -> FeatureSpec:
        """(B?, T, F, C) -> (B?, T, F, C)"""
        encoded = self._encode_spec(spec)
        sample = self.bottleneck(encoded)
        return self._decode_spec(sample)
