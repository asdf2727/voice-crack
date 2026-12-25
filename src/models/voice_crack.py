import torch
from torch import nn, Tensor

from loss import *
from modules import *
from .disc import STFTDiscriminator

class VoiceCrack(nn.Module):
    def __init__(self,
                 n_fft: int,
                 win_chunks: int,
                 enc_dim: int,
                 dec_dim: int | None = None,
                 enc_layers: int = 8,
                 dec_layers: int = 16,
                 disc_channels: int = 32,
                 stft_window: Tensor | None = None):
        super().__init__()
        self.n_fft = n_fft
        self.win_chunks = win_chunks
        self.enc_dim = enc_dim
        self.dec_dim = dec_dim if dec_dim is not None else enc_dim
        self.enc_layers = enc_layers
        self.dec_layers = dec_layers
        self.disc_channels = disc_channels
        self.step_cnt = 0

        self.stft = STFT(n_fft, win_chunks, stft_window)
        feats = FeatureSpec.feat_count() * self.stft.freq
        self.enc_map = nn.Linear(feats, self.enc_dim)
        self.enc_vocos = Vocos(self.enc_dim, self.enc_layers)
        self.bottleneck = VAE(self.enc_dim, self.dec_dim)
        self.dec_vocos = Vocos(self.dec_dim, self.dec_layers)
        self.dec_map = nn.Linear(self.dec_dim, feats)
        self.vae_prior = vae_loss.UnitPrior(self.bottleneck.latent_dim)
        self.disc = STFTDiscriminator(disc_channels)

    def _config_dict(self):
        return {
            "n_fft": self.n_fft,
            "win_chunks": self.win_chunks,
            "enc_dim": self.enc_dim,
            "dec_dim": self.dec_dim,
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
        flattened = torch.flatten(spec, -2, -1)  # flatten frequency and feature dimensions
        return self.enc_vocos(self.enc_map(flattened))  # run encoder vocos

    def _decode_spec(self, latent: Tensor) -> FeatureSpec:
        """(B?, T, F) -> (B?, T, F, C)"""
        decoded = self.dec_map(self.dec_vocos(latent))  # run decoder vocos
        split = torch.unflatten(decoded, -1, (-1, 3))  # unflatten into frequency bins with features
        return split.as_subclass(FeatureSpec)

    def spec_to_latent(self, spec: FeatureSpec) -> tuple[Tensor, Tensor]:
        """(B?, T, F, C) -> (B?, T, F), (B?, T, F)"""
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
