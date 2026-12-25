import csv
import os
import random
import select
import sys
from datetime import datetime
from random import randrange

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.flop_counter import FlopCounterMode

from datasets.vctk import VCTK_092, SampleType
from loss import *
from models import VoiceCrack
from modules import FeatureSpec
from voice_crack.const import VERSION

if not os.path.exists(f"../../models/{VERSION}"):
    os.mkdir(f"../../models/{VERSION}")

CROP = 3 * 48000

def batch_wavs(inputs: list[SampleType]) -> Tensor:
    wav_list = [inpt[0] for inpt in inputs]
    crops = []
    for wav in wav_list:
        if wav.numel() == CROP:
            crops.append(wav)
        elif wav.numel() < CROP:
            crops.append(F.pad(wav, (0, CROP - wav.numel())))
        else:
            offset = randrange(wav.numel() - CROP)
            crops.append(wav[offset:offset + CROP])
    return torch.stack(crops)

class Trainer:
    def __init__(self,
                 model: VoiceCrack,
                 device: torch.device = torch.device("cpu"),
                 lr: float = 1e-4,
                 vae_w: float = 1.0,
                 gan_w: float | None = 1.0,
                 fm_w: float | None = None,
                 comp_batch: bool = False):
        self.device = device
        self.model = model.to(device)

        print(f"{sum(p.numel() for p in self.model.parameters())} total parameters:")
        for name, p in self.model.named_parameters():
            print(f"\t{name}: {p.numel()} - {list(p.shape)}")

        gen_params = [p for n, p in model.named_parameters() if not n.startswith("disc.")]
        self.gen_opt = torch.optim.AdamW(gen_params, lr=lr, fused=True)
        self.disc_opt = torch.optim.AdamW(model.disc.parameters(), lr=lr, fused=True)

        self.recon_func = mag_phs_loss
        self.adv_func: GANLoss = ClampedHingeLoss()

        self.vae_w = vae_w
        self.gan_w = gan_w
        self.fm_w = fm_w
        self.dataset = VCTK_092("../../datasets", download=True)
        self.csv_buffer: list[list[str]] = []
        self._batch_vae_comp = self._batch_vae if not comp_batch else \
            torch.compile(self._batch_vae, fullgraph=True, dynamic=False)
        if not os.path.exists(f"../../models/{VERSION}/hist.csv"):
            self.csv_buffer.append(["step", "mag", "phs", "vae", "gen", "fm", "tot_g", "disc"])

    def _batch_vae(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, FeatureSpec, FeatureSpec]:
        spec = self.model.stft(x)
        mean, log_var = self.model.spec_to_latent(spec)
        recon = self.model.latent_to_spec(mean, log_var)
        self.model.vae_prior.update(mean, log_var)
        real = spec[..., self.model.latency:, :, :].detach().as_subclass(FeatureSpec)
        mag, phs = self.recon_func(real, recon)
        vae = self.model.vae_prior.kld_loss(mean, log_var)
        return mag, phs, vae, real, recon

    def _batch_gan(self, real: FeatureSpec, recon: FeatureSpec) -> tuple[Tensor, list[Tensor]]:
        """
        Computes losses for the generator and feature matching loss.
        WARNING: This function also SILENTLY computes the discriminator gradient.
        """
        disc = self.model.disc

        for p in disc.parameters():
            p.requires_grad_(True)
        feats_real, logits_real = disc(real)
        _, logits_detach = disc(recon.detach())
        self.adv_func.disc_loss(logits_real, logits_detach).backward()
        for p in disc.parameters():
            p.requires_grad_(False)

        feats_fake, logits_fake = disc(recon)
        gen = self.adv_func.gen_loss(logits_fake)
        #  Detach real features so they don't read the graph deleted from discriminator training.
        fm = [feature_match_loss(r.detach(), f)
            for r, f in zip(feats_real, feats_fake)]
        return gen, fm

    def _log_batch(self, losses: list[Tensor | list[Tensor] | None]):
        batch_data = [f"{self.model.step_cnt}"]
        for loss in losses:
            if type(loss) is list:
                loss_str = "|".join(f"{term.item():.2f}" for term in loss)
            elif type(loss) is Tensor:
                loss_str = f"{loss.item():.4f}"
            else:
                loss_str = "  N/A  "
            batch_data += [loss_str]
        self.csv_buffer.append(batch_data)
        print(" - ".join(batch_data))

    def _run_batch(self, batch: Tensor, log: bool = True, compiled: bool = True):
        mag, phs, vae, real, recon = (
            self._batch_vae_comp(batch) if compiled else self._batch_vae(batch))
        gen = disc = fm = None
        tot_gen = mag + phs + vae * self.vae_w

        if tot_gen.item() > 200:
            print("Caught loss explosion bug!")
            self._save("bug")
            for wav in batch:
                mag, phs, vae, _, _ = self._batch_vae(wav)
                if mag + phs + vae * self.vae_w < 200:
                    continue
                print(f"{mag} - {phs} - {vae}")
                torch.save(wav, "input.pt")
                self.show_spec(wav)
            raise AssertionError

        if self.gan_w is not None:
            assert type(self.gan_w) is float, "GAN weight is not a float"
            gen, fm = self._batch_gan(real, recon)
            tot_gen += gen * self.gan_w
            if self.fm_w is not None:
                tot_gen += sum(fm) * self.fm_w

        tot_gen.backward()

        if log: self._log_batch(
            [mag, phs, vae, gen, fm, tot_gen, disc])

    def _get_batch_flops(self, loader) -> int:
        wav = next(iter(loader))[0].to(self.device)
        with FlopCounterMode(display=False) as counter:
            self._run_batch(wav, log=False, compiled=False)
        self.model.zero_grad()
        return counter.get_total_flops()

    def _run_epoch(self,
                   loader: torch.utils.data.DataLoader,
                   step_size: int):
        since_last_step = 0
        batch_flops = self._get_batch_flops(loader)
        begin_time = datetime.now()
        self.gen_opt.zero_grad()
        for batch in loader:
            since_last_step += batch.shape[0]
            self._run_batch(batch.to(self.device))
            if since_last_step < step_size:
                continue

            self.gen_opt.step()
            self.gen_opt.zero_grad()
            if self.gan_w is not None:
                self.disc_opt.step()
                self.disc_opt.zero_grad()

            end_time = datetime.now()
            gflops = batch_flops * since_last_step / ((end_time - begin_time).microseconds * 1000)
            print(f"{gflops:.3f} GFLOPS")
            begin_time = end_time

            since_last_step = 0
            self.model.step_cnt += 1
            self.check_input()

    def check_input(self) -> bool:
        """Non-blocking stdin: 'p' -> viz now, 's' + Enter -> checkpoint."""
        while select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if line == "":  # EOF: stdin is not interactive, stop polling
                raise OSError("stdin is not interactive")
            if line.strip().lower() == "s":
                self._save(f"step_{self.model.step_cnt}")
            if line.strip().lower() == "p":
                wav = random.choice(self.dataset)[0].to(self.device)
                self.show_spec(wav)
        return False

    def show_spec(self, wav: Tensor):
        in_spec = self.model.stft(wav)
        in_spec.show_hsv()
        padded = F.pad(in_spec, (0, 0, 0, 0, self.model.latency, 0))
        out_spec = self.model(padded).detach()
        out_spec.show_hsv()

    def run_training(self,
                     epochs: int):
        loader = torch.utils.data.DataLoader(self.dataset, 16, True, collate_fn=batch_wavs, num_workers=4)
        for epoch in range(epochs):
            self._run_epoch(loader, step_size=16)
            self._save(f"step_{self.model.step_cnt}")

    def _save(self, name: str):
        path = f"../../models/{VERSION}/{name}.pt"
        self.model.save_model(path)
        sym = f"../../models/{VERSION}/latest.pt"
        if os.path.exists(sym): os.remove(sym)
        os.symlink(path, f"../../models/{VERSION}/latest.pt")
        hist = f"../../models/{VERSION}/hist.csv"
        with open(hist, mode='a', newline='') as file:
            writer = csv.writer(file)
            for row in self.csv_buffer:
                writer.writerow(row)
            self.csv_buffer = []


def main():
    model = VoiceCrack(1024, 4, 512)
    trainer = Trainer(model, torch.device("cuda"), vae_w=0.1, comp_batch=False)
    if os.path.exists(f"../../models/{VERSION}/latest.pt"):
        trainer.model.load_checkpoint(f"../../models/{VERSION}/latest.pt")
    else:
        print("No checkpoint found. Training from scratch.")
    trainer.run_training(10)

if __name__ == "__main__":
    main()
