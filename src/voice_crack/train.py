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
from modules import InFeatureSpec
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
                 comp_batch: bool = False):
        self.device = device
        self.model = model.to(device)
        print(f"{sum(p.numel() for p in self.model.parameters())} total parameters:")
        for p in self.model.parameters():
            print(f"\t{p.numel()} - {list(p.shape)}")
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr, fused=True)
        self.vae_w = torch.tensor(vae_w)
        self.dataset = VCTK_092("../../datasets", download=True)
        self.csv_buffer: list[list[str]] = []
        self._run_batch_comp = self._run_batch if not comp_batch else \
            torch.compile(self._run_batch, fullgraph=True, dynamic=False)
        if not os.path.exists(f"../../models/{VERSION}/hist.csv"):
            self.csv_buffer.append(["step", "mag", "phs", "vae", "tot"])

    def _run_batch(self, x: Tensor):
        spec = self.model.enc(x)
        mean, log_var = self.model.spec_to_latent(spec)
        recon = self.model.latent_to_spec(mean, log_var)

        self.model.vae_prior.update(mean, log_var)

        mag, phs = mag_phs_loss(spec[..., self.model.latency:, :, :].as_subclass(InFeatureSpec), recon)
        vae = self.model.vae_prior.kld_loss(mean, log_var)
        return mag, phs, vae

    def _get_batch_flops(self, loader) -> int:
        wav = next(iter(loader))[0].to(self.device)
        with FlopCounterMode(display=False) as counter:
            mag, phs, vae = self._run_batch(wav)
            loss = mag + phs + vae * self.vae_w
            loss.backward()
        self.model.zero_grad(set_to_none=True)
        return counter.get_total_flops()

    def _run_epoch(self,
                   loader: torch.utils.data.DataLoader,
                   step_size: int):
        since_last_step = 0
        batch_flops = self._get_batch_flops(loader)
        begin_time = datetime.now()
        self.opt.zero_grad()
        for batch in loader:
            since_last_step += batch.shape[0]
            batch = batch.to(self.device)
            mag, phs, vae = self._run_batch_comp(batch)
            loss = mag + phs + vae * self.vae_w
            loss.backward()

            if loss.item() > 200:
                print("Caught loss explosion bug!")
                for wav in batch:
                    mag, phs, vae = self._run_batch(wav)
                    loss = mag + phs + vae * self.vae_w
                    if loss < 200: continue
                    print(f"{mag} - {phs} - {vae} - {loss}")
                    self.show_spec(wav)
                    torch.save(wav, "input.pt")
                self._save("bug")
                raise AssertionError

            if since_last_step < step_size:
                continue

            self.opt.step()
            self.opt.zero_grad()

            step_data = [
                f"{self.model.step_cnt}",
                f"{mag.item():.4f}",
                f"{phs.item():.4f}",
                f"{vae.item():.4f}",
                f"{loss.item():.4f}"]
            self.csv_buffer.append(step_data)
            print(" - ".join(step_data))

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
        in_spec = self.model.enc(wav)
        in_spec.show_hsv()
        padded = F.pad(in_spec, (0, 0, 0, 0, self.model.latency, 0))
        out_spec = self.model(padded).detach()
        out_spec.to_in_feats().show_hsv()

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
