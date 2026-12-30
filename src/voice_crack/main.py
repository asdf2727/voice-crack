import os.path
import random
import numpy as np

import torch
from torch import Tensor
import torch.nn.functional as F

from audio import *
from datasets.vctk import VCTK_092
from models import *
from modules import *
from voice_crack.const import VERSION

def check_strides(x: Tensor):
    print(f"shape {tuple(x.shape)} - stride - {x.stride()} - cont? {x.is_contiguous()}")

torch.backends.opt_einsum.strategy = 'optimal'

if os.path.exists(f"../../models/{VERSION}/latest.pt"):
    model = VoiceCrack.load_model(f"../../models/{VERSION}/latest.pt").eval()
else:
    print("No model found! Creating new one")
    model = VoiceCrack(1024, 4, 128).eval()

print_tree(model, show_leaves=True)
#print(model.vae_prior.snr[model.vae_prior.relevant_dims()])

dataset = VCTK_092("../../datasets/", download=True)

def load(cmd: list[str]) -> FeatureSpec:
    if len(cmd) == 0 or cmd[0] == "vctk":
        wav_id = int(cmd[1]) if len(cmd) > 1 else random.randrange(0, len(dataset))
        print(f"Loaded sample {wav_id}")
        wav = dataset[wav_id][0]
    elif cmd[0] == "pt":
        wav = torch.load(cmd[1], map_location="cpu")
    else:
        wav = Tensor(FileSource(cmd[0], 128, 48000).get_wav())
    #spec0 = stft.STFT(model.n_fft // 2, model.win_chunks)(wav)
    #spec0.show_hsv()
    spec = model.stft(wav)
    spec.show_hsv()
    #spec2 = stft.STFT(model.n_fft * 2, model.win_chunks)(wav)
    #spec2.show_hsv()
    return spec

def main():
    in_spec = None
    out_wav: np.ndarray = np.zeros(0)
    while True:
        cmd = input("> ").split(" ")
        if cmd[0] == "exit":
            break
        elif cmd[0] == "load":
            in_spec = load(cmd[1:])
            out_wav = model.stft.istft(in_spec).detach().numpy()
        elif cmd[0] == "run":
            padded = F.pad(in_spec, (0, 0, 0, 0, model.latency, 0))
            out_spec = model(padded)
            out_spec.show_hsv()
            out_wav = model.stft.istft(out_spec).detach().numpy()
        elif cmd[0] == "test":
            in_spec = load(["vctk"])
            padded = F.pad(in_spec, (0, 0, 0, 0, model.latency, 0))
            out_spec = model(padded).detach().as_subclass(FeatureSpec)
            out_spec.show_hsv()
            out_wav = model.stft.istft(out_spec).detach().numpy()
            DeviceSink.dump_source(ArraySource(out_wav, 0.05, 48000))
        elif out_wav.size == 0:
            print("Nothing to play")
        elif cmd[0] == "play":
            DeviceSink.dump_source(ArraySource(out_wav, 0.05, 48000))
        elif cmd[0] == "save":
            FileSink.dump_source("../../output.wav", ArraySource(out_wav, 0.05, 48000))


if __name__ == "__main__":
    main()
