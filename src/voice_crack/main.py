import os.path
import random

import torch
from torch import Tensor
import torch.nn.functional as F

from audio import *
from datasets.vctk import VCTK_092
from models import VoiceCrack
from modules import *
from voice_crack.const import VERSION

def check_strides(x: Tensor):
    print(f"shape {tuple(x.shape)} - stride - {x.stride()} - cont? {x.is_contiguous()}")


encode = stft.STFT(1024, 4)
decode = stft.ISTFT(encode)
model = None
if os.path.exists(f"../../models/{VERSION}/latest.pt"):
    model = VoiceCrack.load_model(f"../../models/{VERSION}/latest.pt").eval()
    encode = model.enc
    decode = model.dec
    print(model.vae_prior.snr[model.vae_prior.relevant_dims()])
    print(str(model.freq_bin_filter.weight.detach().numpy()))
    print(str(model.freq_bin_filter.bias.detach().numpy()))
else:
    print("No model found!")

dataset = None
if os.path.exists("../../datasets/VCTK-Corpus-0.92"):
    dataset = VCTK_092("../../datasets/")

def load(cmd: list[str]) -> InFeatureSpec:
    if len(cmd) == 0 or cmd[0] == "vctk":
        assert dataset is not None
        wav_id = int(cmd[1]) if len(cmd) > 1 else random.randrange(0, len(dataset))
        print(f"Loaded sample {wav_id}")
        wav = dataset[wav_id][0]
    elif cmd[0] == "pt":
        wav = torch.load(cmd[1], map_location="cpu")
    else:
        wav = Tensor(FileSource(cmd[0], 128, 48000).get_wav())
    spec0 = stft.STFT(512, 4)(wav)
    spec0.show_hsv()
    spec = encode(wav)
    spec.show_hsv()
    spec2 = stft.STFT(2048, 4)(wav)
    spec2.show_hsv()
    return spec

def main():
    in_spec = None
    out_wav = None
    while True:
        cmd = input("> ").split(" ")
        if cmd[0] == "exit":
            break
        elif cmd[0] == "load":
            in_spec = load(cmd[1:])
            out_wav = decode(in_spec)
        elif cmd[0] == "run":
            padded = F.pad(in_spec, (0, 0, 0, 0, model.latency, 0))
            out_spec = model(padded)
            out_spec.to_in_feats().show_hsv()
            out_wav = decode(out_spec)
        elif cmd[0] == "test":
            in_spec = load(["vctk"])
            padded = F.pad(in_spec, (0, 0, 0, 0, model.latency, 0))
            out_spec = model(padded).detach().as_subclass(OutFeatureSpec)
            out_spec.to_in_feats().show_hsv()
            out_wav = decode(out_spec)
            DeviceSink.dump_source(ArraySource(out_wav, 0.05, 48000))
        elif out_wav is None:
            print("Nothing to play")
        elif cmd[0] == "play":
            DeviceSink.dump_source(ArraySource(out_wav, 0.05, 48000))
        elif cmd[0] == "save":
            FileSink.dump_source("../../output.wav", ArraySource(out_wav, 0.05, 48000))


if __name__ == "__main__":
    main()
