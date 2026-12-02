"""Stream.FM adapter: one frame + explicit histories -> one frame + new histories.

The TensorRT runner does not know this architecture. A new model supplies another
adapter with a fixed, real-valued tensor interface and its own reference check.
"""
from __future__ import annotations

import copy
from pathlib import Path
import hashlib
import subprocess
import sys

from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / ".vendor/streamfm"
COMMIT = "ab2700c1154acc5c2ce67a5344182028336413f5"
CHECKPOINT = ROOT / ".cache/checkpoints/streamfm_se_predgen.ckpt"
CHECKPOINT_SHA256 = "36e1f6443417086b525fcc006835ac534f7801e432081f0df46a3f2ea18889f8"
SOURCE_URL = "https://github.com/sp-uhh/streamfm.git"


class Reference(torch.nn.Module):
    """Trusted predgen checkpoint and full-sequence PyTorch accuracy reference.

    The predictor and generator use identical compressed STFT features. The
    checkpoint expects unnormalized input; changing that would change the model.
    Upstream training code stays in the ignored, pinned source cache.
    """
    def __init__(self, checkpoint=CHECKPOINT, device=None):
        super().__init__()
        if not (VENDOR / ".git").exists() or not Path(checkpoint).exists():
            raise RuntimeError("Run: uv run --extra tensorrt python tools/trt.py setup")
        actual = subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip()
        if actual != COMMIT:
            raise ValueError(f"Expected upstream source {COMMIT}, got {actual}")
        with Path(checkpoint).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Checkpoint does not match the official predgen weights")
        if str(VENDOR) not in sys.path:
            sys.path.append(str(VENDOR))
        from sgmse.backbones.streaming_unet import CausalNCSNpp
        from sgmse.feature_extractors import CompressedAmplitudeComplexSTFT

        def components(config_name):
            cfg = OmegaConf.load(VENDOR / f"config/{config_name}.yaml")
            backbone = OmegaConf.to_container(cfg.model.backbone, resolve=True)
            features = OmegaConf.to_container(cfg.model.feature_extractor, resolve=True)
            backbone.pop("_target_")
            features.pop("_target_")
            return cfg, CausalNCSNpp(**backbone), CompressedAmplitudeComplexSTFT(**features)

        cfg, self.dnn, self.feature_extractor = components("streamfm_se_predgen")
        self.sr, self.hop, self.sigma = cfg.sampling_rate, cfg.model.feature_extractor.hop_length, cfg.model.sigma_e
        self.initial_predictor = torch.nn.Module()
        _, self.initial_predictor.dnn, self.initial_predictor.feature_extractor = components("streamfm_se_predictor")
        # Hash-verified official training archive; optimizer/config metadata is
        # unpickled, but only state_dict tensors are used for inference.
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = {key: value for key, value in ckpt["state_dict"].items()
                 if not key.startswith("initial_predictor.losses.")}
        self.load_state_dict(state, strict=True)
        hparams = ckpt["hyper_parameters"]
        self.normalize = hparams.get("normalize_mode")
        if self.normalize != "none" or hparams["dnn_input_mode"] != "e_and_y" or hparams["sigma_e"] != self.sigma:
            raise ValueError("Checkpoint does not match the predgen frame adapter")
        main = self.feature_extractor.state_dict()
        predictor = self.initial_predictor.feature_extractor.state_dict()
        if main.keys() != predictor.keys() or any(not torch.equal(main[key], predictor[key]) for key in main):
            raise ValueError("Predictor and generator feature transforms differ")
        self.eval().requires_grad_(False).to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        print(f"Strict checkpoint load passed; {sum(p.numel() for p in self.dnn.parameters()):,} generator parameters", flush=True)

    def features(self, audio):
        return self.feature_extractor(audio)




class _History:
    def __init__(self):
        self.initial = []
        self.inputs = None
        self.outputs = []


class _CachedConv(torch.nn.Module):
    def __init__(self, conv, history):
        super().__init__()
        self.conv = conv
        self.history = history
        self.index = None
        if conv.Tbuf > 1:
            self.index = len(history.initial)
            history.initial.append(None)

    def forward(self, x):
        if self.index is not None:
            if self.history.inputs is None:
                old = x.new_zeros((*x.shape[:-1], self.conv.Tbuf - 1))
                self.history.initial[self.index] = old
            else:
                old = self.history.inputs[self.index]
            window = torch.cat((old, x), dim=-1)
            self.history.outputs[self.index] = window[..., 1:]
        else:
            window = x
        # The original CausalConv2d pads the entire sequence. Here history already
        # supplies its past; only Conv2d's frequency padding should be applied.
        return torch.nn.Conv2d.forward(self.conv, window)


class NetworkStep(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        from sgmse.backbones.streaming_unet import CausalConv2d
        self.network = copy.deepcopy(network)
        self.history = _History()

        def replace(parent):
            for name, child in list(parent.named_children()):
                if isinstance(child, CausalConv2d):
                    setattr(parent, name, _CachedConv(child, self.history))
                else:
                    replace(child)

        replace(self.network)
        self.conditional = self.network.conditional
        parameter = next(self.network.parameters())
        x = parameter.new_zeros((1, self.network.input_channels, self.network.input_freqs, 1))
        t = parameter.new_zeros((1,)) if self.conditional else None
        self.history.outputs = [None] * len(self.history.initial)
        with torch.no_grad():
            self.network(x, time_cond=t)
        if any(state is None for state in self.history.initial):
            raise ValueError("Some history buffers were not exercised during model initialization")

    def initial_state(self):
        return tuple(torch.zeros_like(state) for state in self.history.initial)

    def forward(self, features, *inputs):
        t, states = (inputs[0], inputs[1:]) if self.conditional else (None, inputs)
        self.history.inputs = states
        self.history.outputs = [None] * len(self.history.initial)
        result = self.network(features, time_cond=t)
        return (result, *self.history.outputs)


class PredgenFrame(torch.nn.Module):
    """Fixed-frame inference including the predictor and all five Euler stages.

    features/noise: [1, 2, 256, 1], channels = real then imaginary.
    noise's real and imaginary components each have variance 1/2, matching
    torch.randn_like(complex64). History weights are shared, histories are not.
    """
    def __init__(self, reference: Reference, steps=5):
        super().__init__()
        if reference.normalize != "none":
            raise ValueError("This adapter expects the non-normalizing predgen checkpoint")
        self.predictor = NetworkStep(reference.initial_predictor.dnn)
        self.generator = NetworkStep(reference.dnn)
        self.steps, self.sigma = steps, reference.sigma
        self.pred_count = len(self.predictor.history.initial)
        self.gen_count = len(self.generator.history.initial)
        for stage in range(steps):
            self.register_buffer(f"time_{stage}", next(self.parameters()).new_tensor([stage / steps]))

    def initial_state(self):
        return (*self.predictor.initial_state(),
                *(s for _ in range(self.steps) for s in self.generator.initial_state()))

    def forward(self, features, noise, *states):
        estimate, *pred_state = self.predictor(features, *states[:self.pred_count])
        x = estimate + self.sigma * noise
        updated = list(pred_state)
        for stage in range(self.steps):
            offset = self.pred_count + stage * self.gen_count
            packed = torch.cat((x[:, :1], estimate[:, :1], features[:, :1],
                                x[:, 1:], estimate[:, 1:], features[:, 1:]), dim=1)
            velocity, *next_state = self.generator(
                packed, getattr(self, f"time_{stage}"), *states[offset:offset + self.gen_count])
            x = x + velocity / self.steps
            updated.extend(next_state)
        return (x, *updated)


def real_channels(z):
    return torch.cat((z.real, z.imag), dim=1)


def complex_channels(x):
    return torch.complex(x[:, :1], x[:, 1:])
