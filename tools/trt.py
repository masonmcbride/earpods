"""TensorRT model-porting workflow: export, build, verify, benchmark, then live audio.

uv sync --extra tensorrt
uv run --extra tensorrt python tools/trt.py setup
uv run --extra tensorrt python tools/trt.py flops
uv run --extra tensorrt python tools/trt.py export
uv run --extra tensorrt python tools/trt.py build
uv run --extra tensorrt python tools/trt.py verify recordings/original.wav

uv run python tools/build_windows.py  # native executable under /tmp
earpods engine build                  # Windows-specific engine, same ONNX
earpods engine verify                 # reference vectors, reset check, timing
earpods live --seconds 10              # native EarPods -> GPU -> DSP -> virtual mic

Export can run on CPU. TensorRT build/verify require a supported NVIDIA GPU.
On another GPU or OS, rebuild the engine; plans are local generated artifacts in .cache/.
Windows DLL/compiler setup: uv run python tools/fetch_windows_trt.py --compiler

For another model: supply a fixed-frame adapter, expose all persistent state as
tensor inputs/outputs, and compare against a trusted reference before timing it.
Keep architecture details in the adapter; the TensorRT runner owns GPU buffers.
"""
from __future__ import annotations

import argparse
import json
import struct
import platform
from pathlib import Path
import sys
import hashlib
import re
import subprocess
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torchaudio
from inference.streamfm import COMMIT, Reference, PredgenFrame, real_channels, complex_channels


def read_wav(path):
    with wave.open(str(path), "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2:
            raise ValueError("Expected mono PCM16 WAV")
        sr = f.getframerate()
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return torch.from_numpy(samples).reshape(1, 1, -1), sr


def write_wav(path, audio, sr, resume=False):
    pcm = audio.detach().cpu().flatten().numpy()
    if not np.isfinite(pcm).all() or np.max(np.abs(pcm)) >= 1:
        raise ValueError(f"Invalid or clipping output: {path}")
    data = np.rint(pcm * 32768).clip(-32768, 32767).astype("<i2").tobytes()
    if path.exists() and resume:
        with wave.open(str(path), "rb") as f:
            if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1, 2, sr) or f.readframes(f.getnframes()) != data:
                raise ValueError(f"Existing result differs; preserving it: {path}")
        return
    with path.open("xb") as file:
        with wave.open(file, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes(data)


def loudness(audio, sr):
    data = audio.detach().cpu().flatten().numpy().astype("<f4").tobytes()
    p = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(sr), "-ac", "1",
        "-i", "pipe:0", "-af", "ebur128=peak=none", "-f", "null", "-",
    ], input=data, capture_output=True, check=True)
    values = re.findall(r"I:\s*(-?\d+\.\d+) LUFS", p.stderr.decode())
    if not values:
        raise ValueError("Could not measure integrated loudness")
    return float(values[-1])


def match_level(audio, target_lufs, sr):
    before = loudness(audio, sr)
    requested = target_lufs - before
    headroom = -1 - 20 * np.log10(max(float(audio.abs().max()), 1e-12))
    gain_db = min(requested, headroom)
    result = audio * (10 ** (gain_db / 20))
    return result, {"unmatched_lufs": before, "gain_db": gain_db, "matched_lufs": loudness(result, sr)}


def setup():
    """Fetch only the pinned upstream model source and verified predgen weights."""
    import http.cookiejar
    from html.parser import HTMLParser
    import tempfile
    import urllib.parse
    import urllib.request
    from inference.streamfm import VENDOR, SOURCE_URL, CHECKPOINT, CHECKPOINT_SHA256

    if not (VENDOR / ".git").exists():
        if VENDOR.exists() and any(VENDOR.iterdir()):
            raise ValueError("Preserving an existing source directory without Git metadata")
        VENDOR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", str(VENDOR), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(VENDOR), "remote", "add", "origin", SOURCE_URL], check=True)
    head = subprocess.run(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode:
        subprocess.run(["git", "-C", str(VENDOR), "fetch", "--depth", "1", SOURCE_URL, COMMIT], check=True)
        subprocess.run(["git", "-C", str(VENDOR), "checkout", "--detach", "FETCH_HEAD"], check=True)
    elif head.stdout.strip() != COMMIT:
        raise ValueError("Upstream cache differs from the pinned commit; move .vendor/streamfm before setup")
    if CHECKPOINT.exists():
        with CHECKPOINT.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Existing checkpoint checksum differs; preserving it")
        print("Pinned model source and predgen checkpoint are ready", flush=True)
        return

    class DownloadForm(HTMLParser):
        def __init__(self):
            super().__init__()
            self.action, self.values, self.active = None, {}, False

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "form" and attrs.get("id") == "download-form":
                self.action, self.active = attrs.get("action"), True
            if self.active and tag == "input" and attrs.get("name"):
                self.values[attrs["name"]] = attrs.get("value", "")

        def handle_endtag(self, tag):
            if tag == "form":
                self.active = False

    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    url = "https://drive.google.com/uc?" + urllib.parse.urlencode({"export": "download", "id": "12-sBKrfFeguiws0Xzy3bWY7XfW7jXlm1"})
    for _ in range(3):
        response = opener.open(url, timeout=60)
        if "text/html" not in response.headers.get("Content-Type", ""):
            break
        form = DownloadForm()
        form.feed(response.read(2 * 1024**2).decode("utf-8"))
        response.close()
        if not form.action or urllib.parse.urlparse(form.action).hostname not in ("drive.google.com", "drive.usercontent.google.com"):
            raise RuntimeError("Google Drive did not supply the public model download")
        url = form.action + "?" + urllib.parse.urlencode(form.values)
    else:
        raise RuntimeError("Could not obtain the public model download")
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        digest, total = hashlib.sha256(), 0
        with response, tempfile.NamedTemporaryFile(dir=CHECKPOINT.parent, delete=False) as file:
            temporary = Path(file.name)
            while chunk := response.read(1024**2):
                file.write(chunk)
                digest.update(chunk)
                total += len(chunk)
        if total != 604052228 or digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Downloaded checkpoint checksum or size differs")
        temporary.replace(CHECKPOINT)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print("Pinned model source and predgen checkpoint are ready", flush=True)


@torch.inference_mode()
def flops():
    """Nominal model work; TensorRT fusion and actual instruction counts differ."""
    from torch.utils.flop_counter import FlopCounterMode
    model = Reference()
    frame = PredgenFrame(model).eval()
    x = next(frame.parameters()).new_zeros((1, 2, 256, 1))
    with FlopCounterMode(display=False) as counter:
        frame(x, x, *frame.initial_state())
    total = counter.get_total_flops() / 1e9
    print(json.dumps({"gflops_per_frame": total, "frames_per_second_audio": model.sr / model.hop,
                      "gflops_per_second_audio": total * model.sr / model.hop,
                      "scope": "Convolution/matrix math, multiply-add=2 FLOPs; excludes FFT, elementwise and memory work"}, indent=2))


def export(directory):
    import onnx
    def sha256(path):
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    model = Reference()
    adapter = PredgenFrame(model).eval()
    states = adapter.initial_state()
    x = next(adapter.parameters()).new_zeros((1, 2, 256, 1))
    names = [f"state_{i:03d}" for i in range(len(states))]
    next_names = [f"next_{i:03d}" for i in range(len(states))]
    path = directory / "model.onnx"
    print(f"Exporting one frame, {len(states)} explicit state tensors, five Euler stages ...", flush=True)
    torch.onnx.export(adapter, (x, x.clone(), *states), str(path),
                      input_names=["features", "noise", *names], output_names=["restored", *next_names],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    onnx.checker.check_model(str(path))
    manifest = {
        "format_version": 1, "model": "streamfm-se-predgen", "source_commit": COMMIT,
        "checkpoint_sha256": sha256(ROOT / ".cache/checkpoints/streamfm_se_predgen.ckpt"),
        "onnx_sha256": sha256(path), "sample_rate": 16000, "capture_rate": 48000,
        "fft_size": 512, "hop_size": 256, "steps": 5, "sigma": model.sigma,
        "features_layout": "[batch=1, real/imag=2, frequency=256, time=1]",
        "noise": "independent normal real/imag components with standard deviation sqrt(0.5)",
        "state_pairs": dict(zip(names, next_names)),
        "state_shapes": {name: list(value.shape) for name, value in zip(names, states)},
        "state_bytes": sum(s.numel() * s.element_size() for s in states),
        "inputs": {"features": list(x.shape), "noise": list(x.shape)},
        "outputs": {"restored": list(x.shape)},
        "fp32_layer_patterns": ["CGroupNorm", "/norm"],
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {path}: {path.stat().st_size / 1e6:.1f} MB; checker passed", flush=True)


def verify(directory, source, frames):
    if not torch.cuda.is_available():
        raise RuntimeError("TensorRT verification requires an NVIDIA GPU; export can run on CPU")
    from inference.tensorrt import Engine
    model = Reference()
    audio, sr = read_wav(source)
    low = torchaudio.functional.resample(audio, sr, model.sr, lowpass_filter_width=64).cuda()
    Y = model.features(low)
    torch.manual_seed(0)
    noise = torch.randn_like(Y)
    estimate = model.initial_predictor.dnn(Y)
    expected = estimate + model.sigma * noise
    for stage in range(5):
        t = Y.real.new_tensor([stage / 5])
        expected = expected + model.dnn(torch.cat((expected, estimate, Y), dim=1), time_cond=t) / 5
    # Portable reference vectors let the native Windows runner validate the same
    # sequence without installing Python or PyTorch on Windows.
    vectors = bytearray(struct.pack("<4sIIf", b"EPV1", Y.shape[-1], 512, .02))
    packed = [real_channels(value).cpu() for value in (Y, noise, expected)]
    for i in range(Y.shape[-1]):
        for value in packed:
            vectors.extend(value[..., i:i + 1].contiguous().numpy().astype("<f4").tobytes())
    (directory / "reference.bin").write_bytes(vectors)
    engine = Engine(directory)
    output = []
    for i in range(Y.shape[-1]):
        values = engine.run({"features": real_channels(Y[..., i:i + 1]), "noise": real_channels(noise[..., i:i + 1])})
        output.append(values["restored"].clone())
        if i % 64 == 63:
            print(f"Validated {i + 1}/{Y.shape[-1]} frames", flush=True)
    actual = complex_channels(torch.cat(output, dim=-1))
    if not torch.isfinite(actual).all():
        raise ValueError("TensorRT produced non-finite features")
    relative_error = float((actual - expected).abs().norm() / expected.abs().norm())
    actual_audio = model.feature_extractor.invert(actual, T_orig=low.shape[-1])
    expected_audio = model.feature_extractor.invert(expected, T_orig=low.shape[-1])
    waveform_error = float((actual_audio - expected_audio).norm() / expected_audio.norm())
    print(f"Feature relative RMS error={relative_error:.6g}; waveform error={waveform_error:.6g}", flush=True)
    if relative_error > .02 or waveform_error > .02:
        raise ValueError("TensorRT accuracy check failed; do not use this engine live")
    first_inputs = {"features": real_channels(Y[..., :1]), "noise": real_channels(noise[..., :1])}
    engine.reset()
    first = engine.run(first_inputs)["restored"].clone()
    engine.run(first_inputs)
    engine.reset()
    torch.testing.assert_close(engine.run(first_inputs)["restored"], first, atol=0, rtol=0)
    timings = engine.benchmark(first_inputs, frames)
    result = torchaudio.functional.resample(actual_audio, model.sr, sr, lowpass_filter_width=64)[..., :audio.shape[-1]]
    result, level = match_level(result, loudness(audio, sr), sr)
    destination = ROOT / "recordings" / f"{source.stem}_trt.wav"
    write_wav(destination, result, sr, resume=True)
    report = {"gpu": torch.cuda.get_device_name(), "source": str(source),
              "feature_relative_rms_error": relative_error, "waveform_relative_rms_error": waveform_error,
              "all_frames_checked": Y.shape[-1], "reset_reproducible": True,
              "benchmark": timings, "output": str(destination), "level": level}
    (directory / f"validation-{platform.system().lower()}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("setup", "flops", "export", "build", "verify"))
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("--directory", type=Path, default=ROOT / ".cache/engines/predgen")
    parser.add_argument("--precision", choices=("mixed", "fp16", "fp32"), default="mixed")
    parser.add_argument("--frames", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "setup":
        setup()
    elif args.command == "flops":
        flops()
    elif args.command == "export":
        export(args.directory)
    elif args.command == "build":
        from inference.tensorrt import build
        build(args.directory, args.precision)
    else:
        if args.input is None:
            parser.error("verify requires an input WAV")
        verify(args.directory, args.input, args.frames)


if __name__ == "__main__":
    main()
