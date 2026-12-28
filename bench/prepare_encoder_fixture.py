#!/usr/bin/env python3
"""Produce consecutive Whisper Turbo encoder-block fixtures from a PCM16 WAV.

Only the first transcription window is emitted, but the mel normalization uses
all of the audio, as OpenAI transcribe does. Optionally provide OpenAI's
whisper/assets/mel_filters.npz with --mel-filters.
"""

import argparse
import json
import math
import mmap
import struct
import wave
from pathlib import Path

import numpy as np

WIDTH = 1280
FRAMES = 3000
SAMPLES = 480000


class Checkpoint:
    def __init__(self, path):
        self.file = open(path, "rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        if len(self.map) < 8:
            raise ValueError("truncated safetensors header")
        header_len = struct.unpack_from("<Q", self.map)[0]
        self.start = 8 + header_len
        if self.start > len(self.map):
            raise ValueError("truncated safetensors header")
        self.header = json.loads(self.map[8:self.start])

    def tensor(self, name, shape):
        name = "model.encoder." + name
        if name not in self.header:
            raise ValueError(f"missing checkpoint tensor: {name}")
        item = self.header[name]
        if item.get("dtype") != "F16" or item.get("shape") != list(shape):
            raise ValueError(f"unexpected dtype or shape for {name}: {item}")
        begin, end = item["data_offsets"]
        if begin < 0 or end - begin != math.prod(shape) * 2 or self.start + end > len(self.map):
            raise ValueError(f"invalid data offsets for {name}")
        return np.frombuffer(self.map, dtype="<f2", count=math.prod(shape),
                             offset=self.start + begin).reshape(shape).astype(np.float32)

    def close(self):
        self.map.close()
        self.file.close()


def mel_filters():
    # librosa's default Slaney scale and area normalization, used to generate
    # OpenAI's mel_filters.npz. Calculate in float64, then store as float32.
    f_sp = 200.0 / 3
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    max_mel = min_log_mel + math.log(8000.0 / min_log_hz) / logstep
    mels = np.linspace(0.0, max_mel, 130)
    hz = f_sp * mels
    log = mels >= min_log_mel
    hz[log] = min_log_hz * np.exp(logstep * (mels[log] - min_log_mel))
    frequencies = np.linspace(0.0, 8000.0, 201)
    ramps = hz[:, None] - frequencies[None, :]
    lower = -ramps[:-2] / np.diff(hz)[:-1, None]
    upper = ramps[2:] / np.diff(hz)[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)
    weights *= (2.0 / (hz[2:] - hz[:-2]))[:, None].astype(np.float32)
    return weights


def load_audio(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("WAV must be uncompressed 16 kHz mono PCM16")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def log_mel(audio, filters):
    audio = np.pad(audio, (0, SAMPLES))
    audio = np.pad(audio, (200, 200), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160][:-1]
    hann = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400, dtype=np.float32) / 400)).astype(np.float32)
    # Chunking avoids materializing every FFT window for long recordings.
    log_parts = []
    for start in range(0, len(windows), 4096):
        spectrum = np.fft.rfft(windows[start:start + 4096] * hann, axis=-1).astype(np.complex64)
        power = (spectrum.real ** 2 + spectrum.imag ** 2).T
        mel = filters @ power
        log_parts.append(np.log10(np.maximum(mel, np.float32(1e-10))))
    log_spec = np.concatenate(log_parts, axis=1)
    np.maximum(log_spec, log_spec.max() - np.float32(8.0), out=log_spec)
    log_spec += np.float32(4.0)
    log_spec *= np.float32(0.25)
    # transcribe.py computes content_frames before slicing: the first decode
    # segment excludes the appended silence and pad_or_trim pads that segment
    # with zeros *after* log normalization, not with log-mel silence values.
    content_frames = log_spec.shape[1] - FRAMES
    segment = log_spec[:, :min(FRAMES, content_frames)]
    return np.pad(segment, ((0, 0), (0, FRAMES - segment.shape[1])))


def gelu(x):
    # Exact erf definition, independently of a framework's GELU implementation.
    flat = x.ravel()
    result = np.fromiter((math.erf(float(v) / math.sqrt(2.0)) for v in flat),
                         dtype=np.float32, count=flat.size).reshape(x.shape)
    return np.float32(0.5) * x * (np.float32(1.0) + result)


def conv1d(x, weight, bias, stride):
    # x is [time, channels], weight is [out, in, kernel].
    padded = np.pad(x, ((1, 1), (0, 0)))
    out = np.broadcast_to(bias, ((len(x) + stride - 1) // stride, len(bias))).copy()
    for k in range(3):
        out += padded[k:k + stride * len(out):stride] @ weight[:, :, k].T
    return out


def norm(x, weight, bias):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    return (centered / np.sqrt(variance + np.float32(1e-5))) * weight + bias


def save(outdir, name, value):
    np.asarray(value, dtype="<f4", order="C").tofile(outdir / (name + ".f32"))


def generate(checkpoint, audio, outdir, filters, save_qkv, layers, reference_only=False):
    t = checkpoint.tensor
    mel = log_mel(audio, filters)
    frontend = gelu(conv1d(mel.T, t("conv1.weight", (WIDTH, 128, 3)), t("conv1.bias", (WIDTH,)), 1))
    frontend = gelu(conv1d(frontend, t("conv2.weight", (WIDTH, WIDTH, 3)), t("conv2.bias", (WIDTH,)), 2))
    x = frontend + t("embed_positions.weight", (1500, WIDTH))
    if not reference_only:
        save(outdir, "x", x)
    for index in range(layers):
        layer_dir = None if reference_only else (outdir / f"layer_{index}" if index else outdir)
        if layer_dir is not None:
            layer_dir.mkdir(exist_ok=True)
        x = generate_layer(t, x, layer_dir, index, save_qkv)
    if layers == 32:
        weight = t("layer_norm.weight", (WIDTH,))
        bias = t("layer_norm.bias", (WIDTH,))
        if not reference_only:
            save(outdir, "encoder_norm_w", weight)
            save(outdir, "encoder_norm_b", bias)
        save(outdir, "encoder", norm(x, weight, bias))


def generate_layer(t, x, outdir, index, save_qkv):
    prefix = f"layers.{index}."
    def layer(name, shape):
        return t(prefix + name, shape)

    ln1_w = layer("self_attn_layer_norm.weight", (WIDTH,))
    ln1_b = layer("self_attn_layer_norm.bias", (WIDTH,))
    ln2_w = layer("final_layer_norm.weight", (WIDTH,))
    ln2_b = layer("final_layer_norm.bias", (WIDTH,))
    qkv_w = np.concatenate([layer("self_attn." + p + "_proj.weight", (WIDTH, WIDTH)) for p in ("q", "k", "v")])
    qkv_b = np.concatenate((layer("self_attn.q_proj.bias", (WIDTH,)), np.zeros(WIDTH, dtype=np.float32), layer("self_attn.v_proj.bias", (WIDTH,))))
    out_w = layer("self_attn.out_proj.weight", (WIDTH, WIDTH))
    out_b = layer("self_attn.out_proj.bias", (WIDTH,))
    up_w = layer("fc1.weight", (5120, WIDTH))
    up_b = layer("fc1.bias", (5120,))
    down_w = layer("fc2.weight", (WIDTH, 5120))
    down_b = layer("fc2.bias", (WIDTH,))
    if outdir is not None:
        for name, value in (("ln1_w", ln1_w), ("ln1_b", ln1_b), ("ln2_w", ln2_w), ("ln2_b", ln2_b), ("qkv_w", qkv_w), ("qkv_b", qkv_b), ("out_w", out_w), ("out_b", out_b), ("up_w", up_w), ("up_b", up_b), ("down_w", down_w), ("down_b", down_b)):
            save(outdir, name, value)

    qkv = norm(x, ln1_w, ln1_b) @ qkv_w.T + qkv_b
    if save_qkv:
        save(outdir, "qkv", qkv)
    q, k, v = np.split(qkv, 3, axis=-1)
    attention = np.empty_like(x)
    for head in range(20):
        sl = slice(head * 64, (head + 1) * 64)
        scores = (q[:, sl] @ k[:, sl].T) * np.float32(1.0 / 8.0)
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        attention[:, sl] = scores @ v[:, sl]
    residual = x + (attention @ out_w.T + out_b)
    hidden = gelu(norm(residual, ln2_w, ln2_b) @ up_w.T + up_b)
    y = residual + (hidden @ down_w.T + down_b)
    if outdir is not None:
        save(outdir, "y", y)
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--mel-filters", type=Path, help="OpenAI mel_filters.npz (optional)")
    parser.add_argument("--save-qkv", action="store_true",
                        help="emit qkv.f32 for each layer")
    parser.add_argument("--layers", type=int, choices=range(1, 33), default=1,
                        metavar="N", help="number of consecutive encoder blocks (1–32)")
    parser.add_argument("--reference-only", action="store_true",
                        help="emit only the final normalized encoder.f32 (requires --layers 32)")
    args = parser.parse_args()
    if args.reference_only and (args.layers != 32 or args.save_qkv):
        parser.error("--reference-only requires --layers 32 and cannot be combined with --save-qkv")
    if args.mel_filters:
        with np.load(args.mel_filters, allow_pickle=False) as asset:
            filters = np.asarray(asset["mel_128"], dtype=np.float32)
        if filters.shape != (128, 201):
            raise ValueError("mel_128 must have shape [128, 201]")
    else:
        filters = mel_filters()
    audio = load_audio(args.wav)
    args.outdir.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint(args.checkpoint)
    try:
        generate(checkpoint, audio, args.outdir, filters, args.save_qkv, args.layers, args.reference_only)
    finally:
        checkpoint.close()


if __name__ == "__main__":
    main()
