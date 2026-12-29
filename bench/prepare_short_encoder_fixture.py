#!/usr/bin/env python3
"""Make a 15-second Whisper encoder fixture with independent FP32 references."""

import argparse
from pathlib import Path

from prepare_encoder_fixture import (
    WIDTH,
    Checkpoint,
    conv1d,
    gelu,
    generate_layer,
    load_audio,
    log_mel,
    mel_filters,
    save,
)


FRAMES = 1500
ROWS = FRAMES // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("wav", type=Path, help="16 kHz mono PCM16 recording, at most 15 seconds")
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--layers", choices=(1, 4), type=int, default=4)
    args = parser.parse_args()

    audio = load_audio(args.wav)
    if not 0 < len(audio) <= FRAMES * 160:
        parser.error("a 15-second window must contain all the input audio")
    args.outdir.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint(args.checkpoint)
    try:
        tensor = checkpoint.tensor
        # Match the normal mel extraction and normalization, then shorten the
        # padded window before either convolution, not after encoding.
        mel = log_mel(audio, mel_filters())[:, :FRAMES].T
        first = gelu(conv1d(mel, tensor("conv1.weight", (WIDTH, 128, 3)),
                            tensor("conv1.bias", (WIDTH,)), 1))
        second = gelu(conv1d(first, tensor("conv2.weight", (WIDTH, WIDTH, 3)),
                             tensor("conv2.bias", (WIDTH,)), 2))
        x = second + tensor("embed_positions.weight", (2 * ROWS, WIDTH))[:ROWS]
        save(args.outdir, "x", x)
        for index in range(args.layers):
            path = args.outdir / f"layer_{index}" if index else args.outdir
            path.mkdir(exist_ok=True)
            x = generate_layer(tensor, x, path, index, save_qkv=False)
    finally:
        checkpoint.close()


if __name__ == "__main__":
    main()
