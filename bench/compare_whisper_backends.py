"""Pair warm HTTP requests to Gufo HIP and whisper.cpp Vulkan without concurrency."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from fleurs import percentiles


def request(mode, url, audio):
    result = subprocess.check_output([
        "curl", "-fsS", "--max-time", "15", "-w", "\n%{time_total}", url,
        "-F", "model=whisper-large-v3-turbo", "-F", "language=en",
        "-F", "response_format=verbose_json", "-F", "temperature=0",
        "-F", "temperature_inc=0", "-F", f"file=@{audio}",
    ])
    body, elapsed = result.rsplit(b"\n", 1)
    response = json.loads(body)
    if not response["text"].strip():
        raise ValueError(f"empty {mode} transcript for {audio}")
    if mode == "hip":
        proof = response["inference_provenance"]
        for stage, backend in (("audio_encoder", "hip-bf16-gemm+flash64"),
                               ("text_decoder", "hip-bf16-prefill+w8a32-decode")):
            device = proof[stage]
            if (device["backend"] != backend or device["device_type"] != "gpu"
                    or device["execution_verified"] is not True or device["cpu_fallback"] is not False):
                raise ValueError(f"unexpected {stage} provenance: {device}")
    return float(elapsed) * 1000, response["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hip", required=True, help="Gufo /v1/audio/transcriptions endpoint")
    parser.add_argument("--vulkan", required=True, help="whisper-server /inference endpoint")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    if args.blocks < 1 or args.rounds < 1:
        parser.error("--blocks and --rounds must be positive")
    if len({p.stem for p in args.audio}) != len(args.audio):
        parser.error("audio file stems must be unique")
    endpoints = {"hip": args.hip, "vulkan": args.vulkan}
    with args.out.open("x", encoding="utf-8") as output:
        for block in range(args.blocks):
            samples = defaultdict(list)
            for i in range(args.rounds + 1):
                order = tuple(endpoints) if (block + i) % 2 else tuple(reversed(endpoints))
                for audio in args.audio:
                    for mode in order:
                        elapsed, text = request(mode, endpoints[mode], audio)
                        if i:
                            samples[audio.stem, mode].append(elapsed)
                        row = dict(block=block, round=i, stem=audio.stem, mode=mode,
                                   elapsed_ms=elapsed, text=text)
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
            for audio in args.audio:
                stats = {mode: percentiles(samples[audio.stem, mode]) for mode in endpoints}
                print(json.dumps(dict(block=block, stem=audio.stem, **stats)), flush=True)


if __name__ == "__main__":
    main()
