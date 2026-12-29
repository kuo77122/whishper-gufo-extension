"""Compare Whisper encoder attention backends with the same NPU+CPU decoder."""

import argparse
import json
from pathlib import Path
import subprocess

from fleurs import percentiles

BACKENDS = {
    "cpu": "gufo-bfpgemm+cpu-attention",
    "cascade": "gufo-bfpgemm+cascade-attention",
    "native": "gufo-bfpgemm+native-aie-attention",
    "amd": "gufo-bfpgemm+xrt-attention",
}


def request(url, mode, audio):
    response = subprocess.check_output([
        "curl", "-fsS", "--max-time", "15", "-w", "\n%{time_total}", url,
        "-F", "model=whisper-large-v3-turbo", "-F", "language=en",
        "-F", "response_format=verbose_json", "-F", f"file=@{audio}",
    ])
    body, elapsed = response.rsplit(b"\n", 1)
    item = json.loads(body)
    proof = item["inference_provenance"]
    encoder = "gufo-bfpgemm+cascade-attention-750" if mode == "cascade-750" else BACKENDS[mode]
    for stage, backend in (("audio_encoder", encoder),
                           ("text_decoder", "gufo-bfpgemm-prefill+cpu-vnni-decode")):
        data = proof[stage]
        if data["backend"] != backend or not data["execution_verified"] or data["cpu_fallback"]:
            raise ValueError(f"unexpected {stage} provenance: {data}")
    if not item["text"].strip() or not item.get("segments"):
        raise ValueError(f"missing timed transcript: {audio} ({mode})")
    return float(elapsed) * 1000, item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", required=True, help="Gufo transcription endpoint using CPU attention")
    parser.add_argument("--native", help="Gufo transcription endpoint using native attention")
    parser.add_argument("--cascade", help="Gufo transcription endpoint using MLIR-AIR cascade attention")
    parser.add_argument("--amd", help="Optional Gufo transcription endpoint using AMD attention")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    modes = tuple(mode for mode in BACKENDS if getattr(args, mode))
    if len(modes) < 2:
        parser.error("add at least one attention backend to compare against CPU")
    with args.out.open("x", encoding="utf-8") as output:
        for audio in args.audio:
            timings = {mode: [] for mode in modes}
            for i in range(args.rounds + 1):
                shift = i % len(modes)
                for mode in modes[shift:] + modes[:shift]:
                    elapsed, item = request(getattr(args, mode), mode, audio)
                    if i:
                        timings[mode].append(elapsed)
                    row = dict(audio=str(audio), round=i, mode=mode, elapsed_ms=elapsed,
                               text=item["text"], segments=item["segments"])
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
            print(json.dumps(dict(audio=str(audio), **{m: percentiles(t) for m, t in timings.items()})),
                  flush=True)


if __name__ == "__main__":
    main()
