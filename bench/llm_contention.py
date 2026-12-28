"""Compare two warmed ASR servers under the same Vulkan LLM workload."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from threading import Event
from time import perf_counter
from urllib.request import Request, urlopen


PROMPT = (
    "Measurements show that rainfall and temperature differ across five stations. " * 110
    + "\nExplain the measurements as a technical report:"
)


def generate(url: str, submitted: Event, first_token: Event) -> dict:
    request = Request(url, data=json.dumps({
        "prompt": PROMPT, "n_predict": 128, "ignore_eos": True,
        "temperature": 0, "cache_prompt": False, "stream": True,
    }).encode(), headers={"Content-Type": "application/json"})
    start = perf_counter()
    submitted.set()
    first_ms = None
    with urlopen(request, timeout=20) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            chunk = json.loads(line[6:])
            now = perf_counter()
            if first_ms is None and chunk.get("content") and not chunk.get("stop"):
                first_ms = (now - start) * 1000
                first_token.set()
            if chunk.get("stop"):
                timing = chunk["timings"]
                if (first_ms is None or first_ms < timing["prompt_ms"] * 0.9
                        or timing["predicted_n"] != 128 or timing["prompt_n"] <= 1000):
                    raise ValueError(f"unexpected LLM run: TTFT={first_ms}, {timing}")
                return dict(ttft_ms=first_ms, prefill_ms=timing["prompt_ms"],
                            tok_s=timing["predicted_per_second"], llm_end=now)
    raise ValueError("LLM stream ended without timings")


def transcribe(mode: str, url: str, audio: Path) -> dict:
    start = perf_counter()
    raw = subprocess.check_output([
        "curl", "-fsS", "--max-time", "12", url, "-F", "model=whisper-large-v3-turbo",
        "-F", "language=en", "-F", "response_format=verbose_json", "-F", "temperature=0",
        "-F", "temperature_inc=0", "-F", f"file=@{audio}",
    ])
    end = perf_counter()
    result = json.loads(raw)
    if not result["text"].strip():
        raise ValueError(f"empty {mode} transcript for {audio}")
    if mode == "npu":
        decoder = result["inference_provenance"]["text_decoder"]
        if decoder["backend"] != "gufo-bfpgemm-prefill+cpu-vnni-decode":
            raise ValueError(f"unexpected NPU + CPU backend: {decoder}")
    return dict(asr_ms=(end - start) * 1000, asr_start=start, asr_end=end, text=result["text"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", required=True, help="llama-server /completion URL")
    parser.add_argument("--npu", required=True, help="Gufo /v1/audio/transcriptions URL")
    parser.add_argument("--vulkan", required=True, help="whisper-server /inference URL")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("audio", type=Path, nargs="+")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    modes = ("none", "npu", "vulkan")
    urls = {"npu": args.npu, "vulkan": args.vulkan}
    with args.out.open("x", encoding="utf-8") as out, ThreadPoolExecutor(1) as pool:
        for audio in args.audio:
            for mode, url in urls.items():
                transcribe(mode, url, audio)
            for phase in ("prefill", "decode"):
                for i in range(-1, args.rounds):
                    shift = i % len(modes)
                    for mode in modes[shift:] + modes[:shift]:
                        submitted, first_token = Event(), Event()
                        job = pool.submit(generate, args.llm, submitted, first_token)
                        row = dict(stem=audio.stem, phase=phase, round=i, mode=mode)
                        if mode != "none":
                            start_at = first_token if phase == "decode" else submitted
                            if not start_at.wait(15):
                                if job.done():
                                    job.result()
                                raise TimeoutError(f"LLM did not reach {phase}")
                            row.update(transcribe(mode, urls[mode], audio))
                        row.update(job.result())
                        if mode != "none":
                            row["overlap_ms"] = (min(row["asr_end"], row["llm_end"]) - row["asr_start"]) * 1000
                            if row["overlap_ms"] <= 0:
                                raise ValueError(f"ASR did not overlap the LLM request: {row}")
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        out.flush()
                        print(audio.stem, phase, i, mode, flush=True)


if __name__ == "__main__":
    main()
