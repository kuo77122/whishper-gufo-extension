#!/usr/bin/env python3
"""Run paired FLEURS test splits, keeping at most one locale's audio on disk."""

import argparse
from argparse import Namespace
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

from fleurs import LOCALES, REVISION, load_predictions, load_split, run, score

DATA = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data"
BACKENDS = {
    "npu": ("gufo-bfpgemm+cascade-attention", "gufo-bfpgemm-prefill+cpu-vnni-decode"),
    "hip": ("hip-bf16-gemm+flash64", "hip-bf16-prefill+w8a32-decode"),
    "vulkan-q8": (None, None),
}
REVIEW_DELTA_PP = 0.5


def download(url, target):
    subprocess.run(["curl", "-fLsS", "--retry", "3", "--connect-timeout", "15", "--max-time", "600",
                    "-o", str(target), url], check=True)


def stage_audio(archive, destination, filenames):
    pending = set(filenames)
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            path = PurePosixPath(member.name)
            if path.parent != PurePosixPath("test") or path.name not in pending:
                continue
            if not member.isfile():
                raise ValueError(f"expected a regular WAV, got {member.name}")
            with source.extractfile(member) as audio, (destination / path.name).open("xb") as output:
                shutil.copyfileobj(audio, output)
            pending.remove(path.name)
            if not pending:
                return
    raise ValueError(f"missing {len(pending)} requested recordings in {archive}")


def evaluate(locale, args):
    language, primary = LOCALES[locale]
    destination = args.out / locale
    destination.mkdir(exist_ok=True)
    coverage = "auto" if language is None else "fixed"
    result_file = destination / ("smoke.json" if args.limit else "scores.json")
    if result_file.exists():
        return json.loads(result_file.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix=f"audio-{locale}-", dir=args.out) as work:
        audio = Path(work)
        tsv = destination / "test.tsv"
        if not tsv.exists():
            fetched = audio / "test.tsv"
            download(f"{DATA}/{locale}/test.tsv", fetched)
            fetched.replace(tsv)
        rows = load_split(tsv)
        if args.limit:
            rows = dict(list(rows.items())[:args.limit])
        archive = audio / "test.tar.gz"
        download(f"{DATA}/{locale}/audio/test.tar.gz", archive)
        stage_audio(archive, audio, (path for path, _ in rows.values()))
        archive.unlink()
        scores = {}
        for (name, (encoder, decoder)), url in zip(BACKENDS.items(), args.urls, strict=True):
            predictions = destination / f"{name}.json"
            run(Namespace(tsv=tsv, audio=audio, out=predictions, locale=locale, model="whisper-large-v3-turbo",
                          limit=args.limit, resume=True, warmup=0, timeout=120, url=url, require_npu=False,
                          whisper_cpp=name == "vulkan-q8", encoder_backend=[encoder] if encoder else None,
                          decoder_backend=decoder))
            hyps = load_predictions(predictions, rows, locale, bool(args.limit))
            scores[name] = {metric: score(rows, hyps, metric) for metric in ("wer", "cer_with_marks")}
    metric = "cer_with_marks" if primary == "cer" else primary
    baseline = scores["vulkan-q8"][metric]
    deltas = {backend: scores[backend][metric] - baseline for backend in ("npu", "hip")}
    result = {"locale": locale, "language": language, "coverage": coverage, "clips": len(rows),
              "smoke": bool(args.limit), "primary_metric": metric, "scores_pct": scores,
              "delta_vs_q8_pp": deltas,
              "review": None if args.limit or language is None else
              [backend for backend, delta in deltas.items() if delta > REVIEW_DELTA_PP]}
    temp = result_file.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(result_file)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="dedicated directory for this run and its checkpoints")
    parser.add_argument("--locale", action="append", choices=LOCALES, help="repeat to select locales; default is all")
    parser.add_argument("--limit", type=int, default=0, help="clips per locale for smoke only")
    parser.add_argument("urls", metavar="URL", nargs=3, help="server base URLs in NPU, HIP, Vulkan Q8_0 order")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"dataset_revision": REVISION, "urls": args.urls, "clip_limit": args.limit}
    manifest_path = args.out / "campaign.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        parser.error("campaign inputs changed; use a new output directory")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    failed = False
    for locale in args.locale or LOCALES:
        try:
            print(json.dumps(evaluate(locale, args), ensure_ascii=False), flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, tarfile.TarError) as error:
            print(json.dumps({"locale": locale, "error": str(error)}, ensure_ascii=False), flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
