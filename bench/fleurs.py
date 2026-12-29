#!/usr/bin/env python3
"""Compare Whisper transcriptions on a pinned FLEURS locale and test split."""

import argparse
import csv
import json
import re
import secrets
import statistics
import subprocess
import time
import unicodedata
import urllib.request
from pathlib import Path


REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LOCALE_CONFIG = json.loads(Path(__file__).with_name("fleurs_locales.json").read_text(encoding="utf-8"))
LOCALES = {locale: (code, metric) for locale, (code, _, metric) in LOCALE_CONFIG.items()}
WHISPER_CPP_LANGUAGE_NAMES = {code: name for code, name, _ in LOCALE_CONFIG.values() if code}


def load_split(path):
    rows = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.reader(source, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(row) < 3 or not row[0] or Path(row[1]).name != row[1] or not row[1].endswith(".wav"):
                raise ValueError(f"invalid FLEURS row {row!r}")
            # Match cohere-transcribe-gufo-extension: first recording per sentence ID.
            rows.setdefault(row[0], (row[1], row[2]))
    if not rows:
        raise ValueError("empty FLEURS split")
    return rows


def normalize(text, metric):
    text = unicodedata.normalize("NFC", re.sub(r"\([^)]*\)|（[^）]*）", "", text)).lower()
    if metric == "wer":
        return "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in text).split()
    categories = "LNM" if metric == "cer_with_marks" else "LN"
    return [c for c in text if unicodedata.category(c)[0] in categories]


def distance(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, left in enumerate(ref, 1):
        last, row = row, [i]
        for j, right in enumerate(hyp, 1):
            row.append(min(last[j] + 1, row[-1] + 1, last[j - 1] + (left != right)))
    return row[-1]


def score(rows, predictions, metric, convert=None):
    refs = [row[1] for row in rows.values()]
    hyps = [predictions[key] for key in rows]
    if convert:
        lines = [text.replace("\n", " ").replace("\r", " ") for text in refs + hyps]
        converted = subprocess.run(convert, input="\n".join(lines) + "\n", encoding="utf-8",
                                   check=True, stdout=subprocess.PIPE).stdout.split("\n")
        if len(converted) != len(lines) + 1 or converted[-1]:
            raise ValueError("converter must return one line per input line")
        refs, hyps = converted[:len(rows)], converted[len(rows):-1]
    edits = units = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        ref, hyp = normalize(ref, metric), normalize(hyp, metric)
        units += len(ref)
        edits += distance(ref, hyp)
    if not units:
        raise ValueError("no scoreable units in references")
    return 100 * edits / units


def transcribe(url, language, model, path, timeout, *, whisper_cpp=False):
    boundary = secrets.token_hex(16)
    fields = {"model": model, "response_format": "verbose_json"}
    if language:
        fields["language"] = language
    endpoint = "/v1/audio/transcriptions"
    if whisper_cpp:
        endpoint = "/inference"
        fields.update(language=language or "auto", temperature="0", temperature_inc="0")
    body = "".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
                   for key, value in fields.items())
    body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
             'filename="audio.wav"\r\nContent-Type: audio/wav\r\n\r\n')
    request = urllib.request.Request(
        url.rstrip("/") + endpoint,
        data=body.encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    if whisper_cpp and language and result.get("language") not in (language, WHISPER_CPP_LANGUAGE_NAMES[language]):
        raise ValueError(f"{path}: expected whisper.cpp language {language}, got {result.get('language')!r}")
    return result


def percentiles(times):
    ordered = sorted(times)
    p95_index = (95 * len(ordered) + 99) // 100 - 1
    return {"p50_ms": statistics.median(ordered), "p95_ms": ordered[p95_index]}


def input_rows(args):
    split = load_split(args.tsv)
    rows = dict(list(split.items())[:args.limit]) if args.limit else split
    for path, _ in rows.values():
        if not (args.audio / path).is_file():
            raise FileNotFoundError(args.audio / path)
    return split, rows


def checkpoint(args, split, records, settings):
    result = {"revision": REVISION, "split": "test", "locale": args.locale, "settings": settings,
              "complete": len(records) == len(split), "records": records}
    temporary = args.out.with_name(args.out.name + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)


def resume(args, rows, settings):
    if not args.resume or not args.out.exists():
        return {}
    data = json.loads(args.out.read_text(encoding="utf-8"))
    if ((data["revision"], data["split"], data["locale"]) != (REVISION, "test", args.locale)
            or data.get("settings") != settings):
        raise ValueError("checkpoint dataset, backend, or options changed")
    records = data["records"]
    if not records.keys() <= rows.keys() or any(
            record["file"] != rows[key][0] or not isinstance(record["text"], str)
            or not isinstance(record["ms"], (int, float)) for key, record in records.items()):
        raise ValueError("checkpoint contains different recordings or invalid predictions")
    return records


def report(split, records):
    print(json.dumps({"clips": len(records), "complete": len(records) == len(split),
                      **percentiles([item["ms"] for item in records.values()])}))


def run(args):
    split, rows = input_rows(args)
    language, _ = LOCALES[args.locale]
    settings = {"kind": "whisper.cpp-http" if args.whisper_cpp else "http",
                "url": args.url.rstrip("/"), "model": args.model, "require_npu": args.require_npu}
    encoders = args.encoder_backend or []
    expected_backends = {}
    if encoders:
        expected_backends["audio_encoder"] = encoders[0] if len(encoders) == 1 else encoders
    if args.decoder_backend:
        expected_backends["text_decoder"] = args.decoder_backend
    if expected_backends:
        settings["expected_backends"] = expected_backends
    records = resume(args, rows, settings)
    pending = [(key, path) for key, (path, _) in rows.items() if key not in records]
    for _, path in pending[:args.warmup]:
        transcribe(args.url, language, args.model, args.audio / path, args.timeout, whisper_cpp=args.whisper_cpp)
    for key, path in pending:
        start = time.perf_counter()
        try:
            response = transcribe(args.url, language, args.model, args.audio / path, args.timeout,
                                  whisper_cpp=args.whisper_cpp)
        except OSError as error:
            raise RuntimeError(f"FLEURS {args.locale} {key}, {path}: {error}") from error
        elapsed = (time.perf_counter() - start) * 1000
        if args.require_npu:
            for stage in ("audio_encoder", "text_decoder"):
                info = response.get("inference_provenance", {}).get(stage, {})
                if (info.get("device_type") != "npu" or info.get("execution_verified") is not True
                        or info.get("cpu_fallback") is not False):
                    raise ValueError(f"sentence {key}: missing verified NPU execution for {stage}")
        for stage, backend in expected_backends.items():
            info = response.get("inference_provenance", {}).get(stage, {})
            allowed = [backend] if isinstance(backend, str) else backend
            if (info.get("backend") not in allowed or info.get("execution_verified") is not True
                    or info.get("cpu_fallback") is not False):
                raise ValueError(f"sentence {key}: expected verified {stage} backend {backend}, got {info}")
        records[key] = {"file": path, "text": response["text"], "ms": elapsed}
        if language is None:
            records[key]["detected_language"] = response.get("language")
        if len(encoders) > 1:
            records[key]["encoder_backend"] = response["inference_provenance"]["audio_encoder"]["backend"]
        checkpoint(args, split, records, settings)
    report(split, records)


def reference(args):
    # An evaluation-only dependency; the Gufo extension does not import Whisper or Torch.
    from importlib.metadata import version

    import whisper

    split, rows = input_rows(args)
    language, _ = LOCALES[args.locale]
    settings = {"kind": "openai", "version": version("openai-whisper"), "model": "turbo",
                "device": args.device, "precision": "fp32"}
    records = resume(args, rows, settings)
    pending = [(key, path) for key, (path, _) in rows.items() if key not in records]
    if not pending:
        report(split, records)
        return
    model = whisper.load_model("turbo", device=args.device, download_root=str(args.cache))
    for key, path in pending:
        start = time.perf_counter()
        response = model.transcribe(str(args.audio / path), language=language, task="transcribe",
                                    temperature=0, beam_size=1, fp16=False, sample_len=256,
                                    condition_on_previous_text=False, without_timestamps=True,
                                    no_speech_threshold=None, verbose=None)
        records[key] = {"file": path, "text": response["text"], "ms": (time.perf_counter() - start) * 1000}
        checkpoint(args, split, records, settings)
    report(split, records)


def load_predictions(path, rows, locale, subset):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["revision"], data["split"], data["locale"]) != (REVISION, "test", locale):
        raise ValueError(f"wrong dataset identity in {path}")
    preds = data["records"]
    if (not subset and (not data["complete"] or set(preds) != set(rows))) or not preds or not preds.keys() <= rows.keys():
        raise ValueError(f"wrong sentence set in {path}")
    for key, record in preds.items():
        if record["file"] != rows[key][0] or not isinstance(record["text"], str):
            raise ValueError(f"invalid prediction for {key} in {path}")
    return {key: record["text"] for key, record in preds.items()}


def summarize(args):
    rows = load_split(args.tsv)
    predictions = load_predictions(args.predictions, rows, args.locale, False)
    result = {"clips": len(rows), "wer_pct": score(rows, predictions, "wer"),
              "cer_pct": score(rows, predictions, "cer"),
              "cer_with_marks_pct": score(rows, predictions, "cer_with_marks")}
    if args.converter:
        result["unified_script_cer_pct"] = score(rows, predictions, "cer", args.converter)
    print(json.dumps(result))


def compare(args):
    _, metric = LOCALES[args.locale]
    rows = load_split(args.tsv)
    candidate = load_predictions(args.candidate, rows, args.locale, args.subset)
    reference = load_predictions(args.reference, rows, args.locale, args.subset)
    if candidate.keys() != reference.keys():
        raise ValueError("both backends must score exactly the same recordings")
    rows = {key: rows[key] for key in candidate}
    cand_score, ref_score = (score(rows, preds, metric) for preds in (candidate, reference))
    delta = cand_score - ref_score
    result = {"clips": len(rows), "metric": metric, "whisper_turbo_pct": cand_score,
              "openai_reference_pct": ref_score, "delta_pp": delta,
              "passed": None if args.subset else delta <= 0.5}
    if args.locale == "cmn_hans_cn":
        if not args.converter and not args.subset:
            raise ValueError("full Mandarin evaluation requires --converter for unified-script CER")
        if args.converter:
            cand, ref = (score(rows, preds, metric, args.converter) for preds in (candidate, reference))
            result["unified_script_cer"] = {"whisper_turbo_pct": cand, "openai_reference_pct": ref}
    print(json.dumps(result))
    return 1 if result["passed"] is False else 0


def main():
    root = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--locale", choices=LOCALES, required=True)
    common.add_argument("--tsv", type=Path, required=True)
    inputs = argparse.ArgumentParser(add_help=False)
    inputs.add_argument("--audio", type=Path, required=True)
    inputs.add_argument("--out", type=Path, required=True)
    inputs.add_argument("--limit", type=int, default=0, help="smoke test only; 0 runs the entire split")
    inputs.add_argument("--resume", action="store_true", help="continue matching predictions in the output file")
    commands = root.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("run", parents=[common, inputs], help="record HTTP transcripts and wall times")
    collect.add_argument("--url", default="http://127.0.0.1:8080")
    collect.add_argument("--model", default="whisper-large-v3-turbo")
    collect.add_argument("--warmup", type=int, default=10)
    collect.add_argument("--timeout", type=float, default=60)
    collect.add_argument("--require-npu", action="store_true")
    collect.add_argument("--whisper-cpp", action="store_true",
                         help="use whisper-server /inference with temperature fallback disabled")
    collect.add_argument("--encoder-backend", action="append",
                         help="allowed audio encoder backend (repeat for multiple window shapes)")
    collect.add_argument("--decoder-backend", help="require the reported text decoder backend")
    baseline = commands.add_parser("reference", parents=[common, inputs], help="record OpenAI Whisper Turbo FP32")
    baseline.add_argument("--cache", type=Path, required=True, help="local directory for the official checkpoint")
    baseline.add_argument("--device", default="cpu")
    evaluate = commands.add_parser("compare", parents=[common], help="compare against separate OpenAI predictions")
    evaluate.add_argument("--candidate", type=Path, required=True)
    evaluate.add_argument("--reference", type=Path, required=True)
    evaluate.add_argument("--converter", nargs="+", help="command converting each stdin line to simplified Chinese")
    evaluate.add_argument("--subset", action="store_true", help="score a matching smoke subset without a pass verdict")
    summary = commands.add_parser("score", parents=[common], help="score full-split predictions against FLEURS labels")
    summary.add_argument("--predictions", type=Path, required=True)
    summary.add_argument("--converter", nargs="+", help="command converting each stdin line to the same script")
    args = root.parse_args()
    if args.command == "score":
        return summarize(args)
    if args.command == "compare":
        if LOCALES[args.locale][0] is None:
            root.error("the fixed-language accuracy gate does not apply to auto-detect locales")
        return compare(args)
    if args.limit < 0:
        root.error("--limit must be nonnegative")
    if args.command == "reference":
        return reference(args)
    if args.whisper_cpp and (args.require_npu or args.encoder_backend or args.decoder_backend):
        root.error("--whisper-cpp cannot report Gufo backend provenance")
    if args.warmup < 0 or args.timeout <= 0:
        root.error("--warmup must be nonnegative; --timeout must be positive")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
