#!/usr/bin/env python3
"""Qualify an installed Whisper release and measure warm HIP requests, one server at a time."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import subprocess

from registry_asr import HIP_DECODER, HIP_ENCODER, multipart, ready, request

IMAGE = "ghcr.io/gufo-org/toolboxes/gufo-runtime:0.45.0"
PORT = 18863
SPECULATIVE = "hip-bf16-prefill+w8a32-speculative"
MULTILINGUAL_DRAFT = {
    "hf": "wilsonzheng0327/Whisper-large-v3-distil-draft",
    "revision": "257104348ea24677cf6338967592a9d6078b383b",
    "files": {
        "model.safetensors": 1512875008,
        "config.json": "e771f2e9f9ebb1838830c00d3aa2ce7e240874ef0133fa5fab8cd189ca766cdb",
        "tokenizer.json": "5c1bf30c9e716e1477bedef846b01be0013daecb89e9e3ef7ab89b23c178df1b",
    },
}


@dataclass(frozen=True)
class Fixture:
    id: str
    path: Path
    language: str
    reference: Path | None


@dataclass(frozen=True)
class Mode:
    id: str
    model: str
    root: Path
    fixtures: tuple[Fixture, ...]
    width: int = 0
    timestamps: bool = False


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    value = sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        value.update(block)
    return value.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_assets(args, modes):
    installed = load(args.modules / "installed.json")
    extension, = [row for row in installed["extensions"] if row["name"] == "whisper_turbo"]
    if extension["version"] != args.extension_version:
        raise ValueError(f"Unexpected module version: {extension}")
    modules = sorted((args.modules / "whisper_turbo" / "modules").glob("*.so"))
    if not modules:
        raise ValueError(f"No installed Whisper modules under {args.modules}")
    lock = load(Path(__file__).resolve().parents[1] / "models.lock.json")["models"]
    models = {}
    for mode in modes:
        if mode.model in models:
            continue
        weights = lock[mode.model]["weights"]
        for entry in weights["files"]:
            path = mode.root / entry["path"]
            if path.stat().st_size != entry["size"]:
                raise ValueError(f"Unexpected pinned model file size: {path}")
        models[mode.model] = {"path": str(mode.root), "source": weights["source"]}
    index = load(args.breeze / "model.safetensors.index.json")
    shards = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
    if set(index["weight_map"].values()) != shards or (args.breeze / "model.safetensors").exists():
        raise ValueError("Breeze qualification must use the two indexed shards, not merged weights")
    for name, expected in MULTILINGUAL_DRAFT["files"].items():
        path = args.draft / name
        actual = path.stat().st_size if isinstance(expected, int) else digest(path)
        if actual != expected:
            raise ValueError(f"Unexpected official multilingual draft asset: {path}")
    return {"extension": extension, "modules": {path.name: digest(path) for path in modules},
            "models": models, "draft": {"path": str(args.draft), **MULTILINGUAL_DRAFT}}


@contextmanager
def server(args, mode, sweep):
    root = "/breeze" if mode.model == "breeze-asr-26" else "/model"
    command = ["docker", "run", "-d", "--security-opt", "label=disable", "--device", "/dev/kfd",
               "--device", args.render_device, "-p", f"127.0.0.1::{PORT}",
               "-v", f"{args.modules}:/modules:ro", "-v", f"{mode.root}:{root}:ro",
               "-e", "GUFO_EXTENSIONS_DIR=/modules", "--entrypoint", "/bin/gufo"]
    if mode.width:
        command += ["-v", f"{args.draft}:/draft:ro"]
    command += [args.image, "serve", "asr", "--host", "0.0.0.0", "--port", str(PORT),
                "--model", root, "--no-download", "--whisper-hip"]
    if mode.width:
        command += ["--whisper-draft-model", "/draft", "--whisper-multilingual-draft",
                    "--whisper-speculative-tokens", str(mode.width)]
    if mode.timestamps:
        command += ["--whisper-timestamps"]
    prefix = args.out / f"{mode.id}-{sweep}"
    save(prefix.with_suffix(".command.json"), command)
    ident = subprocess.check_output(command, text=True).strip()
    waiter = None
    try:
        waiter = subprocess.Popen(["docker", "wait", ident], stdout=subprocess.DEVNULL)
        mapping = subprocess.check_output(["docker", "port", ident, f"{PORT}/tcp"], text=True).strip()
        host, port = mapping.rsplit(":", 1)
        if host != "127.0.0.1":
            raise ValueError(f"Unexpected Docker port mapping: {mapping}")
        ready(int(port), waiter)
        yield int(port)
    finally:
        try:
            with prefix.with_suffix(".log").open("wb") as log:
                subprocess.run(["docker", "stop", "-t", "2", ident], stdout=subprocess.DEVNULL, check=True)
                subprocess.run(["docker", "logs", ident], stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            subprocess.run(["docker", "rm", "-f", ident], stdout=subprocess.DEVNULL, check=True)
            if waiter:
                waiter.wait(timeout=12)


def qualify(row, mode, fixture, reference, parity, device):
    result = row["response"]
    if (row["status"] != 200 or result.get("error") or result.get("incomplete")
            or not result.get("text", "").strip() or result.get("language") != fixture.language):
        raise ValueError(f"Expected completed {fixture.language} transcription: {row}")
    if mode.timestamps and not result.get("segments"):
        raise ValueError(f"Expected timestamped Turbo control: {result}")
    if reference is not None and result["text"] != reference:
        raise ValueError(f"Exact reference text differs: {result['text']!r} != {reference!r}")
    signature = {key: result.get(key) for key in ("text", "language", "duration", "segments", "generated_tokens")}
    key = mode.model, fixture.id
    if signature != parity.setdefault(key, signature):
        raise ValueError(f"Transcription changed for {key}: {signature!r} != {parity[key]!r}")
    provenance = result["inference_provenance"]
    if provenance["source"] != "whisper_turbo":
        raise ValueError(f"Unexpected source: {provenance}")
    decoder = SPECULATIVE if mode.width else HIP_DECODER
    for stage, backend in (("audio_encoder", HIP_ENCODER), ("text_decoder", decoder)):
        proof = provenance[stage]
        if (proof["backend"] != backend or proof["device_type"] != "gpu" or not proof["device_name"]
                or proof["execution_verified"] is not True or proof["cpu_fallback"] is not False
                or proof["device_name"] != device.setdefault("name", proof["device_name"])):
            raise ValueError(f"Unexpected HIP provenance for {stage}: {proof}")
    timings = {}
    for field in row["server_timing"].split(","):
        name, value = field.strip().split(";dur=", 1)
        timings[name] = float(value)
    for stage in ("audio_encoder", "text_decoder"):
        if not math.isfinite(timings[stage]) or timings[stage] <= 0:
            raise ValueError(f"Invalid stage timing: {timings}")
    return {"http_ms": row["http_ms"], "encoder_ms": timings["audio_encoder"],
            "decoder_ms": timings["text_decoder"]}


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("modules", "out", "v3", "draft", "breeze", "turbo", "fleurs-audio", "taigi-audio", "turbo-audio"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("v2", "v3-reference-dir", "taigi-reference-dir", "turbo-reference"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--extension-version", default="0.2.0")
    parser.add_argument("--revision", help="source revision or candidate tree identifier for the mounted module")
    parser.add_argument("--render-device", default="/dev/dri/renderD128")
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--repeats", type=int, default=3, help="measured requests per fixture per sweep")
    parser.add_argument("--width2", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    return args


def plan(args):
    fleurs = tuple(Fixture(uid, args.fleurs_audio / f"{locale}-{uid}.wav", lang,
                           args.v3_reference_dir / f"{uid}-1.json" if args.v3_reference_dir else None)
                   for uid, locale, lang in (("1743", "ja_jp", "ja"), ("1754", "ja_jp", "ja"),
                                             ("1779", "cmn_hans_cn", "zh"), ("1843", "cmn_hans_cn", "zh")))

    def taigi(language, suffix):
        return tuple(Fixture(uid, args.taigi_audio / f"{uid}.wav", language,
                             args.taigi_reference_dir / f"{uid}-{suffix}.json" if args.taigi_reference_dir else None)
                     for uid in ("taigi1", "taigi2", "taigi3", "taigi4", "joined"))

    v3 = [Mode("v3-greedy", "whisper-large-v3", args.v3, fleurs),
          Mode("v3-width4", "whisper-large-v3", args.v3, fleurs, width=4)]
    if args.width2:
        v3.append(Mode("v3-width2", "whisper-large-v3", args.v3, fleurs, width=2))
    controls = [Mode("breeze", "breeze-asr-26", args.breeze, taigi("nan", "breeze"))]
    if args.v2:
        controls.append(Mode("v2-taigi", "whisper-large-v2", args.v2, taigi("zh", "original")))
    controls.append(Mode("turbo-hip", "whisper-large-v3-turbo", args.turbo,
                         (Fixture("english", args.turbo_audio, "en", args.turbo_reference),), timestamps=True))
    return v3 + controls, (v3 + controls, list(reversed(v3)) + list(reversed(controls)))


def main():
    args = parse()
    modes, sweeps = plan(args)
    metadata = checked_assets(args, modes)
    metadata.update({"runtime_image": args.image, "revision": args.revision,
                     "render_device": args.render_device, "repeats_per_sweep": args.repeats})
    payloads, references = {}, {}
    for fixture in {fixture for mode in modes for fixture in mode.fixtures}:
        audio = fixture.path.read_bytes()
        payloads[fixture] = audio
        references[fixture] = load(fixture.reference)["text"] if fixture.reference else None
    metadata["fixtures"] = {mode.id: [{"id": fixture.id, "language": fixture.language,
                                       "path": str(fixture.path), "sha256": sha256(payloads[fixture]).hexdigest(),
                                       "reference": str(fixture.reference) if fixture.reference else None}
                                      for fixture in mode.fixtures] for mode in modes}
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError(f"Output directory must be empty: {args.out}")
    save(args.out / "metadata.json", metadata)
    parity, device = {}, {}
    metrics = {mode.id: {fixture.id: [] for fixture in mode.fixtures} for mode in modes}
    with (args.out / "requests.jsonl").open("w", encoding="utf-8") as raw:
        for sweep, order in enumerate(sweeps):
            for mode in order:
                fixtures = mode.fixtures if sweep == 0 else mode.fixtures[::-1]
                uploads = {fixture: multipart(payloads[fixture], model=mode.model, language=fixture.language)
                           for fixture in fixtures}
                with server(args, mode, sweep) as port:
                    for run in range(-1, args.repeats):
                        shift = max(run, 0) % len(fixtures)
                        for fixture in fixtures[shift:] + fixtures[:shift]:
                            status, response, elapsed, timing = request(port, uploads[fixture])
                            row = {"mode": mode.id, "sweep": sweep, "run": run, "fixture": fixture.id,
                                   "status": status, "response": response, "http_ms": 1000 * elapsed,
                                   "server_timing": timing}
                            raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                            raw.flush()
                            observed = qualify(row, mode, fixture, references[fixture], parity, device)
                            if run >= 0:
                                metrics[mode.id][fixture.id].append(observed)
                print(f"PASS {mode.id}, sweep {sweep + 1}", flush=True)
    summary = []
    for mode in modes:
        for fixture in mode.fixtures:
            runs = metrics[mode.id][fixture.id]
            summary.append({"mode": mode.id, "model": mode.model, "fixture": fixture.id,
                            "language": fixture.language, "width": mode.width or None, "samples": len(runs),
                            "device": device["name"], "decoder": SPECULATIVE if mode.width else HIP_DECODER,
                            "metrics": {key: median(row[key] for row in runs) for key in runs[0]},
                            "text": parity[mode.model, fixture.id]["text"]})
    save(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
