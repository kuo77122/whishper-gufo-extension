#!/usr/bin/env python3
"""Measure and exercise an installed Whisper module on a Linux Strix Halo host."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
from datetime import date
import hashlib
import http.client
import io
import json
import math
from pathlib import Path
import platform
import re
import socket
import statistics
import subprocess
import threading
import time
import wave

from xdna2_baseline import HIP_DECODER, HIP_ENCODER, NPU_DECODER, NPU_ENCODER
from cold_cache import evict, model_files

MODEL = "whisper-large-v3-turbo"
HOST = "strix-halo-linux"
ENDPOINT = "/v1/audio/transcriptions"
MODES = {"gpu": ("HIP", HIP_ENCODER, HIP_DECODER), "npu": ("NPU + CPU", NPU_ENCODER, NPU_DECODER)}


def multipart(audio, **fields):
    boundary = "gufo-asr-registry-fixture"
    fields = {"model": MODEL, "language": "en", "response_format": "verbose_json", **fields}
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields.items()]
    parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="fixture.wav"\r\n'
              'Content-Type: audio/wav\r\n\r\n'.encode(), audio, f'\r\n--{boundary}--\r\n'.encode()]
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def request(port, upload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    start = time.monotonic()
    try:
        conn.request("POST", ENDPOINT, *upload)
        response = conn.getresponse()
        result = json.loads(response.read())
        return response.status, result, time.monotonic() - start, response.getheader("Server-Timing", "")
    finally:
        conn.close()


def check(response, mode, transcript=None):
    status, result, elapsed, timing = response
    if status != 200 or result.get("incomplete") or not result.get("text", "").strip() or not result.get("segments"):
        raise ValueError(f"expected completed timestamped transcription: {response[:2]}")
    _, encoder, decoder = MODES[mode]
    for stage, backend in (("audio_encoder", encoder), ("text_decoder", decoder)):
        proof = result["inference_provenance"][stage]
        if proof["backend"] != backend or not proof["execution_verified"] or proof["cpu_fallback"]:
            raise ValueError(f"unexpected {stage}: {proof}")
    actual = (result["text"], result["segments"])
    if transcript is not None and actual != transcript:
        raise ValueError("concurrent or recovery request changed the transcript or timestamps")
    return actual, elapsed, timing


def ready(port, process):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and process.poll() is None:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/ready")
            with conn.getresponse() as response:
                response.read()
                if response.status == 200:
                    return
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(0.025)
    raise RuntimeError("Gufo did not become ready; see the server log")


def wav_variant(audio, *, repeats=1, silence=False):
    with wave.open(io.BytesIO(audio)) as source:
        params, frames = source.getparams(), source.readframes(source.getnframes())
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setparams(params)
        target.writeframes(bytes(len(frames)) if silence else frames * repeats)
    return output.getvalue()


def cancel(port, upload, log):
    with log.open() as entries:
        entries.seek(0, 2)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("POST", ENDPOINT, *upload)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                line = next((line for line in entries if f"event=received method=POST path={ENDPOINT}" in line), None)
                if line:
                    request_id = re.search(r"\brequest=(\S+)", line)[1]
                    break
                time.sleep(0.01)
            else:
                raise RuntimeError("server did not log receipt of the cancellation request")
            conn.sock.shutdown(socket.SHUT_RDWR)
        finally:
            conn.close()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            for line in entries:
                if f"request={request_id} " in line and "event=completed" in line:
                    if "status=499 " not in line or "error_code=cancelled" not in line:
                        raise RuntimeError(f"disconnect did not cancel inference: {line.strip()}")
                    return line.strip()
            time.sleep(0.02)
    raise RuntimeError("server did not log termination of the disconnected request")


def peak_resident(pid):
    return int(re.search(r"^VmHWM:\s+(\d+) kB", Path(f"/proc/{pid}/status").read_text(), re.M)[1]) * 1024


def device_memory():
    hip = ctypes.CDLL("libamdhip64.so")
    query = hip.hipMemGetInfo
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    free_ptr, total_ptr = ctypes.byref(free), ctypes.byref(total)

    def used():
        if query(free_ptr, total_ptr):
            raise RuntimeError("hipMemGetInfo failed on the benchmark GPU")
        return total.value - free.value
    return used


def burst(port, upload, concurrency, mode, reference):
    barrier = threading.Barrier(concurrency)
    def one():
        barrier.wait(timeout=10)
        return check(request(port, upload), mode, reference)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        requests = [pool.submit(one) for _ in range(concurrency)]
        replies = [job.result() for job in requests]
    return [reply[1] for reply in replies], time.monotonic() - start


def server_command(args, mode):
    flag = ["--whisper-hip"] if mode == "gpu" else ["--whisper-cpu-decoder", "--whisper-encoder-attention",
                                                    "cascade", "--whisper-npu-designs", str(args.cascade)]
    return [str(args.gufo), "serve", "asr", "--host", "127.0.0.1", "--port", str(args.port),
            "--model", str(args.model), "--no-download", "--whisper-timestamps", *flag]


@contextmanager
def server(command, port, log):
    with log.open("w") as server_log:
        with subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT) as process:
            try:
                ready(port, process)
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def exercise_requests(port, upload, audio, mode, reference, log):
    with ThreadPoolExecutor(max_workers=2) as pool:
        speech = pool.submit(request, port, upload)
        silence = pool.submit(request, port, multipart(wav_variant(audio, silence=True)))
        check(speech.result(), mode, reference)
        status, silent, _, _ = silence.result()
        if status != 200 or silent.get("text", "").strip():
            raise ValueError("concurrent silent request returned speech or an error")
    invalid, _, _, _ = request(port, multipart(b"not a WAV"))
    if invalid != 400:
        raise ValueError(f"malformed audio returned HTTP {invalid}, expected 400")
    check(request(port, upload), mode, reference)
    cancelled = cancel(port, multipart(wav_variant(audio, repeats=5)), log)
    check(request(port, upload), mode, reference)
    return invalid, cancelled


def smoke(args, mode, audio):
    upload = multipart(audio)
    log = args.out / f"{mode}-smoke.log"
    with server(server_command(args, mode), args.port, log):
        reference, _, _ = check(request(args.port, upload), mode)
        text, segments = reference
        if "every building is constructed stone by stone" not in text.lower():
            raise ValueError(f"fixture transcript lost its reference phrase: {text!r}")
        with wave.open(io.BytesIO(audio)) as wav:
            duration = wav.getnframes() / wav.getframerate()
        previous = 0.0
        for segment in segments:
            start, end = segment["start"], segment["end"]
            if not (math.isfinite(start) and math.isfinite(end) and
                    previous <= start < end <= duration and segment["text"].strip()):
                raise ValueError(f"invalid segment bounds or empty segment text: {segment}")
            previous = end
        burst(args.port, upload, 4, mode, reference)
        exercise_requests(args.port, upload, audio, mode, reference, log)
    print(f"PASS: {mode}: transcript, timestamps, concurrency, silence, invalid audio, cancellation and recovery",
          flush=True)
    return reference


IDLE_SPREAD_BYTES = 1024 * 1024
MEMORY_SAMPLE_S = 0.025
IDLE_SAMPLES = 5
IDLE_TIMEOUT_S = 3


def sample_idle(used, observations):
    # Take the first stable window. The preceding server can leave memory
    # counters in motion briefly after process exit.
    deadline = time.monotonic() + IDLE_TIMEOUT_S
    while time.monotonic() < deadline:
        observations.append(used())
        window = observations[-IDLE_SAMPLES:]
        if len(window) == IDLE_SAMPLES and max(window) - min(window) <= IDLE_SPREAD_BYTES:
            return window
        time.sleep(MEMORY_SAMPLE_S)
    raise ValueError(f"device memory did not settle before launch; idle samples: {observations}")


def memory_summary(idle_samples, work_samples):
    if (len(idle_samples) < 2 or not work_samples or
            any(not isinstance(x, int) or isinstance(x, bool) or x < 0
                for x in [*idle_samples, *work_samples])):
        raise ValueError("device memory requires nonnegative integer idle and workload samples")
    if max(idle_samples) - min(idle_samples) > IDLE_SPREAD_BYTES:
        raise ValueError("device idle memory is unstable by more than 1 MiB")
    idle = statistics.median_low(idle_samples)
    peak = max(work_samples)
    if peak <= idle:
        raise ValueError("device workload peak must exceed the idle baseline")
    return idle, peak, peak - idle


def cold_start(command, port, log, prepare, upload, mode, reference):
    cache = prepare()
    start = time.monotonic()
    with server(command, port, log):
        elapsed = time.monotonic() - start
        actual, _, _ = check(request(port, upload), mode, reference)
    return elapsed, actual, cache


def measure(args, mode, audio):
    command = server_command(args, mode)
    upload = multipart(audio)
    files = model_files(args.model)
    load, cache_evidence, reference = [], [], None
    for iteration in range(3):
        elapsed, reference, cache = cold_start(
            command, args.port, args.out / f"{mode}-cold-{iteration}.log",
            lambda: evict(files), upload, mode, reference)
        load.append(elapsed)
        cache_evidence.append(cache)
        (args.out / f"{mode}-cold-{iteration}.json").write_text(
            json.dumps({"ready_s": elapsed, "files": cache}, indent=2) + "\n")
    if "stone" not in reference[0].lower():
        raise ValueError("the Gufo English fixture transcript lost its reference phrase")

    with server(command, args.port, args.out / f"{mode}-single.log"):
        check(request(args.port, upload), mode, reference)
        single = [check(request(args.port, upload), mode, reference)[1:] for _ in range(5)]

    used = device_memory() if mode == "gpu" else None
    idle_observations, work_samples, sample_times = [], [], []
    stop = threading.Event()

    def record():
        work_samples.append(used())
        sample_times.append(time.monotonic() - origin)

    def sample():
        while not stop.wait(MEMORY_SAMPLE_S):
            record()

    try:
        idle_samples = sample_idle(used, idle_observations) if used else []
    except ValueError:
        (args.out / f"{mode}-idle-failed.json").write_text(json.dumps(idle_observations) + "\n")
        raise
    origin = time.monotonic()
    if used:
        work_samples.append(idle_samples[-1])
        sample_times.append(0.0)
    log = args.out / f"{mode}-memory.log"
    with ThreadPoolExecutor(max_workers=1) as pool:
        sampling = pool.submit(sample) if used else None
        try:
            with server(command, args.port, log) as process:
                try:
                    check(request(args.port, upload), mode, reference)
                    request_times = [check(request(args.port, upload), mode, reference)[1] for _ in range(3)]
                    resident_peak = peak_resident(process.pid)
                finally:
                    stop.set()
                    if sampling:
                        sampling.result()
                if used:
                    record()
        finally:
            stop.set()  # Also release the sampler if launch or readiness fails.
    device_idle = device_peak = device_increment = None
    if used:
        device_idle, device_peak, device_increment = memory_summary(idle_samples, work_samples)
    with server(command, args.port, args.out / f"{mode}-exercise.log"):
        invalid, cancelled = exercise_requests(
            args.port, upload, audio, mode, reference, args.out / f"{mode}-exercise.log")
    concurrent = {}
    for count in (1, 2, 4, 8):
        with server(command, args.port, args.out / f"{mode}-concurrency-{count}.log"):
            check(request(args.port, upload), mode, reference)
            burst(args.port, upload, count, mode, reference)
            concurrent[count] = [burst(args.port, upload, count, mode, reference) for _ in range(3)]
    return {"command": command, "load_s": load, "cold_cache": cache_evidence,
            "single": single, "concurrent": concurrent, "peak_resident_bytes": resident_peak,
            "peak_device_memory_bytes": device_increment, "idle_device_memory_bytes": device_idle,
            "memory_workload": {"audio_s": 10, "warmups": 1, "request_wall_s": request_times},
            "device_memory": {"idle_observations_bytes": idle_observations, "idle_samples_bytes": idle_samples,
                              "work_samples_bytes": work_samples, "sample_time_s": sample_times,
                              "raw_peak_bytes": device_peak, "sample_interval_s": MEMORY_SAMPLE_S if used else None},
            "text": reference[0], "segments": reference[1], "invalid_status": invalid,
            "cancellation_log": cancelled}


def result(run, params, **metrics):
    return {"engine": "gufo", "run": run, "params": params, "status": "measured",
            "metrics": {name: {"value": value, **({"status": "unsupported"} if value is None else {})}
                        for name, value in metrics.items()}}


def suite(tag, title, axes, metrics, results, **fixed):
    return {"id": tag, "title": title, "axes": axes, "metrics": metrics, "fixed": fixed, "results": results}


def registry(args, raw, audio):
    cpu = re.search(r"^model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text(), re.M)[1]
    if "AI MAX+ 395" not in cpu.upper():
        raise ValueError(f"this benchmark configuration requires the measured Strix Halo host: {cpu}")
    runs, singles, bursts, loads, memory = {}, [], [], [], []
    for mode, measured in raw.items():
        device = MODES[mode][0]
        runs[mode] = {"engine": "gufo", "version": args.gufo_revision, "date": date.today().isoformat(), "host": HOST,
                      "command": ["gufo", "serve", "asr", "--model", MODEL, "--no-download", "--whisper-timestamps"] +
                      (["--whisper-hip"] if mode == "gpu" else ["--whisper-cpu-decoder", "--whisper-encoder-attention", "cascade"]),
                      "extension": {"name": "whisper_turbo", "version": "0.1.0", "revision": args.extension_revision},
                      "notes": [f"Installed SDK module. 10 s Gufo clear English fixture; SHA-256 {hashlib.sha256(audio).hexdigest()}.",
                                "Five warm single requests; each concurrency level uses a fresh server, one discarded warm-up burst, then three measured bursts.",
                                "Three starts after targeted Linux model-file page-cache eviction, verified with mincore; load ends at HTTP readiness and is validated by a subsequent reference transcription.",
                                "Peak host RSS is the server high-water mark. The memory server runs startup, one warmup and three sequential 10 s fixture requests.",
                                "HIP device memory is peak device-global usage minus the stable prelaunch idle baseline, sampled every 25 ms including startup; it includes changes from other GPU processes and can miss shorter peaks. NPU device memory is unsupported."]}
        if mode == "gpu":
            runs[mode]["notes"].append(
                f"HIP idle device-global baseline: {measured['idle_device_memory_bytes']} bytes; "
                f"observed device-global peak: {measured['device_memory']['raw_peak_bytes']} bytes. "
                "The baseline is the median of the first five consecutive 25 ms samples "
                "spanning no more than 1 MiB. Fine sampling captures peaks during short ASR requests.")
        median = statistics.median(seconds for seconds, _ in measured["single"])
        timings = [dict((key, float(value) / 1000) for key, value in re.findall(r"(\w+);dur=([\d.]+)", header))
                   for _, header in measured["single"]]
        singles.append(result(mode, {"audio_s": 10, "device": device}, request_median_s=median, rtf=median/10,
                              realtime_speed_x=10/median,
                              audio_encode_s=statistics.median(x["features"] + x["audio_encoder"] for x in timings),
                              text_generation_s=statistics.median(x["text_decoder"] for x in timings)))
        for count, samples in measured["concurrent"].items():
            median = statistics.median(x for latencies, _ in samples for x in latencies)
            aggregate = statistics.median(10 * count / elapsed for _, elapsed in samples)
            bursts.append(result(mode, {"concurrency": count, "device": device}, request_median_s=median,
                                 request_realtime_speed_x=10/median, realtime_speed_x=aggregate))
        loads.append(result(mode, {"model_variant": "default", "device": device},
                            load_ready_s=statistics.median(measured["load_s"])))
        memory.append(result(mode, {"workload": "10 s clip", "device": device},
                             peak_resident_bytes=measured["peak_resident_bytes"],
                             peak_device_memory_bytes=measured["peak_device_memory_bytes"]))
    return {"schema": "gufo-benchmarks/2",
            "model": {"id": MODEL, "name": "Whisper large-v3-turbo", "category": "asr", "class": "companion",
                      "summary": "Warm HTTP transcription from the Gufo Whisper Turbo module on Strix Halo.",
                      "format": "OpenAI safetensors", "variants": {"default": {"label": "OpenAI Whisper Turbo"}}},
            "hosts": {HOST: {"gpuArchitecture": "gfx1151", "gpuName": "AMD Radeon 8060S Graphics", "cpuModel": cpu,
                             "kernelRelease": platform.release(), "osName": "Linux", "platform": "Strix Halo"}},
            "engines": {"gufo": {"name": "Gufo", "role": "subject"}}, "runs": runs,
            "suites": [suite("single-request", "Single request", ["audio_s", "device"],
                             ["request_median_s", "rtf", "realtime_speed_x", "audio_encode_s", "text_generation_s"],
                             singles, concurrency=1),
                       suite("multi-request", "Concurrent requests", ["concurrency", "device"],
                             ["request_median_s", "request_realtime_speed_x", "realtime_speed_x"], bursts, audio_s=10),
                       suite("loading", "Cold model loading to HTTP readiness", ["model_variant", "device"],
                             ["load_ready_s"], loads),
                       suite("memory", "Peak memory", ["workload", "device"],
                             ["peak_resident_bytes", "peak_device_memory_bytes"], memory)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gufo", "model", "audio", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18988)
    parser.add_argument("--cascade", type=Path)
    parser.add_argument("--smoke", choices=("both", *MODES),
                        help="run HTTP checks without collecting performance measurements")
    parser.add_argument("--gufo-revision")
    parser.add_argument("--extension-revision")
    args = parser.parse_args()
    if args.smoke != "gpu" and args.cascade is None:
        parser.error("--cascade is required when testing NPU")
    if not args.smoke and not all(ref and re.fullmatch(r"[a-f0-9]{40}", ref)
                                  for ref in (args.gufo_revision, args.extension_revision)):
        parser.error("benchmarks require both revisions as full Git SHAs")
    audio = args.audio.read_bytes()
    if hashlib.sha256(audio).hexdigest() != "41ff28fbea935f45dae8a760100609bf39a64dccbedc742edb4f0711d516ef5a":
        parser.error("expected Gufo's 10-second clear-english-voice.wav fixture")
    diagnostics = json.loads(subprocess.check_output(
        [args.gufo, "diagnose", "--section", "extensions", "--json"], text=True))
    extensions = diagnostics["builtExtensions"]
    if not any(e["name"] == "whisper_turbo" and (args.smoke or e["version"] == "0.1.0")
               and e["source"].startswith("module:") for e in extensions):
        parser.error("expected an installed Whisper Turbo module, not a built-in provider")
    args.out.mkdir()
    if args.smoke:
        modes = MODES if args.smoke == "both" else (args.smoke,)
        references = [smoke(args, mode, audio) for mode in modes]
        if args.smoke == "both" and references[0] != references[1]:
            raise ValueError("HIP and NPU + CPU disagree on fixture text or segments")
        return
    raw = {}
    for mode in MODES:
        raw[mode] = measure(args, mode, audio)
        (args.out / f"{mode}-raw.json").write_text(json.dumps(raw[mode], indent=2) + "\n")
        print(mode, raw[mode]["cancellation_log"], flush=True)
    if (raw["gpu"]["text"], raw["gpu"]["segments"]) != (raw["npu"]["text"], raw["npu"]["segments"]):
        raise ValueError("the two release backends disagree on the English fixture")
    (args.out / "benchmarks.json").write_text(json.dumps(registry(args, raw, audio), indent=2) + "\n")


if __name__ == "__main__":
    main()
