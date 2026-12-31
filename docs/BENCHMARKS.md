# Whisper Turbo 0.1.0 benchmarks

## Accuracy: FLEURS

These are historical results from the pre-review evaluation. The release candidate did not change the production inference algorithms, model weights, or decoding settings; this remediation did not rerun FLEURS.

Evaluate the complete test split for each listed locale, using the first recording per sentence ID as in the Cohere Transcribe Gufo extension. The [pinned FLEURS revision](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) supplies both the audio and the human reference text. All three backends receive the known language and return `verbose_json` with timestamps, using full 1,500-position encoder windows. The evaluator checks encoder and decoder provenance on each Gufo request and checks the reported language on each whisper.cpp request.

Scores pool edit counts and reference units across a locale. The scorer lowercases NFC text and ignores punctuation, whitespace for CER, and parenthesized asides. These are monolingual read-speech tests, not a code-switching or timestamp accuracy benchmark. The whisper.cpp accuracy reference is Vulkan Q8_0. FastFlowLM was not evaluated on these splits.

| Language | Sentences | NPU + CPU WER / CER | HIP WER / CER | Vulkan Q8_0 WER / CER | Agreement with Q8_0 (NPU / HIP) | HTTP P50 (NPU / HIP / Q8_0) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English (`en_us`) | 350 | 6.74% / 3.84% | 6.79% / 3.87% | 7.51% / 3.88% | 320 / 320 | 602 ms / 208 ms / 407 ms |
| Mandarin (`cmn_hans_cn`) | 349 | 87.55% / 7.90% | 87.85% / 7.86% | 68.00% / 8.06% | 295 / 291 | 653 ms / 238 ms / 436 ms |
| German (`de_de`) | 347 | 6.87% / 3.43% | 6.83% / 3.43% | 12.88% / 3.95% | 291 / 291 | 656 ms / 237 ms / 430 ms |
| French (`fr_fr`) | 332 | 8.08% / 3.93% | 8.10% / 3.97% | 10.87% / 3.79% | 266 / 268 | 650 ms / 234 ms / 429 ms |
| Latin American Spanish (`es_419`) | 348 | 4.70% / 2.62% | 4.72% / 2.62% | 8.29% / 2.66% | 323 / 325 | 648 ms / 235 ms / 429 ms |
| Japanese (`ja_jp`) | 321 | 80.75% / 6.73% | 81.13% / 6.77% | 78.30% / 6.77% | 266 / 262 | 667 ms / 245 ms / 444 ms |
| Korean (`ko_kr`) | 270 | 13.47% / 3.06% | 13.55% / 3.03% | 15.69% / 3.41% | 239 / 240 | 649 ms / 239 ms / 434 ms |

All three configurations completed the same 2,317 recordings. CER in this table preserves combining marks. Agreement counts transcripts that match Q8_0 after CER normalization. The latency column gives client HTTP wall time, not process CPU time; use the separate controlled speed runs below for latency comparisons. English, Mandarin, and Japanese results reuse the earlier full-split checkpoints.

After simplified-script normalization, Mandarin CER was 7.843% (NPU + CPU), 7.803% (HIP), and 8.011% (Vulkan Q8_0). Prefer CER over whitespace-delimited WER for Mandarin, Japanese, and Korean. French WER favors both Gufo backends, while French CER favors Vulkan Q8_0. These results do not establish accuracy on every recording or untested language.

### Reproduce the accuracy measurements

Start `gufo serve asr` with the options in the [README](../README.md), or start the Vulkan `whisper-server` with `--threads 8` and the pinned Q8_0 model below. Leave the default `/inference` route enabled for whisper.cpp. Set `FLEURS_DIR` to the directory with a `test.tsv` and extracted `test/` WAVs per locale. Set `ASR_URL` to the server base URL, `BENCH_OUT` to an existing output directory, and `BACKEND` to `hip`, `npu`, or `vulkan`. Use separate output directories for Q8_0 and Q5_0.

```sh
case "$BACKEND" in
  hip) set -- --encoder-backend hip-bf16-gemm+flash64 \
      --decoder-backend hip-bf16-prefill+w8a32-decode ;;
  npu) set -- --encoder-backend gufo-bfpgemm+cascade-attention \
      --decoder-backend gufo-bfpgemm-prefill+cpu-vnni-decode ;;
  vulkan) set -- --whisper-cpp ;;
  *) exit 2 ;;
esac
for locale in en_us cmn_hans_cn de_de fr_fr es_419 ja_jp ko_kr; do
  corpus="$FLEURS_DIR/$locale"
  predictions="$BENCH_OUT/$BACKEND-$locale.json"
  python3 bench/fleurs.py run --locale "$locale" --tsv "$corpus/test.tsv" \
    --audio "$corpus/test" --out "$predictions" --url "$ASR_URL" \
    --warmup 3 "$@"
  python3 bench/fleurs.py score --locale "$locale" --tsv "$corpus/test.tsv" \
    --predictions "$predictions"
done
```

To reproduce the simplified-script Mandarin score, use an evaluation Python environment with `opencc-python-reimplemented==0.1.7`. Save this script as `t2s.py` and append `--converter python3 /path/to/t2s.py` to the Mandarin `score` command:

```python
import sys
from opencc import OpenCC

sys.stdout.write(OpenCC("t2s").convert(sys.stdin.read()))
```

A converter reads one sentence per line from stdin and returns one sentence per line, in the same order. It is not an inference dependency.

### Run all 102 FLEURS locales

Start all three servers as above and pass their base URLs in NPU + CPU, HIP, and Vulkan Q8_0 order:

```sh
python3 bench/fleurs_all.py --out "$BENCH_OUT" "$NPU_URL" "$HIP_URL" "$VULKAN_Q8_URL"
```

The runner downloads one locale at a time and keeps its sentence list, transcripts, and scores. Rerun the same command with the same builds, weights, and output directory to resume. For a smoke test, use a separate output directory and pass `--limit 1 --locale fr_fr --locale ceb_ph`.

Render the comparison while the run is in progress or after completion:

```sh
python3 bench/fleurs_results.py "$BENCH_OUT" > fleurs-results.md
```

The report lists all 102 locales. Finished rows show sentence counts, CER/WER, agreement against Q8_0 after CER normalization, and median HTTP time per sentence. Pending rows do not carry partial scores. The timer measures client wall time, not process CPU time. Use the separate warm HTTP table for controlled speed comparisons.

The 83 locales with a shared Whisper language token run with the language specified. The remaining 19 use auto-detection on all three backends and are reported separately; transcription on those clips does not establish native language support. The campaign reports WER and CER with combining marks preserved. It screens each fixed-language locale for a degradation greater than **0.5 percentage points** against Q8_0, using CER where whitespace is not a useful word boundary and WER elsewhere. A flag calls for inspecting the transcripts; it is not a significance test. The narrower published table above retains its original scoring rules, including the separate script-normalized Mandarin result.

## Installed module: registry benchmarks

[benchmarks.json](benchmarks.json) records the SDK-installed module measured at extension revision `f2da6662dd5ec64b6003fd681ab0abb3c6af75b5` with Gufo v0.45.0 (`3b440f2445c2901626220821dc0f0ebb7b6a52c1`). The input was Gufo's `clear-english-voice.wav` (10 seconds). Both backends used model-native timestamps and the full 1,500-position encoder. Request totals include upload and audio decoding. The single-request median uses five warm requests; every concurrency point starts a fresh server and uses one discarded warmup burst followed by three measured bursts.

| Measurement | NPU + CPU | HIP |
| --- | ---: | ---: |
| Warm single request, P50 | 600.4 ms | 204.9 ms |
| Cold model loading to `/ready`, P50 | 2.308 s | 2.764 s |
| Peak server RSS | 2,050.5 MiB | 566.2 MiB |
| Incremental device peak | N/A | 2.242 GiB |

| Requests per burst | NPU + CPU P50 / aggregate × realtime | HIP P50 / aggregate × realtime |
| ---: | ---: | ---: |
| 1 | 597.0 ms / 16.74× | 205.0 ms / 48.69× |
| 2 | 896.6 ms / 16.72× | 307.3 ms / 48.83× |
| 4 | 1,499.0 ms / 16.69× | 512.9 ms / 48.77× |
| 8 | 2,700.6 ms / 16.67× | 922.7 ms / 48.77× |

Concurrency P50 is the median client time per request. Model execution is serialized, so additional requests mostly add queueing time. The benchmark ran in Performance mode with no other resident inference model; temperature was logged across the run rather than holding each point at a fixed idle temperature. Time to first streamed text was not measured.

**Cold loading.** Before each of three launches per backend, the runner checked that no process in the benchmark environment held the six locked model files, then used `POSIX_FADV_DONTNEED` and required `mincore` to report zero resident pages for each file. Timing starts after eviction and stops at the first HTTP `/ready` success. A verified transcription after readiness confirms the server was usable; it isn't timed. The earlier 1.96 s (NPU + CPU) and 2.10 s (HIP) observations retained the OS page cache, so they are not comparable cold-load results. Runtime libraries, module files and accelerator designs were not evicted.

**Memory.** On HIP, `hipMemGetInfo` reported 5,373,067,264 bytes used before launch and a peak of 7,780,904,960 bytes, for a difference of 2,407,837,696 bytes. The baseline is the median of the first five consecutive samples spanning at most 1 MiB. The runner samples every 25 ms from launch through one warmup and three sequential fixture requests to capture short-lived peaks. This is incremental *device-global* memory under the test conditions, not isolated process allocation. Do not add it to server RSS on unified memory. No comparable NPU device-memory counter was available.

Use `python3 bench/registry_asr.py --help` for reproduction options. Pass a directory of the six locked model files you own, with no other processes using them and process mappings visible in the benchmark environment. The runner aborts rather than reporting a warm load if cache eviction can't be verified. Point `--gufo` at the installed-module launcher and pass the exact Gufo and measured extension revisions. Transcripts, memory samples, cache evidence, and server logs stay local; only `benchmarks.json` is published.

### NPU + CPU: system memory diagnostics

This separate test estimates how much system memory headroom transcription uses. It does not fill the registry's NPU device-memory field, which remains unsupported because the NPU counters are not comparable to HIP's device-global counter.

On the same Strix Halo host and measured SDK module revision, we primed the model-file page cache, then launched five fresh NPU + CPU servers in sequence. Each server processed five sequential requests using the same 10-second fixture. No other inference model was resident during the test. We sampled host and server counters every 50 ms from two seconds before launch until two seconds after shutdown.

| Metric | Median of five per-run peaks | Range |
| --- | ---: | ---: |
| System `MemAvailable` drop during transcription | 1.72 GiB | 1.42–1.85 GiB |
| XDNA2 DRM client buffer allocations | 1.45 GiB | Same in all runs |
| Gufo process RSS high-water mark | 2.003 GiB | 2.002–2.004 GiB |

- **System headroom:** For each run, subtract the lowest `/proc/meminfo` `MemAvailable` seen during the five requests from the median of the two-second prelaunch baseline. This is an estimate of the whole system's change in available RAM, not an isolated process measurement.
- **XDNA2 buffers:** At each sample, sum `drm-total-memory` from the server's `amdxdna` entries in `/proc/<pid>/fdinfo/`, counting each `drm-client-id` once per device. The peak was 1,552,031,744 bytes across two clients in every run; the driver reported no shared buffers at the peak.
- **Server RSS:** Use `VmHWM` from `/proc/<pid>/status`, the high-water mark over the server's lifetime.

DRM buffer allocations stayed constant while system headroom varied. These counters can overlap on unified memory; do not add them. The test does not establish cold-cache memory requirements or headroom with an LLM running concurrently.

## Speed: warm HTTP transcription

These are historical comparisons, separate from the installed-module registry refresh. The host is an AMD Ryzen AI MAX+ 395 with Radeon 8060S (`gfx1151`), on Linux `7.3.11-300.fc45.x86_64`, in the platform's performance mode. Requests were sent one at a time over loopback, in separate server runs. Timing starts at the client and includes upload, inference and response download, but excludes model loading. All paths use Whisper large-v3-turbo, English and timestamped `verbose_json`; weight formats and decoding implementations differ. The ratios compare complete application paths, not isolated devices or matched-precision kernels.

- **Gufo v0.45.0:** Original OpenAI checkpoint from [models.lock.json](../models.lock.json), native timestamps, full encoder windows. NPU + CPU uses BFP GEMMs and a VNNI decoder; HIP uses BF16 GEMMs and its W8A32 decode path.
- **whisper.cpp v1.8.4:** Lemonade's Linux Vulkan build, RADV on Radeon 8060S, eight host threads, temperature 0 with retries disabled. The server logged `Vulkan0`. The primary reference is [Turbo Q8_0](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-large-v3-turbo-q8_0.bin) (`sha256:317eb69c11673c9de1e1f0d459b253999804ec71ac4c23c17ecf5fbe24e259a1`). The earlier Q5_0 run (`sha256:394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2`) provides secondary context. Q8_0 is closer to Gufo's W8A32 decoder in weight width, but it is not a precision-matched test: Gufo HIP still uses BF16 GEMMs, and the NPU + CPU path uses BFP GEMMs and VNNI decoding.
- **FastFlowLM v1.0.16:** Standalone `flm serve --asr whisper-v3:turbo`, Q4NX on XDNA2, default FastFlowLM power and decode settings, no companion LLM. The server started after the Gufo benchmark released the shared NPU lock.

| English audio | Gufo NPU + CPU P50 / P95 | Gufo HIP P50 / P95 | Vulkan Q8_0 P50 / P95 | Vulkan Q5_0 P50 / P95 | FastFlowLM P50 / P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6.40 s | 599.0 / 600.9 ms | 207.4 / 212.7 ms | 400.9 / 403.4 ms | 411.9 / 415.7 ms | 1,153.4 / 1,158.3 ms |
| 11.00 s JFK | 601.6 / 605.7 ms | 209.0 / 213.8 ms | 408.7 / 411.1 ms | 419.8 / 422.0 ms | 1,169.1 / 1,173.1 ms |
| 41.86 s | 1,484.3 / 1,487.5 ms | 573.9 / 576.5 ms | 845.2 / 849.3 ms | 840.6 / 845.5 ms | 5,062.4 / 5,074.2 ms |

Each cell is based on 20 timed requests after three warmups. Gufo logged two full windows for the 41.86-second clip. The two Gufo backends produced the same text on all three clips after normalizing whitespace; the timing suite also verified stable text and segments within each engine and clip.

On JFK, **Gufo HIP is 1.96× as fast as Vulkan Q8_0** (200 ms lower P50). **Gufo NPU + CPU is 1.94× as fast as FastFlowLM** (567 ms lower P50), but takes **1.47× as long as Vulkan Q8_0** (193 ms higher P50). Across the three clips, HIP leads Vulkan Q8_0 by 1.47–1.96× and NPU + CPU leads FastFlowLM by 1.93–3.41×. The NPU + CPU path leaves the iGPU available, but these are not concurrent-workload measurements.

### Reproduce the latency measurements

Use the same WAV and only one active benchmark server at a time. Set `BACKEND` to `hip`, `npu`, `vulkan`, or `fastflowlm`, and `ASR_ENDPOINT` to the full transcription URL. Use `/v1/audio/transcriptions` for Gufo and FastFlowLM or `/inference` for `whisper-server`. Use the pinned Q8_0 weights for Vulkan, keep full audio context and timestamps enabled, and start the server with `--threads 8`.

```sh
python3 bench/xdna2_http.py "$BACKEND" "$ASR_ENDPOINT" "$AUDIO_FILE" \
  "$BENCH_OUT/$BACKEND-jfk11.jsonl" --warmup 3 --repeat 20
```

The tool reports the median and nearest-rank P95 and rejects missing or unstable transcript segments. The [JFK fixture](https://github.com/ggml-org/whisper.cpp/blob/v1.8.4/samples/jfk.wav) used here is the 11.00-second WAV with SHA-256 `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`. The other two inputs are local synthetic-English fixtures; they are not bundled.

## Speed: large-v2 speculative decoding on HIP

Gufo v0.45.0 ran the pinned `whisper-large-v2` target and `distil-large-v2` draft on Radeon 8060S (`gfx1151`). The draft shares the target encoder. These are CLI medians from five measured runs after two warmups, including audio decode, encoding, drafting, and verification but excluding model loading. The inputs were Gufo's `clear-english-voice.wav` fixture (10.0 s) and the [second LibriSpeech sample from the draft model card](https://cdn-media.huggingface.co/speech_samples/sample2.flac) (14.2 s, converted to 16 kHz mono PCM).

| Audio | Timestamps | Greedy | SD ×2 | SD ×4 | ×4 speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| Gufo fixture | On | 528.0 ms | 501.3 ms | 496.5 ms | 1.06× |
| LibriSpeech | On | 717.6 ms | 604.8 ms | 523.8 ms | 1.37× |
| Gufo fixture | Off | 462.5 ms | — | 425.1 ms | 1.09× |

The instrumented runs also measured the draft and verifier separately with timestamps. Draft time includes its cross-attention KV prefill and token steps. Target verification time does not include the target's prefill or single-token steps. A draft guess excludes the known first token of a block; unused positions count all computed target positions after the committed prefix.

| Audio | Width | Accepted draft guesses | Unused verification positions | Draft | Target verification |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gufo fixture | 2 | 14 / 23 | 9 / 46 | 39.5 ms | 268.1 ms |
| Gufo fixture | 4 | 22 / 45 | 23 / 60 | 53.4 ms | 248.6 ms |
| LibriSpeech | 2 | 26 / 30 | 4 / 60 | 58.9 ms | 351.3 ms |
| LibriSpeech | 4 | 41 / 47 | 7 / 64 | 61.6 ms | 266.1 ms |

Both widths preserved the greedy transcripts, segment timestamps, and token counts on the tested clips. The probes changed ×4 decoder latency by less than 0.3% compared with the uninstrumented build. Width 4 was faster than width 2 on both timestamped samples, but the gain depended on how often the draft matched the target. Replaying known-correct tokens without running the draft is an upper-bound experiment, not a measurement of speculative decoding.

To compare configurations on another clip, use the [speculative decoding command in the README](../README.md#optional-speculative-decoding) with `--warmup 2 --repeat 5`. Keep `--whisper-timestamps` and the input fixed; omit both speculative options for the greedy baseline.

## Experiment: large-v3-turbo with a multilingual draft on HIP

Keep Turbo on greedy decoding for these clips. Every tested draft configuration increased latency, even though all 16 comparisons preserved the exact greedy token sequence. This was an isolated prototype, not a supported Turbo option.

Gufo v0.45.0 ran the [pinned Turbo target](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9) with the [two-layer multilingual large-v3 draft](https://huggingface.co/wilsonzheng0327/Whisper-large-v3-distil-draft/tree/257104348ea24677cf6338967592a9d6078b383b) on Radeon 8060S. The inputs are four [FLEURS](https://huggingface.co/datasets/google/fleurs) test clips. The figures are CLI medians in ms from five runs after two warmups, with timestamps off and model loading excluded. Shared mode feeds the Turbo encoder output to the draft decoder; independent mode runs the draft's original encoder as well.

| FLEURS clip | Audio | Turbo greedy | Shared ×2 | Shared ×4 | Independent ×2 | Independent ×4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Japanese 1743 | 22.62 s | 333.7 | 407.8 | 491.1 | 525.9 | 498.2 |
| Japanese 1754 | 10.74 s | 219.5 | 244.8 | 270.3 | 391.7 | 382.1 |
| Mandarin 1779 | 15.16 s | 216.9 | 247.9 | 278.7 | 384.9 | 381.3 |
| Mandarin 1843 | 8.64 s | 231.4 | 268.8 | 320.4 | 401.4 | 389.4 |

Shared ×2 was the fastest draft configuration, but still took 12–22% longer than greedy. At ×4, the shared encoder yielded 101 accepted guesses out of 378; the independent encoder improved that to 166 out of 184, but its added cost outweighed the extra matches. The Japanese smoke checks also confirmed automatic language detection and exact greedy fallback with timestamps enabled.

## 0.2.0 candidate: multilingual large-v3 and Breeze on HIP

The two-layer multilingual draft cut warm HTTP latency on all four Mandarin and Japanese clips. Breeze processed the 21.43-second Taigi clip in 617.0 ms (34.7× real time). Use Breeze for Taigi-to-Chinese transcription, not as a speed upgrade over generic `large-v2`.

Gufo v0.45.0 served the 0.2.0 candidate module on Radeon 8060S. Each cell is the median of six timed requests across two sweeps, with one warmup per fixture and server in each sweep. Timing includes loopback HTTP and excludes model loading. The tested paths used text-only decoding except for the timestamped Turbo control (199.9 ms on the 10-second English Gufo fixture).

| FLEURS test clip | Audio | large-v3 greedy | SD ×2 | SD ×4 | ×4 speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Japanese 1743 | 22.62 s | 1,223.0 ms | 926.0 ms | 750.0 ms | 1.63× |
| Japanese 1754 | 10.74 s | 559.4 ms | 466.4 ms | 414.2 ms | 1.35× |
| Mandarin 1779 | 15.16 s | 550.2 ms | 455.5 ms | 414.5 ms | 1.33× |
| Mandarin 1843 | 8.64 s | 625.6 ms | 508.3 ms | 434.1 ms | 1.44× |

| Taigi test clip | Audio | large-v2 | Breeze-ASR-26 |
| --- | ---: | ---: | ---: |
| `test-000000010` | 4.36 s | 249.1 ms | 230.6 ms |
| `test-000000026` | 4.43 s | 314.5 ms | 351.7 ms |
| `test-000000067` | 5.94 s | 324.3 ms | 295.6 ms |
| `test-000000097` | 5.51 s | 315.0 ms | 314.5 ms |
| Four clips concatenated | 21.43 s | 522.2 ms | 617.0 ms |

Both draft widths preserved the exact greedy token sequence in the native checks and returned the same text over HTTP. Breeze used the official index and two shards, reported `nan`, and matched the earlier merged-weight result on the joined sample. The Taigi times compare latency, not recognition accuracy; the models return different text. See the [Taigi fixture details](speculative-decoding-zh-taigi.md) and the [HIP HTTP benchmark runner](../bench/hip_release_asr.py).
