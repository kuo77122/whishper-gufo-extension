# Whisper Turbo 0.1.0 benchmarks

## Accuracy: FLEURS

Evaluate the complete test split for each listed locale, using the first recording per sentence ID as in the Cohere Transcribe Gufo extension. The [pinned FLEURS revision](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) supplies both the audio and the human reference text. Each Gufo server receives the known language and returns `verbose_json` with native timestamps. Both use full 1,500-position encoder windows. The evaluator requires verified encoder and decoder provenance on every scored request.

Scores pool edit counts and reference units across a locale. The scorer lowercases NFC text and ignores punctuation, whitespace for CER, and parenthesized asides. Use English WER and character error rate (CER) for Mandarin and Japanese: splitting on spaces is not a useful word segmenter for the latter two. For Mandarin, also report CER after both sides are mapped to simplified Chinese using OpenCC `t2s`. These are monolingual read-speech tests, not a code-switching or timestamp accuracy benchmark. The reference engines in the speed table were not evaluated on these splits.

| Locale | Clips per backend | Metric | Gufo NPU + CPU | Gufo HIP |
| --- | ---: | --- | ---: | ---: |
| English (`en_us`) | 350 | WER | 6.742% | 6.794% |
| English (`en_us`) | 350 | CER | 3.836% | 3.868% |
| Mandarin (`cmn_hans_cn`) | 349 | CER | 7.899% | 7.859% |
| Mandarin (`cmn_hans_cn`) | 349 | CER after OpenCC `t2s` | 7.843% | 7.803% |
| Japanese (`ja_jp`) | 321 | CER | 6.725% | 6.774% |

Both backends completed all 1,020 clips. No locale's primary score differs by more than 0.06 percentage points between backends. This does not establish equivalence on untested locales or individual clips.

### Reproduce the accuracy measurements

Start the desired `gufo serve asr` backend with the options in the [README](../README.md). Set `FLEURS_DIR` to the directory with a `test.tsv` and extracted `test/` WAVs per locale. Set `ASR_URL` to the server base URL, `BENCH_OUT` to an existing output directory, and `BACKEND` to `hip` or `npu`.

```sh
case "$BACKEND" in
  hip) enc=hip-bf16-gemm+flash64; dec=hip-bf16-prefill+w8a32-decode ;;
  npu) enc=gufo-bfpgemm+cascade-attention; dec=gufo-bfpgemm-prefill+cpu-vnni-decode ;;
  *) exit 2 ;;
esac
for locale in en_us cmn_hans_cn ja_jp; do
  corpus="$FLEURS_DIR/$locale"
  predictions="$BENCH_OUT/$BACKEND-$locale.json"
  python3 bench/fleurs.py run --locale "$locale" --tsv "$corpus/test.tsv" \
    --audio "$corpus/test" --out "$predictions" --url "$ASR_URL" \
    --encoder-backend "$enc" --decoder-backend "$dec" --warmup 3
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

## Speed: warm HTTP transcription

The host is an AMD Ryzen AI MAX+ 395 with Radeon 8060S (`gfx1151`), on Linux `7.3.11-300.fc45.x86_64`, in the platform's performance mode. Requests were sent one at a time over loopback, in separate server runs. Timing starts at the client and includes upload, inference and response download, but excludes model loading. All paths use Whisper large-v3-turbo, English and timestamped `verbose_json`; weight formats and decoding implementations differ. The ratios compare complete application paths, not isolated devices or matched-precision kernels.

- **Gufo v0.45.0:** Original OpenAI checkpoint from [models.lock.json](../models.lock.json), native timestamps, full encoder windows. NPU + CPU uses BFP GEMMs and a VNNI decoder; HIP uses BF16 GEMMs and its W8A32 decode path.
- **whisper.cpp v1.8.4:** Lemonade's Linux Vulkan build, RADV on Radeon 8060S, eight host threads, Q5_0 Turbo (`sha256:394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2`), temperature 0 with retries disabled. The server logged `Vulkan0`.
- **FastFlowLM v1.0.16:** Standalone `flm serve --asr whisper-v3:turbo`, Q4NX on XDNA2, default FastFlowLM power and decode settings, no companion LLM. The server started after the Gufo benchmark released the shared NPU lock.

| English audio | Gufo NPU + CPU P50 / P95 | Gufo HIP P50 / P95 | whisper.cpp Vulkan P50 / P95 | FastFlowLM P50 / P95 |
| --- | ---: | ---: | ---: | ---: |
| 6.40 s | 599.0 / 600.9 ms | 207.4 / 212.7 ms | 411.9 / 415.7 ms | 1,153.4 / 1,158.3 ms |
| 11.00 s JFK | 601.6 / 605.7 ms | 209.0 / 213.8 ms | 419.8 / 422.0 ms | 1,169.1 / 1,173.1 ms |
| 41.86 s | 1,484.3 / 1,487.5 ms | 573.9 / 576.5 ms | 840.6 / 845.5 ms | 5,062.4 / 5,074.2 ms |

Each cell is based on 20 timed requests after three warmups. Gufo logged two full windows for the 41.86-second clip. The two Gufo backends produced the same text on all three clips after normalizing whitespace; the timing suite also verified stable text and segments within each engine and clip.

On JFK, **Gufo HIP is 2.01× as fast as Vulkan** (211 ms lower P50). **Gufo NPU + CPU is 1.94× as fast as FastFlowLM** (567 ms lower P50), but takes **1.43× as long as Vulkan** (182 ms higher P50). Across the three clips, HIP leads Vulkan by 1.46–2.01× and NPU + CPU leads FastFlowLM by 1.93–3.41×. The NPU + CPU path leaves the iGPU available, but these are not concurrent-workload measurements.

### Reproduce the latency measurements

Use the same WAV and only one active benchmark server at a time. Set `BACKEND` to `hip`, `npu`, `vulkan`, or `fastflowlm`, and `ASR_ENDPOINT` to the full transcription URL. Use `/v1/audio/transcriptions` for Gufo and FastFlowLM or `/inference` for `whisper-server`. Keep whisper.cpp's full audio context and timestamps enabled and start the server with `--threads 8`.

```sh
python3 bench/xdna2_http.py "$BACKEND" "$ASR_ENDPOINT" "$AUDIO_FILE" \
  "$BENCH_OUT/$BACKEND-jfk11.jsonl" --warmup 3 --repeat 20
```

The tool reports the median and nearest-rank P95 and rejects missing or unstable transcript segments. The [JFK fixture](https://github.com/ggml-org/whisper.cpp/blob/v1.8.4/samples/jfk.wav) used here is the 11.00-second WAV with SHA-256 `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`. The other two inputs are local synthetic-English fixtures; they are not bundled.
