<div align="center">

# Whisper Turbo for Gufo

**Transcribe audio on AMD Strix Halo with NPU + CPU or HIP**

Run OpenAI Whisper large-v3-turbo, large-v2, or large-v3 with the Gufo CLI or its OpenAI-compatible transcription endpoint. The full large-v2 and large-v3 models run on HIP only.

</div>

## Results

Whisper large-v3-turbo on Ryzen AI MAX+ 395 (Strix Halo, `gfx1151`), Linux, Gufo v0.45.0. The whisper.cpp reference is v1.8.4 Vulkan Q8_0. All comparisons use the same recordings.

**Warm HTTP, 11-second JFK clip:** 20 requests per backend after three warmups, one at a time. Client wall time includes upload and audio decoding but excludes model loading.

| Backend | Median per clip | P95 |
| --- | ---: | ---: |
| Gufo NPU + CPU | 601.6 ms | 605.7 ms |
| Gufo HIP | 209.0 ms | 213.8 ms |
| whisper.cpp Vulkan Q8_0 | 408.7 ms | 411.1 ms |
| FastFlowLM 1.0.16 | 1,169.1 ms | 1,173.1 ms |

**FLEURS accuracy:** All three backends transcribed the same 2,317 recordings, one per sentence, across seven full test splits. Lower error rates are better.

| Language | Sentences | Metric | Gufo NPU + CPU | Gufo HIP | Vulkan Q8_0 |
| --- | ---: | --- | ---: | ---: | ---: |
| English | 350 | WER | 6.74% | 6.79% | 7.51% |
| Mandarin | 349 | CER | 7.90% | 7.86% | 8.06% |
| German | 347 | WER | 6.87% | 6.83% | 12.88% |
| French | 332 | WER | 8.08% | 8.10% | 10.87% |
| Latin American Spanish | 348 | WER | 4.70% | 4.72% | 8.29% |
| Japanese | 321 | CER | 6.73% | 6.77% | 6.77% |
| Korean | 270 | CER | 3.06% | 3.03% | 3.41% |

See the [full benchmark table](docs/BENCHMARKS.md#accuracy-fleurs) for both error rates, transcript agreement, and median HTTP time per sentence. French character error rate slightly favors Vulkan Q8_0 even though French word error rate favors Gufo.

## Install

This is an out-of-tree community extension, not a Gufo registry listing. Build it into **Gufo v0.45.0** (extension API `0.3.138`) using the [official extension guide](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/extensions.md#compiling-an-extension-in) and [Gufo build dependencies](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/install/source.md).

From the Gufo checkout, set `WHISPER_EXTENSION_DIR` to the absolute path of this extension checkout and run:

```sh
cmake -S . -B build/whisper -DCMAKE_BUILD_TYPE=Release \
  -DGUFO_EXTENSION_DIRS="${WHISPER_EXTENSION_DIR:?}" -DGUFO_EXTENSIONS=whisper_turbo \
  -DENGINE_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build/whisper --target gufo --parallel
```

A HIP-enabled build can run either backend. Set `ENGINE_ENABLE_HIP=OFF` if you only need NPU + CPU.

With the matching [Gufo v0.45.0 extension SDK](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/extensions.md#what-a-module-build-needs), you can also install the module from a local checkout:

```sh
gufo extension install "${WHISPER_EXTENSION_DIR:?}"
```

Select `--whisper-hip` or the cascade NPU + CPU recipe below. The module does not support the source build's legacy AMD attention option. The cascade still needs the matching Gufo NPU runtime and designs.

## Quickstart

Download the six files in [models.lock.json](models.lock.json) from the [pinned OpenAI checkpoint](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9). Set `WHISPER_MODEL_DIR` to their directory and `AUDIO_FILE` to a local audio file.

**HIP (no NPU device required):**

```sh
build/whisper/gufo transcribe "${AUDIO_FILE:?}" --model "${WHISPER_MODEL_DIR:?}" \
  --whisper-hip --whisper-timestamps --format json
```

For the full `whisper-large-v2` or `whisper-large-v3`, download the six files listed in [models.lock.json](models.lock.json) from the [pinned large-v2 checkpoint](https://huggingface.co/openai/whisper-large-v2/tree/ae4642769ce2ad8fc292556ccea8e901f1530655) (6.2 GB) or the [pinned large-v3 checkpoint](https://huggingface.co/openai/whisper-large-v3/tree/06f233fe06e710322aca913c1bc4249a0d71fce1) (3.1 GB). Point `WHISPER_MODEL_DIR` there and run the same HIP command. Both full models require `--whisper-hip` and do not use NPU designs.

**NPU + CPU, large-v3-turbo only (leaves the iGPU available):** Set `WHISPER_CASCADE_DIR` to the directory built below.

```sh
build/whisper/gufo transcribe "${AUDIO_FILE:?}" --model "${WHISPER_MODEL_DIR:?}" \
  --whisper-cpu-decoder --whisper-encoder-attention cascade \
  --whisper-npu-designs "${WHISPER_CASCADE_DIR:?}" --whisper-timestamps --format json
```

Use the same model and backend options with `gufo serve asr` for `/v1/audio/transcriptions`. Select a backend explicitly: passing only `--model` does not select either recipe above.

## Optional speculative decoding

For a full Whisper model on HIP, choose a draft checkpoint that matches your target:

- **English with large-v2:** [distil-large-v2](https://huggingface.co/distil-whisper/distil-large-v2/tree/d40498c230e09709e98baad30dc0a6de44c67400) (1.5 GB).
- **English with large-v3:** [distil-large-v3](https://huggingface.co/distil-whisper/distil-large-v3/tree/8d451f7dd78e428d06b6b2f4ee2b2b43f24932f5) (1.5 GB).
- **Mandarin or Japanese with large-v2:** [multilingual whisper-base](https://huggingface.co/openai/whisper-base/tree/e37978b90ca9030d5170a5c07aadb050351a65bb) (290 MB). Supports text-only clips up to 30 seconds. Do not use `whisper-base.en`.

Set `WHISPER_DRAFT_DIR` to a directory containing `config.json`, `model.safetensors`, `vocab.json`, `merges.txt`, and `added_tokens.json` from that checkpoint. Keep `WHISPER_MODEL_DIR` pointed at the corresponding full model. For example, run English transcription with large-v3 and distil-large-v3:

```sh
build/whisper/gufo transcribe "${AUDIO_FILE:?}" --model "${WHISPER_MODEL_DIR:?}" \
  --whisper-hip --whisper-draft-model "${WHISPER_DRAFT_DIR:?}" \
  --whisper-speculative-tokens 4 --language en --whisper-timestamps --format json
```

Omit `--whisper-draft-model` to use the target alone. Set `--whisper-speculative-tokens` to `2` or `4` to choose the verification batch width; the default is `4`. Distil supports both text-only and timestamped transcription. Gufo uses the target alone when the selected or detected language does not match the draft. With Base, timestamps or a clip requiring multiple windows also use the target alone. The same draft flags work with `gufo serve asr`. See the [large-v2 HIP measurements](docs/BENCHMARKS.md#speed-large-v2-speculative-decoding-on-hip) and the [notes on Mandarin and Taigi](docs/speculative-decoding-zh-taigi.md).

## Build the NPU design

Use [MLIR-AIR `4dbd31a`](https://github.com/Xilinx/mlir-air/tree/4dbd31a) and its matching Python wheel, MLIR-AIE `1.5.1.dev94+g8433b9a`, and Peano `23.0.0.2026122801+124df958`. Activate that Python environment, put `xclbinutil` on `PATH`, and set `MLIR_AIE_INSTALL_DIR` and `PEANO_INSTALL_DIR` to the two toolchain directories. From the extension checkout, run:

```sh
sh bench/build_release_cascade.sh "${MLIR_AIR_SOURCE:?}" "${WHISPER_CASCADE_DIR:?}"
```

The script builds `cascade.xclbin` and `cascade.insts` locally for the full 1,500-position encoder window. Gufo checks the padding mask at startup. NPU + CPU requires Gufo's BFP designs, working XRT and `amdxdna`, and a CPU with AVX-512 VNNI and VL. HIP requires a compatible ROCm build with hipBLASLt and does not need the cascade files. Neither path uses FastFlowLM libraries or precompiled FastFlowLM kernels.

## Tests

CPU regressions run on pull requests without model weights, ROCm, or an NPU. To run them locally, use a C++23 compiler, Python 3, Rust 1.89 or newer, and a separate Gufo v0.45.0 source checkout:

```sh
sh tests/run_cpu.sh /path/to/gufo-source
```

On Strix Halo, check the installed SDK module with both backends. Use `clear-english-voice.wav` from `tests/functional/fixtures/audio/` in the Gufo checkout, local model files, and the cascade built above:

```sh
python3 bench/registry_asr.py --smoke both \
  --gufo /path/to/gufo --model /path/to/whisper-large-v3-turbo \
  --audio /path/to/clear-english-voice.wav --cascade "${WHISPER_CASCADE_DIR:?}" \
  --out /path/to/new-smoke-output
```

Use `--smoke gpu` for HIP alone (no `--cascade` needed) or `--smoke npu` for NPU + CPU alone. The smoke test checks backend provenance, transcript and segment bounds, concurrent requests, silence, malformed audio, and recovery after cancellation. It writes server logs, not benchmark results.

## Support

The candidate uses full encoder windows. The supported recipes do not use the newer attention experiment, short-window mode, or hybrid HIP decoding. See [release validation and remaining checks](docs/release-validation.md).

## License

The extension source is [MIT-licensed](LICENSE). Existing third-party notices remain in the source files. The [model weights](https://huggingface.co/openai/whisper-large-v3-turbo), Gufo and the MLIR tooling retain their own licenses.
