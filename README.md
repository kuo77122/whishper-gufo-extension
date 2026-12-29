<div align="center">

# Whisper Turbo for Gufo

**Transcribe audio on AMD Strix Halo with NPU + CPU or HIP**

Run OpenAI Whisper large-v3-turbo with the Gufo CLI or its OpenAI-compatible transcription endpoint.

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

**FLEURS accuracy:** One recording per sentence. Here is the first completed locale from the all-language run. Transcript agreement compares each Gufo output with Q8_0 after character normalization.

| Language | Sentences | NPU + CPU CER | HIP CER | Vulkan Q8_0 CER | Agreement with Q8_0 (NPU / HIP) | Median per sentence (NPU / HIP / Q8_0) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Afrikaans | 233 | 14.87% | 14.89% | 15.41% | 93 / 93 | 656 / 235 / 437 ms |

The [102-locale report](docs/BENCHMARKS.md#run-all-102-fleurs-locales) shows the same comparison plus WER, and marks unfinished locales as pending. See [earlier results](docs/BENCHMARKS.md#accuracy-fleurs) for the completed English, Mandarin, and Japanese comparison. The timer measures HTTP wall time. These runs did not collect CPU time per sentence.

## Install

This is an out-of-tree community extension, not a Gufo registry listing. Build it into **Gufo v0.45.0** (extension API `0.3.138`) using the [official extension guide](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/extensions.md#compiling-an-extension-in) and [Gufo build dependencies](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/install/source.md).

From the Gufo checkout, set `WHISPER_EXTENSION_DIR` to the absolute path of this extension checkout and run:

```sh
cmake -S . -B build/whisper -DCMAKE_BUILD_TYPE=Release \
  -DGUFO_EXTENSION_DIRS="${WHISPER_EXTENSION_DIR:?}" -DGUFO_EXTENSIONS=whisper_turbo \
  -DENGINE_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build/whisper --target gufo --parallel
```

A HIP-enabled build can run either backend. Set `ENGINE_ENABLE_HIP=OFF` if you only need NPU + CPU. Native module installation via `gufo extension install` is not a verified distribution route for this candidate.

## Quickstart

Download the six files in [models.lock.json](models.lock.json) from the [pinned OpenAI checkpoint](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9). Set `WHISPER_MODEL_DIR` to their directory and `AUDIO_FILE` to a local audio file.

**HIP (no NPU device required):**

```sh
build/whisper/gufo transcribe "${AUDIO_FILE:?}" --model "${WHISPER_MODEL_DIR:?}" \
  --whisper-hip --whisper-timestamps --format json
```

**NPU + CPU (leaves the iGPU available):** Set `WHISPER_CASCADE_DIR` to the directory built below.

```sh
build/whisper/gufo transcribe "${AUDIO_FILE:?}" --model "${WHISPER_MODEL_DIR:?}" \
  --whisper-cpu-decoder --whisper-encoder-attention cascade \
  --whisper-npu-designs "${WHISPER_CASCADE_DIR:?}" --whisper-timestamps --format json
```

Use the same model and backend options with `gufo serve asr` for `/v1/audio/transcriptions`. Select a backend explicitly: passing only `--model` does not select either recipe above.

## Build the NPU design

Use [MLIR-AIR `4dbd31a`](https://github.com/Xilinx/mlir-air/tree/4dbd31a) and its matching Python wheel, MLIR-AIE `1.5.1.dev94+g8433b9a`, and Peano `23.0.0.2026122801+124df958`. Activate that Python environment, put `xclbinutil` on `PATH`, and set `MLIR_AIE_INSTALL_DIR` and `PEANO_INSTALL_DIR` to the two toolchain directories. From the extension checkout, run:

```sh
sh bench/build_release_cascade.sh "${MLIR_AIR_SOURCE:?}" "${WHISPER_CASCADE_DIR:?}"
```

The script builds `cascade.xclbin` and `cascade.insts` locally for the full 1,500-position encoder window. Gufo checks the padding mask at startup. NPU + CPU requires Gufo's BFP designs, working XRT and `amdxdna`, and a CPU with AVX-512 VNNI and VL. HIP requires a compatible ROCm build with hipBLASLt and does not need the cascade files. Neither path uses FastFlowLM libraries or precompiled FastFlowLM kernels.

## Support

The candidate uses full encoder windows. The supported recipes do not use the newer attention experiment, short-window mode, or hybrid HIP decoding. See [release validation and remaining checks](docs/release-validation.md).

## License

The extension source is [MIT-licensed](LICENSE). Existing third-party notices remain in the source files. The [model weights](https://huggingface.co/openai/whisper-large-v3-turbo), Gufo and the MLIR tooling retain their own licenses.
