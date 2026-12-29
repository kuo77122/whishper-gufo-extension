<div align="center">

# Whisper Turbo for Gufo

**Transcribe audio on AMD Strix Halo with NPU + CPU or HIP**

Run OpenAI Whisper large-v3-turbo with the Gufo CLI or its OpenAI-compatible transcription endpoint.

</div>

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

## Hardware and results

Tested on Linux x86-64 with AMD Ryzen AI MAX+ 395 (Strix Halo, `gfx1151`). Warm HTTP requests for the same 11-second JFK clip, with native timestamps and no model loading in the timed interval:

| Backend | P50 | P95 |
| --- | ---: | ---: |
| NPU + CPU | 605.6 ms | 610.7 ms |
| HIP | 207.7 ms | 208.6 ms |

The candidate uses the known-good full-window backends. It does not include the newer attention experiment, short-window mode, or hybrid HIP decoding in its supported recipes. JFK agreement is not a general accuracy guarantee. See [release validation and remaining checks](docs/release-validation.md).

## License

The model weights have their [own license](https://huggingface.co/openai/whisper-large-v3-turbo). Gufo and the MLIR tooling retain their upstream licenses. This repository has not yet declared a redistribution license for the extension source.
