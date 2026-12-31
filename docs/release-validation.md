# Whisper Turbo 0.2.0 release validation

Whisper Turbo 0.2.0 is a source-release candidate for the Gufo SDK. The [0.1.0 registry submission](https://github.com/gufo-org/gufo-extension/pull/163) does not qualify 0.2.0.

## Release scope

- **Source and API:** Gufo v0.45.0, extension API 0.3.138, Linux x86-64 on Strix Halo. `extension.json` declares only this tested API revision range. The extension uses Gufo's public extension headers, including the experimental NPU interface.
- **NPU + CPU:** Gufo BFP, a locally built MLIR-AIR cascade with 1,500 valid encoder positions, and the CPU VNNI decoder. The tested design uses the original rescaling kernel, not the later row-group variant. No FastFlowLM assets.
- **HIP:** `gfx1151`, ROCm and hipBLASLt. The installed module runs without cascade files or an NPU device. Full `large-v2` and `large-v3` support optional English Distil drafts. For Mandarin and Japanese text-only clips, use multilingual Base with `large-v2` or the two-layer multilingual draft with `large-v3`. Neither Turbo nor Breeze supports drafting.
- **Breeze-ASR-26:** Transcribes Taigi speech to Chinese text. It reads the official index and both weight shards directly. It uses fixed windows for long recordings, without native segment timestamps.
- **Artifacts:** The extension includes no model weights, compiled accelerator images or shared libraries. [models.lock.json](../models.lock.json) pins the model revision, filenames, sizes and hashes. The [README](../README.md) pins the cascade toolchain and describes the supported build and CLI recipes.

## 0.2.0 installed-module checks

The CPU regressions, manifest and benchmark-accounting tests passed. The Gufo v0.45.0 SDK installed the 0.2.0 module; hardware smoke checks exercised Turbo on HIP and cascade NPU + CPU. The multilingual `large-v3` draft preserved exact tokens on four FLEURS clips at widths 2 and 4. A Japanese timestamped request used the greedy decoder. Sharded Breeze matched the earlier merged-weight token sequence on the 21.43-second Taigi fixture, ran a longer input across two windows, and rejected both timestamp mode and an incomplete shard set.

## Historical 0.1.0 qualification

The Gufo v0.45.0 SDK built the candidate from a clean snapshot; `gufo diagnose` reported `module:` provenance. Both `gufo transcribe` and `gufo serve asr` produced matching English fixture text and segments with the full 1,500-position encoder and verified execution on the requested backend. The HIP CLI also passed in a container without an NPU device or cascade files.

Both command surfaces reject `--whisper-hip-decoder` and `--whisper-cpu-attention`, which the module no longer advertises. Conflicting backend switches, unsupported attention values, legacy `amd` attention, and missing cascade files fail before transcription. The qualified NPU recipe uses `cascade`; `cpu`, `native`, and the short-window cascade remain experimental.

Both backends passed the installed-module HTTP smoke test. Concurrent requests returned matching text and timestamps; silence returned no speech, malformed input returned HTTP 400, and the request after each failure or disconnect succeeded. The server logged HTTP 499 for the disconnect; this verifies request cancellation, not immediate preemption of a running accelerator kernel.

The [registry benchmark report](BENCHMARKS.md#installed-module-registry-benchmarks) records the cold-load and incremental memory methodology and gives the measured results. FLEURS and the external speed comparisons are historical. The release doesn't claim live transcription, streaming accuracy, timestamp fidelity across languages, or support outside the tested platform.

## Build dependency notes

The extension links `roc::hipblaslt` for HIP builds. Gufo v0.45.0's HIP SDK discovers it with `find_package(hipblaslt)`; the SDK ships no hipBLASLt pkg-config module and the manifest has no HIP-conditional package declaration. The dependency remains explicit in CMake rather than adding a mandatory ROCm dependency to NPU-only installs.

The extension's compiled-in build discovers XRT optionally for the legacy AMD attention adapter. This doesn't remove any XRT requirement from Gufo's own source build. SDK modules don't link the legacy adapter; cascade inference still needs Gufo's NPU runtime and its XRT driver support.

## Registry status

The source is [MIT-licensed](../LICENSE); the model weights have a separate license. Local installation and the registry's source-integrity check are separate from fetching the new candidate by its public Git revision. Public-source verification must run after publication and before registry approval.
