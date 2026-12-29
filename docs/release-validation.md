# Whisper Turbo 0.1.0 release validation

This candidate follows Gufo's [extension author guide](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/writing-extensions.md) and [distribution policy](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/internal/extension-distribution.md) for an out-of-tree source build. It is not a reviewed registry release. See the [registry review rules](https://github.com/gufo-org/gufo-extension/blob/main/REVIEW.md) before submitting it.

## Release scope

- **Source and API:** Gufo v0.45.0, extension API 0.3.138, Linux x86-64 on Strix Halo. `extension.json` declares only this tested API revision range. The extension uses Gufo's public extension headers, including the experimental NPU interface.
- **NPU + CPU:** Gufo BFP, a locally built MLIR-AIR cascade with 1,500 valid encoder positions, and the CPU VNNI decoder. The tested design uses the original rescaling kernel, not the later row-group variant. No FastFlowLM assets.
- **HIP:** `gfx1151`, ROCm and hipBLASLt. It runs without the cascade files or an NPU device.
- **Artifacts:** The extension includes no model weights, compiled accelerator images or shared libraries. [models.lock.json](../models.lock.json) pins the model revision, filenames, sizes and hashes. The [README](../README.md) pins the cascade toolchain and describes the supported build and CLI recipes.

## Evidence and limits

The phase-0 [baseline report](../xdna2-inference-investigation.md) records warm CLI and HTTP measurements on the same 11-second JFK clip. The release candidate reuses those inference paths without the later optimizations. The original NPU cascade scored **6.742% English WER** on 350 FLEURS items and **7.899% Mandarin CER** on 349 items; the paired CPU attention controls scored 6.729% and 7.867%, respectively. The [underlying test protocol and failures](../whisper-npu-feasibility.md) include examples of transcript differences. Those are NPU results, not HIP corpus results or a general accuracy guarantee.

Candidate smoke tests rebuilt the Gufo targets with and without HIP. The generated cascade instructions matched the frozen full-window design byte for byte. A single HIP-enabled Gufo binary passed both CLI and HTTP transcription on hardware, with matching JFK text and timestamps; the NPU-only build also matched the CLI output. Both HTTP routes rejected malformed audio with HTTP 400 and accepted the next valid request. The diagnostics reported `whisper_turbo` version 0.1.0.

CLI and HTTP smoke testing do not establish full ASR conformance. The release scope does not claim live transcription, streaming, cancellation reaching the device, a reviewed registry package, or support outside the tested platform.

## Before requesting registry review

1. Declare a source redistribution license and confirm a reachable maintainer. The model's license is not the extension's source license.
2. Test `gufo extension install` from a clean supported Gufo SDK and verify real inference through the installed module on both backends. The source-build smoke tests do not qualify a module.
3. Retain the applicable [ASR conformance evidence](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/internal/extension-conformance.md), including representative HIP quality, HTTP concurrency, rejection, cancellation and recovery. Do not mark untested modes as passed.
4. Publish a Gufo-format `benchmarks.json` for the measured release revision, with the `gfx1151` host provenance. Validate it with the [registry benchmark procedure](https://github.com/gufo-org/gufo-extension#publish-benchmarks). The human-readable performance table is not a substitute.
5. Publish the exact reviewed source revision and submit the registry entry with its clean-tree digest. Do not distribute prebuilt kernels in the registry source tree or imply that Gufo has reviewed the extension before approval.
