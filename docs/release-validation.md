# Whisper Turbo 0.1.0 release validation

This candidate follows Gufo's [extension author guide](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/writing-extensions.md) and [distribution policy](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/internal/extension-distribution.md) for an out-of-tree source build. It is not a reviewed registry release. See the [registry review rules](https://github.com/gufo-org/gufo-extension/blob/main/REVIEW.md) before submitting it.

## Release scope

- **Source and API:** Gufo v0.45.0, extension API 0.3.138, Linux x86-64 on Strix Halo. `extension.json` declares only this tested API revision range. The extension uses Gufo's public extension headers, including the experimental NPU interface.
- **NPU + CPU:** Gufo BFP, a locally built MLIR-AIR cascade with 1,500 valid encoder positions, and the CPU VNNI decoder. The tested design uses the original rescaling kernel, not the later row-group variant. No FastFlowLM assets.
- **HIP:** `gfx1151`, ROCm and hipBLASLt. It runs without the cascade files or an NPU device.
- **Artifacts:** The extension includes no model weights, compiled accelerator images or shared libraries. [models.lock.json](../models.lock.json) pins the model revision, filenames, sizes and hashes. The [README](../README.md) pins the cascade toolchain and describes the supported build and CLI recipes.

## Evidence and limits

The [benchmark report](BENCHMARKS.md) records per-language FLEURS scores for both release backends and compares their HTTP latency with FastFlowLM and whisper.cpp Vulkan. The source release includes the benchmark runners and the full-window cascade builder, but not the exploratory diagnostics or runtime patches.

Candidate smoke tests rebuilt the Gufo targets with and without HIP. The generated cascade instructions matched the frozen full-window design byte for byte. A single HIP-enabled Gufo binary passed both CLI and HTTP transcription on hardware, with matching JFK text and timestamps; the NPU-only build also matched the CLI output. Both HTTP routes rejected malformed audio with HTTP 400 and accepted the next valid request. The diagnostics reported `whisper_turbo` version 0.1.0.

CLI and HTTP smoke testing do not establish full ASR conformance. The release scope does not claim live transcription, streaming, cancellation reaching the device, a reviewed registry package, or support outside the tested platform.

## Before requesting registry review

1. Confirm a reachable maintainer. The [source is MIT-licensed](../LICENSE); the model has a separate license.
2. Verify installation by public Git URL at the exact release commit. Local SDK installation into a host with no built-in Whisper was exercised before submission; it does not prove anonymous Git fetch works.
3. Review the [ASR conformance checklist](https://github.com/gufo-org/gufo/blob/v0.45.0/docs/internal/extension-conformance.md) against the module evidence. Per-language FLEURS does not test code-switching or timestamp fidelity.
4. Generate and validate the `gfx1151` results for the registry's single-request, multi-request, loading, and memory suites. `bench/registry_asr.py` runs those suites against an installed module using Gufo's pinned 10-second English fixture. It also checks request isolation, malformed-audio recovery, and disconnect cancellation. It does not report latency to first streamed text, which this release does not benchmark.
5. Publish the exact reviewed source revision and submit the registry entry with its clean-tree digest. Do not distribute prebuilt kernels in the registry source tree or imply that Gufo has reviewed the extension before approval.
