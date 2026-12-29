#!/usr/bin/env python3
"""Build MLIR-AIR's upstream seq-first NPU2 attention as a Gufo-loadable xclbin."""

import argparse
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile

from air.backend.xrt import XRTBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mlir_air_source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--valid-keys", type=int, choices=(1500, 1536), required=True)
    parser.add_argument("--bf16", action="store_true", help="use BF16 rather than BFP16 matmuls")
    parser.add_argument("--fused-merge", action="store_true", help="enable upstream single-pass cascade merge")
    parser.add_argument("--kernel-source", type=Path, help="substitute the AIE C++ kernel for an ablation")
    parser.add_argument("--graph-source", type=Path, help="substitute the AIR graph for an ablation")
    parser.add_argument("--stack-size", type=int, choices=(2048, 4096), default=2048)
    parser.add_argument("--work-dir", type=Path, help="retain compiler intermediates in a new directory")
    args = parser.parse_args()

    src = args.mlir_air_source.resolve() / "programming_examples/flash_attention/kernel_fusion_based"
    kernel = args.kernel_source.resolve() if args.kernel_source else src / "attn_npu2.cc"
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    peano = Path(os.environ["PEANO_INSTALL_DIR"]).resolve()
    aie = Path(os.environ["MLIR_AIE_INSTALL_DIR"]).resolve()
    graph = args.graph_source.resolve() if args.graph_source else src / "attn_npu2_seqfirst.py"
    spec = importlib.util.spec_from_file_location("attn_npu2_seqfirst", graph)
    design = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(design)

    if args.work_dir:
        args.work_dir = args.work_dir.resolve()
        args.work_dir.mkdir()
    work = nullcontext(args.work_dir) if args.work_dir else tempfile.TemporaryDirectory(prefix="whisper-air-")
    with work as tmp:
        cwd = Path.cwd()
        os.chdir(tmp)
        try:
            math_flags = [] if args.bf16 else ["-DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16"]
            if args.fused_merge:
                math_flags.append("-DFUSED_MERGE")
            subprocess.run([
                peano / "bin/clang++", "--target=aie2p-none-unknown-elf", "-O2", "-std=c++20",
                "-DNDEBUG", f"-I{aie / 'include'}", "-D__AIE_API_AIE_ADF_HPP__",
                "-DBIT_WIDTH=8", "-Dlqp=64", "-Dlkp=64", "-Ddk=64", "-Ddk_full=64",
                "-Ddv=64", "-Ddv_full=64", *math_flags,
                "-DROUND_CONV_EVEN", "-DQK_PRETRANSPOSE", f"-I{src}", "-c", kernel,
                "-o", "attn_npu2.o",
            ], check=True)
            module = design.build_module(
                lk=1536, lkp=64, lq=1536, lqp=256, dk=64, dv=64,
                num_q_tiles=4, num_cascade_stages=4, num_heads=20, num_kv_heads=20,
                num_heads_per_unroll=2, causal=False, q_in_segment=True, q_launch=2,
                valid_keys=args.valid_keys if args.valid_keys < 1536 else None,
                fused_merge=args.fused_merge,
            )
            backend = XRTBackend(target_device="npu2", output_format="xclbin", omit_pingpong="all",
                                 runtime_loop_tiling_sizes=[1, 1, 1], kernel_name="MLIR_AIE",
                                 instance_name="attention_bf16", stack_size=args.stack_size)
            backend.compile(module, output_binary_name=str(output / "cascade"),
                            insts=str(output / "cascade.insts"))
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    main()
