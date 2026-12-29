#!/usr/bin/env python3
"""Build a 1500-key cascade probe with ping-pong staging in the memory tiles."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import build_encoder_cascade as builder


def stage_inputs(source):
    """Make only the Q/K and V relay buffers eligible for L2 ping-pong."""
    start = source.index("def _build_launch_q_in_segment(")
    prefix, graph = source[:start], source[start:]

    def replace_once(old, new):
        nonlocal graph
        if graph.count(old) != 1:
            raise ValueError(f"unexpected upstream seq-first graph: {old.strip()}")
        graph = graph.replace(old, new)

    first = graph.index("                    qk_l2 = [")
    end = graph.index("                    gp_l2 = [", first)
    allocations = "".join(
        f"""                    {buf} = [
                        [
                            air.alloc([lkp, {width}], bf16, scope=seg.private())
                            for _ in range(NS)
                        ]
                        for _ in range(Hr)
                    ]
"""
        for buf, width in (("qk_l2", "dk"), ("v_l2", "dv"))
    )
    if graph[first:end] != allocations:
        raise ValueError("unexpected upstream Q/K and V relay allocations")
    graph = graph[:first] + graph[end:]
    for buf, chan, width in (("qk_l2", "qkin", "dk"), ("v_l2", "vin", "dv")):
        recv = f"                                    {chan}[r][s].get({buf}[r][s], indices=[seg_x])\n"
        local = f"                                    {buf} = air.alloc([lkp, {width}], bf16, scope=seg.private())\n"
        replace_once(recv, local + recv)
        replace_once(f"{buf}[r][s]\n", f"{buf}\n")
        replace_once(f"{chan}[r][s].get({buf}[r][s], indices=[seg_x])", f"{chan}[r][s].get({buf}, indices=[seg_x])")
    return prefix + graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mlir_air_source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--kernel-source", type=Path, required=True,
                        help="use the same precision kernel as the single-buffer control")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()

    source = args.mlir_air_source / "programming_examples/flash_attention/kernel_fusion_based/attn_npu2_seqfirst.py"
    with TemporaryDirectory(prefix="whisper-steel-") as directory:
        graph = Path(directory) / source.name
        graph.write_text(stage_inputs(source.read_text()))
        # Omit L1 ping-pong, leaving only memory-tile relays eligible.
        builder.main([str(args.mlir_air_source), str(args.output_dir),
                      "--kernel-source", str(args.kernel_source), "--graph-source", str(graph),
                      "--work-dir", str(args.work_dir), "--valid-keys", "1500"], omit_pingpong="L1")


if __name__ == "__main__":
    main()
