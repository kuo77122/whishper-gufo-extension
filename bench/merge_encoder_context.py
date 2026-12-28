"""Place Gufo BFP and Whisper attention in disjoint halves of a shared image."""

import re
import sys
from pathlib import Path

from aie.dialects import aie, aiex  # Register dialects for MLIR parsing.
from aie.extras.context import mlir_mod_ctx
from aie.ir import Module

from merge_decoder_design import device_body


def pin_projection(graph, placed):
    streams = re.findall(r"aie\.objectfifo @([AB]_L3L2_[0-3]|C_L2L3_[0-3])\((%\w+)"
                         r"(?: dimensionsToStream \[[^\n]*?\])?, \{(%\w+)\}", graph)
    if len(streams) != 12:
        raise ValueError("expected 12 four-column BFP shim streams")
    fixed = {}
    for name, src, dst in streams:
        incoming = name[0] != "C"
        shim, mem = (src, dst) if incoming else (dst, src)
        buffer = "__cons__buf0" if incoming else "__buf0"
        for var, kind, pattern, row in (
            (shim, "ShimNOCTile", rf"aie\.shim_dma_allocation @{name}__shim_alloc\(%shim_noc_tile_([0-3])_0", 0),
            (mem, "MemTile", rf"%{name}{buffer} = aie\.buffer\(%mem_tile_([0-3])_1\)", 1),
        ):
            col = re.search(pattern, placed)
            if col is None:
                raise ValueError(f"missing placement for {name}/{kind}")
            decl = f"{var} = aie.logical_tile<{kind}>(?, ?)"
            value = f"{var} = aie.logical_tile<{kind}>({col[1]}, {row})"
            if decl not in graph or fixed.get(decl, value) != value:
                raise ValueError(f"unexpected placement for {name}/{kind}")
            fixed[decl] = value
    for old, new in fixed.items():
        graph = graph.replace(old, new, 1)
    return graph


if __name__ == "__main__":
    bfp, placed, attn = map(Path, sys.argv[1:])
    with mlir_mod_ctx():
        left = pin_projection(device_body(bfp), placed.read_text())
        right = re.sub(r"aie\.tile\(([0-3]), (\d+)\)", lambda m: f"aie.tile({int(m[1]) + 4}, {m[2]})",
                       device_body(attn))
        right = re.sub(r"%([A-Za-z0-9_]+)", r"%att_\1", right)
        merged = Module.parse(f"module {{\n  aie.device(npu2) @encoder_joint {{\n{left}\n{right}\n  }}\n}}")
        if not merged.operation.verify():
            raise ValueError("invalid shared encoder graph")
        print(merged.operation.get_asm(enable_debug_info=False))
