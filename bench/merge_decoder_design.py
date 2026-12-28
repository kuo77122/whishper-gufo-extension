"""Run four-column Gufo Q8Gemm and decoder attention in one NPU2 image.

The Q8 graph and placed graph must be from the same four-column build. Pin
its shim and memory tiles to the measured placement before putting the
attention actors on columns 4–7. Both sequences keep their own buffer ABI.
"""

import argparse
import re
from pathlib import Path

from aie.dialects import aie, aiex  # Register dialects for MLIR parsing.
from aie.extras.context import mlir_mod_ctx
from aie.ir import Module


def device_body(path):
    lines = Module.parse(path.read_text()).operation.get_asm(enable_debug_info=False).splitlines()
    if (len(lines) < 5 or lines[0] != "module {" or not lines[1].startswith("  aie.device(npu2_4col)")
            or lines[-2:] != ["  }", "}"] or sum("aie.device(" in line for line in lines) != 1):
        raise ValueError(f"expected exactly one four-column NPU2 device in {path}")
    return "\n".join(lines[2:-2])


def pin_q8_tiles(graph, placed):
    fifos = re.findall(r"aie\.objectfifo @(w_\d_\d|y_\d)\((%\w+), \{(%\w+)\}", graph)
    if len(fifos) != 12:
        raise ValueError("expected 8 Q8 weight and 4 output streams")
    for name, producer, consumer in fifos:
        weight = name.startswith("w")
        buffer = "__cons__buf0" if weight else "__buf0"
        shim = re.search(rf"aie\.shim_dma_allocation @{name}__shim_alloc\(%shim_noc_tile_([0-3])_0", placed)
        mem = re.search(rf"%{name}{buffer} = aie\.buffer\(%mem_tile_([0-3])_1\)", placed)
        if shim is None or mem is None:
            raise ValueError(f"missing original four-column placement for {name}")
        shim_tile, mem_tile = (producer, consumer) if weight else (consumer, producer)
        for tile, kind, col, row in ((shim_tile, "ShimNOCTile", shim[1], 0),
                                     (mem_tile, "MemTile", mem[1], 1)):
            origin = f"{tile} = aie.logical_tile<{kind}>(?, ?)"
            if origin not in graph:
                raise ValueError(f"unexpected Q8 tile declaration: {tile}")
            graph = graph.replace(origin, f"{tile} = aie.logical_tile<{kind}>({col}, {row})", 1)
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q8_graph", type=Path, help="Gufo Q8 aie.mlir")
    parser.add_argument("q8_placed", type=Path, help="same build's input_with_addresses.mlir")
    parser.add_argument("attention_graph", type=Path, help="four-column decoder_attention.mlir")
    args = parser.parse_args()
    with mlir_mod_ctx():
        projections = pin_q8_tiles(device_body(args.q8_graph), args.q8_placed.read_text())
        attention = re.sub(r"aie\.tile\(([0-3]), (\d+)\)",
                           lambda match: f"aie.tile({int(match[1]) + 4}, {match[2]})",
                           device_body(args.attention_graph))
        attention = re.sub(r"%([A-Za-z0-9_]+)", r"%att_\1", attention)
        graph = Module.parse(f"module {{\n  aie.device(npu2) @decoder_shared {{\n{projections}\n{attention}\n  }}\n}}")
        if not graph.operation.verify():
            raise ValueError("invalid shared decoder graph")
        print(graph.operation.get_asm(enable_debug_info=False))


if __name__ == "__main__":
    main()
