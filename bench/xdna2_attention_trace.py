#!/usr/bin/env python3
"""Overlay a sampled packet trace on the full-window, lowered cascade MLIR."""

import argparse
from pathlib import Path

from aie.dialects import aie
from aie.ir import Context, InsertionPoint, Location, Module
from aie.utils.trace.events import CoreEvent, MemEvent, MemTileEvent, MemTilePortEvent, ShimTileEvent
from aie.utils.trace.setup import configure_trace, start_trace

TRACE_BYTES = 2**23


def instrument(text, profile, column, row):
    with Context(), Location.unknown():
        module = Module.parse(text)
        (device,) = (op for op in module.body.operations if op.name == "aie.device")
        block = device.regions[0].blocks[0]
        tiles = {(int(op.col), int(op.row)): op for op in block.operations if op.name == "aie.tile"}
        (sequence,) = (op for op in block.operations if op.name == "aie.runtime_sequence")
        runtime = sequence.regions[0].blocks[0]
        if [str(arg.type) for arg in runtime.arguments] != ["memref<1536x1280xbf16>"] * 4:
            raise ValueError("expected full-window Q/K/V/O cascade ABI")
        core = tiles[column, row]
        if not core.is_core_tile():
            raise ValueError("row must identify a compute tile")
        if profile == "core":
            traced = [core]
            events = dict(coretile_events=[
                CoreEvent.INSTR_VECTOR, CoreEvent.ACTIVE, CoreEvent.MEMORY_STALL,
                CoreEvent.STREAM_STALL, CoreEvent.CASCADE_STALL, CoreEvent.LOCK_STALL,
                CoreEvent.INSTR_LOCK_ACQUIRE_REQ, CoreEvent.INSTR_LOCK_RELEASE_REQ,
            ])
        else:
            # Stream monitor slot 0 watches the memtile MM2S DMA-0 port.
            port = aie.WireBundle.DMA
            traced = [tiles[column, 1], tiles[column, 0]]
            events = dict(memtile_events=[
                MemTilePortEvent(MemTileEvent.PORT_RUNNING_0, port, 0, master=False),
                MemTilePortEvent(MemTileEvent.PORT_STALLED_0, port, 0, master=False),
                MemTileEvent.DMA_S2MM_SEL0_FINISHED_BD, MemTileEvent.DMA_MM2S_SEL0_FINISHED_BD,
                MemTileEvent.DMA_MM2S_SEL0_STALLED_LOCK, MemTileEvent.CONFLICT_DM_BANK_0,
            ], shimtile_events=[
                ShimTileEvent.DMA_MM2S_0_FINISHED_BD, ShimTileEvent.DMA_MM2S_1_FINISHED_BD,
                ShimTileEvent.DMA_S2MM_0_FINISHED_BD, ShimTileEvent.DMA_MM2S_0_STALLED_LOCK,
            ])
            if profile == "memory":
                traced = [core, tiles[column, 1]]
                events.pop("shimtile_events")
                events["coretile_events"] = [CoreEvent.ACTIVE, CoreEvent.LOCK_STALL]
                events["coremem_events"] = [
                    MemEvent.DMA_S2MM_0_FINISHED_BD, MemEvent.DMA_S2MM_1_FINISHED_BD,
                    MemEvent.DMA_MM2S_0_FINISHED_BD, MemEvent.DMA_S2MM_0_STALLED_LOCK,
                    MemEvent.CONFLICT_DM_BANK_0, MemEvent.CONFLICT_DM_BANK_1,
                ]
        with InsertionPoint(sequence):
            configure_trace(traced, **events)
        with InsertionPoint.at_block_begin(runtime):
            start_trace(TRACE_BYTES, egress_shim_col=column)
        module.operation.verify()
        return str(module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npu_mlir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("core", "memory", "dma"), default="core")
    parser.add_argument("--column", type=int, default=3)
    parser.add_argument("--row", type=int, default=5)
    args = parser.parse_args()
    args.output.write_text(instrument(args.npu_mlir.read_text(), args.profile, args.column, args.row))


if __name__ == "__main__":
    main()
