"""Generate Whisper encoder attention for the eight-column XDNA2 target."""

import argparse
import numpy as np

from aie.dialects import aie, aiex
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for, forever_

HEADS, ROWS, WIDTH = 20, 1500, 64
WORKERS, QUERIES, KEYS = 4, 8, 128
CHUNKS = (ROWS + KEYS - 1) // KEYS
GROUPS = (ROWS + WORKERS * QUERIES - 1) // (WORKERS * QUERIES)
Q = QUERIES * WIDTH
KV = 2 * KEYS * WIDTH


def bf16(n):
    # Unsigned 16-bit transfer words; the core interprets their bits as BF16.
    return np.ndarray[(n,), np.dtype[np.uint16]]


def f32(n):
    return np.ndarray[(n,), np.dtype[np.float32]]


def column(col, kernel):
    shim = aie.tile(col, 0)
    mem = aie.tile(col, 1)
    tiles = [aie.tile(col, row + 2) for row in range(WORKERS)]
    incoming = aie.object_fifo(f"q{col}", shim, mem, 2, bf16(WORKERS * Q))
    keys = aie.object_fifo(f"host_kv{col}", shim, mem, 2, bf16(KV))
    broadcast = aie.object_fifo(f"kv{col}", mem, tiles, 1, bf16(KV))
    outgoing = aie.object_fifo(f"o{col}", mem, shim, 2, f32(WORKERS * Q))
    aie.object_fifo_link(keys, broadcast)
    inputs, outputs = [], []
    for index, tile in enumerate(tiles):
        q = aie.object_fifo(f"q{col}_{index}", mem, tile, 2, bf16(Q))
        out = aie.object_fifo(f"o{col}_{index}", tile, mem, 2, f32(Q))
        inputs.append(q)
        outputs.append(out)
        worker(tile, q, broadcast, out, kernel)
    offsets = [i * Q for i in range(WORKERS)]
    aie.object_fifo_link(incoming, inputs, [], offsets)
    aie.object_fifo_link(outputs, outgoing, offsets, [])
    return incoming, keys, outgoing


def worker(tile, q, kv, out, kernel):
    begin, step, tail, finish = kernel
    state = aie.buffer(tile, f32(Q + 2 * QUERIES))
    consume = aie.ObjectFifoPort.Consume
    produce = aie.ObjectFifoPort.Produce

    @aie.core(tile, stack_size=0x3000)
    def run():
        for _ in forever_():
            query = q.acquire(consume, 1)
            begin(state)
            for _ in _for(CHUNKS - 1):
                block = kv.acquire(consume, 1)
                step(query, block, state)
                kv.release(consume, 1)
            last = kv.acquire(consume, 1)
            tail(query, last, state)
            kv.release(consume, 1)
            q.release(consume, 1)
            result = out.acquire(produce, 1)
            finish(state, result)
            out.release(produce, 1)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--columns", type=int, choices=(4, 8), default=8)
columns = parser.parse_args().columns
target = aie.AIEDevice.npu2 if columns == 8 else aie.AIEDevice.npu2_4col
with mlir_mod_ctx() as ctx:

    @aie.device(target, sym_name="whisper_encoder_attention")
    def design():
        file = "encoder_attention_kernels.o"
        state = f32(Q + 2 * QUERIES)
        kernel = (
            aie.external_func("encoder_attention_begin", [state], link_with=file),
            aie.external_func("encoder_attention_step", [bf16(Q), bf16(KV), state], link_with=file),
            aie.external_func("encoder_attention_tail", [bf16(Q), bf16(KV), state], link_with=file),
            aie.external_func("encoder_attention_finish", [state, f32(Q)], link_with=file),
        )
        streams = [column(col, kernel) for col in range(columns)]
        queries = GROUPS * WORKERS * Q
        kv_words = KV // 2

        @aiex.runtime_sequence(np.ndarray[(HEADS * queries // 2,), np.dtype[np.int32]],
                               np.ndarray[(HEADS * CHUNKS * kv_words,), np.dtype[np.int32]],
                               f32(HEADS * queries), sym_name="encoder_attention")
        def transfer(q, kv, out):
            group_words = WORKERS * Q
            for first in range(0, HEADS, columns):
                split = 2 if HEADS - first < columns else 1
                for col, (q_fifo, kv_fifo, out_fifo) in enumerate(streams):
                    head = first + col // split
                    start = (col % split) * GROUPS // split
                    stop = (col % split + 1) * GROUPS // split
                    length = (stop - start) * group_words
                    offset = head * queries + start * group_words
                    aiex.npu_dma_memcpy_nd(out_fifo, 0, out, offsets=[0, 0, 0, offset],
                                          sizes=[1, 1, 1, length], issue_token=True)
                    aiex.npu_dma_memcpy_nd(q_fifo, 1, q, offsets=[0, 0, 0, offset // 2],
                                          sizes=[1, 1, 1, length // 2])
                    aiex.npu_dma_memcpy_nd(kv_fifo, 2, kv, offsets=[0, 0, 0, head * CHUNKS * kv_words],
                                          sizes=[stop - start, 1, 1, CHUNKS * kv_words],
                                          strides=[0, 0, 0, 1])
                aiex.dma_wait(*(fifo for _, _, fifo in streams))

    if not ctx.module.operation.verify():
        raise RuntimeError("encoder attention AIE module failed verification")
    print(ctx.module)
