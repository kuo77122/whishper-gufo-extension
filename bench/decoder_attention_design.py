"""Emit the NPU2 decoder attention graph and its DMA schedules."""

import argparse

import numpy as np

from aie.dialects import arith, memref
from aie.dialects.aie import (
    AIEDevice,
    ObjectFifoPort,
    buffer,
    core,
    device,
    external_func,
    object_fifo,
    tile,
)
from aie.dialects.aiex import dma_wait, npu_dma_memcpy_nd, runtime_sequence
from aie.extras import types as T
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import _for, forever_


HEADS = 20
HEAD_WIDTH = 64
Q_WIDTH = 68
CHUNK_KEYS = 16
KV_ROWS = CHUNK_KEYS * 2
KV_CHUNK_WIDTH = KV_ROWS * HEAD_WIDTH
MAX_CHUNKS = 94
MAX_SELF_CHUNKS = 28
STATE_WIDTH = 67
KERNEL_OBJECT = "decoder_attention_kernels.o"

Q_TILE = np.ndarray[(Q_WIDTH,), np.dtype[np.float32]]
KV_TILE = np.ndarray[(KV_CHUNK_WIDTH,), np.dtype[np.float32]]
OUT_TILE = np.ndarray[(HEAD_WIDTH,), np.dtype[np.float32]]
STATE_TILE = np.ndarray[(STATE_WIDTH,), np.dtype[np.float32]]
Q_HOST = np.ndarray[(HEADS, Q_WIDTH), np.dtype[np.float32]]
OUT_HOST = np.ndarray[(HEADS, HEAD_WIDTH), np.dtype[np.float32]]


def make_worker(index, shim, col, row, header, init, chunk, finish):
    worker = tile(col, row)
    state = buffer(worker, STATE_TILE, name=f"state_{index}")
    query = buffer(worker, Q_TILE, name=f"query_{index}") if header else None
    q_fifo = None if header else object_fifo(f"q_{index}", shim, worker, 2, Q_TILE)
    kv_fifo = object_fifo(f"kv_{index}", shim, worker, 2, KV_TILE)
    out_fifo = object_fifo(f"out_{index}", worker, shim, 2, OUT_TILE)
    consume = ObjectFifoPort.Consume
    produce = ObjectFifoPort.Produce

    # The number of KV FIFO accesses within one head depends on the query.
    @core(worker, stack_size=0x1000, dynamic_objfifo_lowering=True)
    def attend():
        key_count_slot = arith.constant(T.index(), HEAD_WIDTH)
        round_up = arith.constant(T.i32(), CHUNK_KEYS - 1)
        chunk_keys = arith.constant(T.i32(), CHUNK_KEYS)
        for _ in forever_():
            if header:
                source = kv_fifo.acquire(consume, 1)
                for j in _for(Q_WIDTH):
                    word = memref.LoadOp(source, [j]).result
                    memref.StoreOp(word, query, [j])
                kv_fifo.release(consume, 1)
                q = query
            else:
                q = q_fifo.acquire(consume, 1)
            key_count = memref.LoadOp(q, [key_count_slot]).result
            valid_keys = arith.FPToSIOp(T.i32(), key_count).result
            padded_keys = arith.AddIOp(valid_keys, round_up).result
            chunks = arith.DivUIOp(padded_keys, chunk_keys).result
            upper = arith.IndexCastOp(T.index(), chunks).result
            init(state)
            for _ in _for(upper):
                kv = kv_fifo.acquire(consume, 1)
                chunk(q, kv, state)
                kv_fifo.release(consume, 1)
            out = out_fifo.acquire(produce, 1)
            finish(state, out)
            if not header:
                q_fifo.release(consume, 1)
            out_fifo.release(produce, 1)

    return q_fifo, kv_fifo, out_fifo


def copy_heads(fifo, bd_id, mem, first_head, count, width, *, issue_token=False):
    npu_dma_memcpy_nd(
        fifo,
        bd_id,
        mem,
        offsets=[0, 0, 0, first_head * width],
        sizes=[1, 1, 1, count * width],
        issue_token=issue_token,
    )


def make_sequence(name, workers, chunks, header):
    each, extra = divmod(HEADS, len(workers))
    records = MAX_CHUNKS + int(header)
    head_stride = records * KV_CHUNK_WIDTH
    kv_host = np.ndarray[(HEADS, records, CHUNK_KEYS, 2, HEAD_WIDTH), np.dtype[np.float32]]

    @runtime_sequence(Q_HOST, kv_host, OUT_HOST, sym_name=name)
    def run(q, kv, out):
        for col, (q_fifo, kv_fifo, out_fifo) in enumerate(workers):
            first_head = col * each + min(col, extra)
            count = each + (col < extra)
            lane = col % 2 if header else 0
            copy_heads(out_fifo, lane, out, first_head, count, HEAD_WIDTH, issue_token=True)
            if not header:
                copy_heads(q_fifo, 1, q, first_head, count, Q_WIDTH)
            # Each chunk streams K0, V0, K1, V1, ... in FIFO order. All
            # schedules use the same host head stride, even with one chunk.
            npu_dma_memcpy_nd(
                kv_fifo,
                2 + lane,
                kv,
                offsets=[0, 0, 0, first_head * head_stride],
                sizes=[count, chunks + int(header), KV_ROWS, HEAD_WIDTH],
                strides=[head_stride, KV_CHUNK_WIDTH, HEAD_WIDTH, 1],
            )
        dma_wait(*(out_fifo for _, _, out_fifo in workers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(4, 5, 8), default=4)
    parser.add_argument("--partition-width", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    if args.workers > args.partition_width and not (args.partition_width == 4 and args.workers == 8):
        parser.error("the partition needs at least one column per worker, except for the 4×2 layout")
    header = args.workers > args.partition_width
    workers_per_col = 2 if header else 1
    target = AIEDevice.npu2_4col if args.partition_width == 4 else AIEDevice.npu2
    with mlir_mod_ctx() as ctx:

        @device(target, sym_name="decoder_attention")
        def design():
            init = external_func("whisper_attn_init", [STATE_TILE], link_with=KERNEL_OBJECT)
            chunk = external_func(
                "whisper_attn_chunk", [Q_TILE, KV_TILE, STATE_TILE], link_with=KERNEL_OBJECT
            )
            finish = external_func(
                "whisper_attn_finish", [STATE_TILE, OUT_TILE], link_with=KERNEL_OBJECT
            )
            shims = [tile(col, 0) for col in range(args.workers // workers_per_col)]
            workers = [make_worker(i, shims[i // workers_per_col], i // workers_per_col, 2 + i % workers_per_col,
                                   header, init, chunk, finish) for i in range(args.workers)]
            make_sequence("self_attention", workers, 1, header)
            make_sequence("cross_attention", workers, MAX_CHUNKS, header)
            for chunks in range(2, MAX_SELF_CHUNKS + 1):
                make_sequence(f"self_attention_{chunks}", workers, chunks, header)

        if not ctx.module.operation.verify():
            raise RuntimeError("decoder attention AIE module failed verification")
        print(ctx.module)


if __name__ == "__main__":
    main()
