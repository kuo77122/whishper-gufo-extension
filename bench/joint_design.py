"""Emit one NPU2 design with independent GEMM and attention instruction streams."""

import numpy as np

from aie.dialects.aie import (
    AIEDevice,
    ObjectFifoPort,
    core,
    device,
    external_func,
    object_fifo,
    tile,
)
from aie.dialects.aiex import dma_wait, npu_dma_memcpy_nd, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.scf import forever_


SIDE = 8
MATRIX = np.ndarray[(SIDE, SIDE), np.dtype[np.float32]]
KERNEL_OBJECT = "joint_kernels.o"


def copy_matrix(fifo, bd_id, buffer, *, issue_token=False):
    npu_dma_memcpy_nd(
        fifo, bd_id, buffer, sizes=[1, 1, 1, SIDE * SIDE], issue_token=issue_token
    )


def main():
    consume = ObjectFifoPort.Consume
    produce = ObjectFifoPort.Produce

    with mlir_mod_ctx() as ctx:

        @device(AIEDevice.npu2)
        def design():
            gemm_kernel = external_func(
                "joint_gemm", [MATRIX] * 3, link_with=KERNEL_OBJECT
            )
            attention_kernel = external_func(
                "joint_attention", [MATRIX] * 4, link_with=KERNEL_OBJECT
            )

            gemm_shim, gemm_tile = tile(0, 0), tile(0, 2)
            attention_shim, attention_tile = tile(1, 0), tile(1, 2)
            a_fifo = object_fifo("gemm_a", gemm_shim, gemm_tile, 2, MATRIX)
            w_fifo = object_fifo("gemm_w", gemm_shim, gemm_tile, 2, MATRIX)
            c_fifo = object_fifo("gemm_c", gemm_tile, gemm_shim, 2, MATRIX)
            q_fifo = object_fifo("attention_q", attention_shim, attention_tile, 2, MATRIX)
            # Queue K then V on one MM2S channel; the other channel is for Q.
            kv_fifo = object_fifo("attention_kv", attention_shim, attention_tile, 2, MATRIX)
            y_fifo = object_fifo("attention_y", attention_tile, attention_shim, 2, MATRIX)

            @core(gemm_tile)
            def gemm_actor():
                for _ in forever_():
                    a = a_fifo.acquire(consume, 1)
                    w = w_fifo.acquire(consume, 1)
                    c = c_fifo.acquire(produce, 1)
                    gemm_kernel(a, w, c)
                    a_fifo.release(consume, 1)
                    w_fifo.release(consume, 1)
                    c_fifo.release(produce, 1)

            @core(attention_tile)
            def attention_actor():
                for _ in forever_():
                    q = q_fifo.acquire(consume, 1)
                    k, v = kv_fifo.acquire(consume, 2)
                    y = y_fifo.acquire(produce, 1)
                    attention_kernel(q, k, v, y)
                    q_fifo.release(consume, 1)
                    kv_fifo.release(consume, 2)
                    y_fifo.release(produce, 1)

            @runtime_sequence(*([MATRIX] * 4), sym_name="gemm")
            def run_gemm(a, w, _unused, c):
                copy_matrix(c_fifo, 0, c, issue_token=True)
                copy_matrix(a_fifo, 1, a)
                copy_matrix(w_fifo, 2, w)
                dma_wait(c_fifo)

            @runtime_sequence(*([MATRIX] * 4), sym_name="attention")
            def run_attention(q, k, v, y):
                copy_matrix(y_fifo, 0, y, issue_token=True)
                copy_matrix(q_fifo, 1, q)
                copy_matrix(kv_fifo, 2, k)
                copy_matrix(kv_fifo, 3, v)
                dma_wait(y_fifo)

        if not ctx.module.operation.verify():
            raise RuntimeError("joint AIE module failed verification")
        print(ctx.module)


if __name__ == "__main__":
    main()
