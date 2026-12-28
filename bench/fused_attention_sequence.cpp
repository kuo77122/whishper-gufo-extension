// DMA schedule adapted from FastFlowLM v1.0.16, flm-dev-kit/FLM_DLL/
// detail/whisper_npu/whisper_encoder.cpp (WhisperEncoder::prepare_attention).
// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <aiebu/aiebu.h>
#include <npu_utils/npu_instr_utils.hpp>

std::vector<char> BuildFusedAttentionElf() {
    constexpr uint32_t rows = 1536;
    constexpr uint32_t valid_keys = 1500;
    constexpr uint32_t heads = 20;
    constexpr uint32_t head_dim = 64;
    constexpr uint32_t row_stride = heads * head_dim;
    constexpr uint32_t rows_per_column = 64 * 4;
    constexpr uint32_t rows_per_round = 2 * rows_per_column;
    constexpr uint32_t key_chunk_rows = 512;
    constexpr uint32_t key_chunks = rows / key_chunk_rows;
    constexpr uint32_t rtp_address = 61440;
    constexpr npu_tiles interface_tiles[][2] = {
        {IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7},
    };

    npu_sequence seq(device_npu2);
    for (uint32_t row = 2; row < 6; ++row) {
        for (uint32_t col = 0; col < 8; ++col) {
            const auto tile = get_tile(row, col);
            seq.rtp_write(tile, rtp_address, rows);
            seq.rtp_write(tile, rtp_address + 4, key_chunks);
            seq.rtp_write(tile, rtp_address + 8, valid_keys);
        }
    }

    const auto wait_for_output = [&] {
        for (const auto& tiles : interface_tiles) {
            for (const auto tile : tiles) {
                seq.npu_dma_wait(tile, S2MM, it_channel_0);
            }
        }
    };

    // DMA arguments 0, 1, and 2 are respectively Y, Q, and contiguous K|V.
    for (uint32_t head_group = 0; head_group < heads / 4; ++head_group) {
        for (uint32_t round = 0; round < rows / rows_per_round; ++round) {
            const uint32_t bd_offset = (round % 2) * 8;
            for (uint32_t cu = 0; cu < 4; ++cu) {
                const uint32_t k_offset = (head_group * 4 + cu) * head_dim;
                const uint32_t q_offset = k_offset + round * rows_per_round * row_stride;
                const uint32_t v_offset = k_offset + rows * row_stride;
                const auto& tiles = interface_tiles[cu];
                for (uint32_t col = 0; col < 2; ++col) {
                    const uint32_t y_offset = q_offset + col * rows_per_column * row_stride;
                    seq.npu_dma_memcpy_nd(
                        2, 0, S2MM, tiles[col], static_cast<npu_bd_id>(bd_offset), it_channel_0,
                        {0, 0, 0, y_offset}, {1, 1, rows_per_column, head_dim},
                        {0, 0, row_stride, 1}, -1, 0, true);
                }
                seq.npu_dma_memcpy_nd(
                    2, 1, MM2S, tiles[0], static_cast<npu_bd_id>(bd_offset + 1), it_channel_0,
                    {0, 0, 0, q_offset}, {1, 1, rows_per_column, head_dim},
                    {0, 0, row_stride, 1}, -1, 0, false);
                seq.npu_dma_memcpy_nd(
                    2, 1, MM2S, tiles[0], static_cast<npu_bd_id>(bd_offset + 2), it_channel_1,
                    {0, 0, 0, q_offset + rows_per_column * row_stride},
                    {1, 1, rows_per_column, head_dim}, {0, 0, row_stride, 1}, -1, 0, false);
                seq.npu_dma_memcpy_nd(
                    2, 2, MM2S, tiles[1], static_cast<npu_bd_id>(bd_offset + 3), it_channel_0,
                    {0, 0, 0, k_offset}, {1, key_chunks, key_chunk_rows, head_dim},
                    {0, key_chunk_rows * row_stride, row_stride, 1}, -1, 0, false);
                seq.npu_dma_memcpy_nd(
                    2, 2, MM2S, tiles[1], static_cast<npu_bd_id>(bd_offset + 4), it_channel_1,
                    {0, 0, 0, v_offset}, {1, key_chunks, key_chunk_rows, head_dim},
                    {0, key_chunk_rows * row_stride, row_stride, 1}, -1, 0, false);
            }
            if (round > 0) {
                wait_for_output();
            }
        }
        wait_for_output();
    }

    const auto [words, word_count] = seq.dump();
    void* elf_buffer = nullptr;
    const int elf_size = aiebu_assembler_get_elf(
        aiebu_assembler_buffer_type_blob_instr_transaction,
        reinterpret_cast<const char*>(words), word_count * sizeof(*words),
        nullptr, 0, &elf_buffer, nullptr, 0, "", "", nullptr, 0);
    const std::unique_ptr<void, decltype(&std::free)> elf(elf_buffer, &std::free);
    if (elf_size <= 0 || !elf) {
        throw std::runtime_error("Failed to assemble fused attention ELF: " + std::to_string(elf_size));
    }
    const auto* begin = static_cast<const char*>(elf.get());
    return std::vector<char>(begin, begin + elf_size);
}
