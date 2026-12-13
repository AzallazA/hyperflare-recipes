// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Exact C++/CUDA W4A8 MXFP4 unpackers matching b12x _qweight_to_w4a8_rp_kernel (n64_repack == 0)
// and _qweight_to_w4a8_n64_kernel (n64_repack == 1) directly from canonical multi-atom slabs.
#pragma once

#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

namespace tiered_moe {

inline void validate_w4a8_matrix_geometry(
    int32_t rows,
    int32_t group_rows,
    int32_t k_dim,
    int32_t n64_repack,
    int64_t byte_count,
    const char* label
) {
    TORCH_CHECK(rows > 0, label, ": rows must be positive, got ", rows);
    TORCH_CHECK(group_rows > 0, label, ": group_rows must be positive, got ", group_rows);
    TORCH_CHECK(rows % group_rows == 0, label, ": rows (", rows, ") must be divisible by group_rows (", group_rows, ")");
    TORCH_CHECK(k_dim > 0 && (k_dim % 8) == 0, label, ": k_dim (", k_dim, ") must be a positive multiple of 8");
    TORCH_CHECK(byte_count > 0 && (byte_count % 4) == 0, label, ": byte_count (", byte_count, ") must be a positive multiple of 4");
    const int64_t logical_bytes = static_cast<int64_t>(rows) * static_cast<int64_t>(k_dim >> 1);
    if (n64_repack != 0) {
        TORCH_CHECK(
            (group_rows % 32) == 0,
            label, ": N64 repack requires group_rows (", group_rows, ") to be a multiple of 32");
        TORCH_CHECK(
            (k_dim % 32) == 0,
            label, ": N64 repack requires k_dim (", k_dim, ") to be a multiple of 32");
        TORCH_CHECK(
            byte_count == logical_bytes,
            label, ": N64 repack expects byte_count ", logical_bytes, ", got ", byte_count);
    } else {
        const int64_t nt = (static_cast<int64_t>(rows) + 255) / 256;
        const int64_t kt = (static_cast<int64_t>(k_dim) + 127) / 128;
        const int64_t padded_bytes = nt * 256 * kt * 64;
        TORCH_CHECK(
            byte_count == padded_bytes,
            label, ": W4A8 RP layout expects byte_count ", padded_bytes, ", got ", byte_count);
    }
}

inline void validate_canonical_unpack_geometry(
    int32_t atoms_per_expert,
    int64_t atom_bytes,
    int64_t sfb_bytes,
    int32_t hidden_size,
    int32_t i_atom,
    int32_t n64_repack,
    int64_t b_w1,
    int64_t b_w2,
    const char* label,
    bool require_inplace_fit = false
) {
    TORCH_CHECK(
        atoms_per_expert >= 1 && atoms_per_expert <= 254,
        label, ": atoms_per_expert must be in [1, 254], got ", atoms_per_expert);
    TORCH_CHECK(
        atom_bytes > 0 && (atom_bytes % 4096) == 0,
        label, ": atom_bytes must be a positive multiple of 4096, got ", atom_bytes);
    TORCH_CHECK(
        sfb_bytes >= 0 && (sfb_bytes % 4096) == 0,
        label, ": sfb_bytes must be a non-negative multiple of 4096, got ", sfb_bytes);
    TORCH_CHECK(
        hidden_size > 0 && (hidden_size % 8) == 0,
        label, ": hidden_size must be a positive multiple of 8, got ", hidden_size);
    TORCH_CHECK(
        i_atom > 0 && (i_atom % 8) == 0,
        label, ": i_atom must be a positive multiple of 8, got ", i_atom);
    const int64_t I_local64 = static_cast<int64_t>(atoms_per_expert) * static_cast<int64_t>(i_atom);
    TORCH_CHECK(I_local64 > 0 && I_local64 <= INT32_MAX / 2, label, ": I_local overflow: ", I_local64);
    const int32_t I_local = static_cast<int32_t>(I_local64);
    const int64_t expected_atom_bytes =
        static_cast<int64_t>(i_atom) * static_cast<int64_t>(hidden_size)
        + static_cast<int64_t>(hidden_size) * static_cast<int64_t>(i_atom >> 1);
    TORCH_CHECK(
        atom_bytes == expected_atom_bytes,
        label, ": atom_bytes (", atom_bytes, ") != expected (", expected_atom_bytes, ")");
    validate_w4a8_matrix_geometry(2 * I_local, I_local, hidden_size, n64_repack, b_w1, label);
    validate_w4a8_matrix_geometry(hidden_size, hidden_size, I_local, n64_repack, b_w2, label);
    if (require_inplace_fit) {
        const int64_t raw_atom_region = static_cast<int64_t>(atoms_per_expert) * atom_bytes;
        TORCH_CHECK(
            (b_w1 % 16) == 0 && (b_w2 % 16) == 0,
            label, ": in-place canonical writeback requires 16-byte aligned b_w1 (", b_w1,
            ") and b_w2 (", b_w2, ")");
        TORCH_CHECK(
            b_w1 + b_w2 == raw_atom_region,
            label, ": in-place canonical writeback requires b_w1 + b_w2 (", b_w1 + b_w2,
            ") == atoms_per_expert * atom_bytes (", raw_atom_region, ")");
    }
}

__device__ __forceinline__ uint32_t load_canonical_w13_word(
    const uint8_t* __restrict__ raw_slot_ptr,
    int32_t row,
    int32_t col,
    int32_t I_local,
    int32_t I_atom,
    int32_t w1_q_cols,
    size_t atom_bytes,
    size_t b_half_atom
) {
    const bool is_gate = (row >= I_local);
    const int32_t half_row = is_gate ? (row - I_local) : row;
    const int32_t atom_j = half_row / I_atom;
    const int32_t local_row = half_row - atom_j * I_atom;
    const size_t base = static_cast<size_t>(atom_j) * atom_bytes + (is_gate ? b_half_atom : size_t{0});
    const uint32_t* words = reinterpret_cast<const uint32_t*>(raw_slot_ptr + base);
    return __ldg(words + static_cast<size_t>(local_row) * static_cast<size_t>(w1_q_cols) + static_cast<size_t>(col));
}

__device__ __forceinline__ uint32_t load_canonical_w2_word(
    const uint8_t* __restrict__ raw_slot_ptr,
    int32_t row,
    int32_t col,
    int32_t w2_q_cols_atom,
    size_t atom_bytes,
    size_t off_w2_in_atom
) {
    const int32_t atom_j = col / w2_q_cols_atom;
    const int32_t local_col = col - atom_j * w2_q_cols_atom;
    const size_t base = static_cast<size_t>(atom_j) * atom_bytes + off_w2_in_atom;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(raw_slot_ptr + base);
    return __ldg(words + static_cast<size_t>(row) * static_cast<size_t>(w2_q_cols_atom) + static_cast<size_t>(local_col));
}

__device__ __forceinline__ void decode_w4a8_rp_coords(
    int64_t word_idx,
    int32_t k_tiles_128,
    int32_t& out_dst_row,
    int32_t& out_src_col
) {
    const int64_t tile = word_idx >> 12;
    const int32_t idx = static_cast<int32_t>(word_idx & 4095LL);
    const int32_t nt = static_cast<int32_t>(tile / static_cast<int64_t>(k_tiles_128));
    const int32_t kt = static_cast<int32_t>(tile - static_cast<int64_t>(nt) * static_cast<int64_t>(k_tiles_128));

    const int32_t n8i = idx & 3;
    int32_t tmp = idx >> 2;
    const int32_t combined = tmp & 31;
    const int32_t cgrp = combined & 3;
    const int32_t r8 = combined >> 2;
    tmp >>= 5;
    const int32_t n8c = tmp & 7;
    const int32_t k32 = tmp >> 3;

    out_dst_row = (nt << 8) + (n8c << 5) + (n8i << 3) + r8;
    out_src_col = (kt << 4) + (k32 << 2) + cgrp;
}

__device__ __forceinline__ void decode_w4a8_n64_coords(
    int64_t local,
    int32_t group_rows,
    int32_t q_cols,
    int32_t& out_row,
    int32_t& out_col
) {
    const int64_t group_words = static_cast<int64_t>(group_rows) * static_cast<int64_t>(q_cols);
    const int32_t group = static_cast<int32_t>(local / group_words);
    const int64_t group_local = local - static_cast<int64_t>(group) * group_words;

    const int32_t full_n_tiles = group_rows >> 7;
    const int64_t full_n_words = static_cast<int64_t>(full_n_tiles) * 128LL * static_cast<int64_t>(q_cols);
    int32_t nt = 0;
    int32_t n_rows = 128;
    int64_t within_n = 0;
    if ((group_rows & 127) != 0 && group_local >= full_n_words) {
        nt = full_n_tiles;
        n_rows = group_rows & 127;
        within_n = group_local - full_n_words;
    } else {
        const int64_t n_tile_words = 128LL * static_cast<int64_t>(q_cols);
        nt = static_cast<int32_t>(group_local / n_tile_words);
        n_rows = 128;
        within_n = group_local - static_cast<int64_t>(nt) * n_tile_words;
    }

    const int32_t full_k_tiles = q_cols >> 4;
    const int64_t full_k_words = static_cast<int64_t>(full_k_tiles) * static_cast<int64_t>(n_rows) * 16LL;
    int32_t kt = 0;
    int64_t within_kt = 0;
    if ((q_cols & 15) != 0 && within_n >= full_k_words) {
        kt = full_k_tiles;
        within_kt = within_n - full_k_words;
    } else {
        const int64_t k_tile_words = static_cast<int64_t>(n_rows) * 16LL;
        kt = static_cast<int32_t>(within_n / k_tile_words);
        within_kt = within_n - static_cast<int64_t>(kt) * k_tile_words;
    }

    const int32_t n32_count = n_rows >> 5;
    const int32_t k32_stride = n32_count << 7;
    const int32_t k32 = static_cast<int32_t>(within_kt / static_cast<int64_t>(k32_stride));
    const int32_t within_k32 = static_cast<int32_t>(within_kt - static_cast<int64_t>(k32) * static_cast<int64_t>(k32_stride));
    const int32_t n32 = within_k32 >> 7;
    const int32_t inner = within_k32 & 127;
    const int32_t n8 = inner & 3;
    const int32_t combined = inner >> 2;
    const int32_t cgrp = combined & 3;
    const int32_t r8 = combined >> 2;

    out_row = group * group_rows + (nt << 7) + (n32 << 5) + (n8 << 3) + r8;
    out_col = (kt << 4) + (k32 << 2) + cgrp;
}

__device__ __forceinline__ uint32_t apply_w4a8_nibble_split_u32(uint32_t u) {
    return (u & 0x0000000Fu)
        | ((u & 0x000000F0u) << 4)
        | ((u & 0x00000F00u) << 8)
        | ((u & 0x0000F000u) << 12)
        | ((u & 0x000F0000u) >> 12)
        | ((u & 0x00F00000u) >> 8)
        | ((u & 0x0F000000u) >> 4)
        | (u & 0xF0000000u);
}

__device__ __forceinline__ uint32_t pack_w4a8_canonical_presplit_word(
    uint32_t w_lo,
    uint32_t w_hi,
    int32_t cgrp
) {
    const uint32_t half_shift = static_cast<uint32_t>((cgrp & 1) << 4);
    const uint32_t u = ((w_lo >> half_shift) & 0xFFFFu)
        | (((w_hi >> half_shift) & 0xFFFFu) << 16);
    return apply_w4a8_nibble_split_u32(u);
}

// Unpack one expert's canonical raw atoms [0 .. C * atom_bytes) from `raw_slot_ptr` into
// canonical b12x W4A8 storage (`dst_w1` of `b_w1` bytes, `dst_w2` of `b_w2` bytes).
// Thread slice `(start, stride)` supports both single-block and multi-block parallel dispatch.
__device__ __forceinline__ void unpack_canonical_w4a8_slot_range(
    const uint8_t* __restrict__ raw_slot_ptr,
    uint8_t* __restrict__ dst_w1_raw,
    uint8_t* __restrict__ dst_w2_raw,
    int64_t start,
    int64_t stride,
    int32_t atoms_per_expert,
    uint32_t atom_bytes_u32,
    int32_t hidden_size,
    int32_t i_atom,
    int32_t n64_repack,
    int64_t b_w1,
    int64_t b_w2,
    int32_t canonical_presplit = 0
) {
    uint32_t* dst_w1 = reinterpret_cast<uint32_t*>(dst_w1_raw);
    uint32_t* dst_w2 = reinterpret_cast<uint32_t*>(dst_w2_raw);
    const int32_t I_local = atoms_per_expert * i_atom;
    const int32_t w1_rows = 2 * I_local;
    const int32_t w1_q_cols = hidden_size >> 3;
    const int32_t w2_rows = hidden_size;
    const int32_t w2_q_cols = I_local >> 3;
    const int32_t w2_q_cols_atom = i_atom >> 3;
    const size_t atom_bytes = static_cast<size_t>(atom_bytes_u32);
    const size_t b_half_atom = static_cast<size_t>(i_atom) * static_cast<size_t>(hidden_size >> 1);
    const size_t off_w2_in_atom = 2u * b_half_atom;
    const int64_t w1_words = b_w1 >> 2;
    const int64_t w2_words = b_w2 >> 2;

    if (n64_repack != 0) {
        for (int64_t w = start; w < w1_words; w += stride) {
            int32_t row = 0;
            int32_t col = 0;
            decode_w4a8_n64_coords(w, I_local, w1_q_cols, row, col);
            if (canonical_presplit != 0) {
                const int32_t k32_base = col & ~3;
                const int32_t cgrp = col & 3;
                const int32_t lo_cgrp = cgrp >> 1;
                const uint32_t w_lo = load_canonical_w13_word(
                    raw_slot_ptr, row, k32_base + lo_cgrp, I_local, i_atom, w1_q_cols, atom_bytes, b_half_atom);
                const uint32_t w_hi = load_canonical_w13_word(
                    raw_slot_ptr, row, k32_base + lo_cgrp + 2, I_local, i_atom, w1_q_cols, atom_bytes, b_half_atom);
                dst_w1[w] = pack_w4a8_canonical_presplit_word(w_lo, w_hi, cgrp);
            } else {
                dst_w1[w] = load_canonical_w13_word(
                    raw_slot_ptr, row, col, I_local, i_atom, w1_q_cols, atom_bytes, b_half_atom);
            }
        }
        for (int64_t w = start; w < w2_words; w += stride) {
            int32_t row = 0;
            int32_t col = 0;
            decode_w4a8_n64_coords(w, w2_rows, w2_q_cols, row, col);
            if (canonical_presplit != 0) {
                const int32_t k32_base = col & ~3;
                const int32_t cgrp = col & 3;
                const int32_t lo_cgrp = cgrp >> 1;
                const uint32_t w_lo = load_canonical_w2_word(
                    raw_slot_ptr, row, k32_base + lo_cgrp, w2_q_cols_atom, atom_bytes, off_w2_in_atom);
                const uint32_t w_hi = load_canonical_w2_word(
                    raw_slot_ptr, row, k32_base + lo_cgrp + 2, w2_q_cols_atom, atom_bytes, off_w2_in_atom);
                dst_w2[w] = pack_w4a8_canonical_presplit_word(w_lo, w_hi, cgrp);
            } else {
                dst_w2[w] = load_canonical_w2_word(
                    raw_slot_ptr, row, col, w2_q_cols_atom, atom_bytes, off_w2_in_atom);
            }
        }
    } else {
        const int32_t w1_k_tiles = (hidden_size + 127) >> 7;
        const bool w1_has_tail = (w1_words != static_cast<int64_t>(w1_rows) * static_cast<int64_t>(w1_q_cols));
        const int32_t half_rows = w1_has_tail ? I_local : 0;
        const int32_t half_rows_pad = w1_has_tail ? (((I_local + 127) >> 7) << 7) : 0;

        for (int64_t w = start; w < w1_words; w += stride) {
            int32_t dst_row = 0;
            int32_t src_col = 0;
            decode_w4a8_rp_coords(w, w1_k_tiles, dst_row, src_col);
            int32_t src_row = dst_row;
            bool row_in_bounds = false;
            if (half_rows_pad > 0) {
                const bool is_gate = (dst_row >= half_rows_pad);
                const int32_t half_dst = dst_row - (is_gate ? half_rows_pad : 0);
                src_row = (is_gate ? half_rows : 0) + half_dst;
                row_in_bounds = (dst_row < 2 * half_rows_pad) && (half_dst < half_rows);
            } else {
                row_in_bounds = (dst_row < w1_rows);
            }
            if (canonical_presplit != 0) {
                const int32_t k32_base = src_col & ~3;
                const int32_t cgrp = src_col & 3;
                const int32_t lo_col = k32_base + (cgrp >> 1);
                const int32_t hi_col = lo_col + 2;
                const uint32_t w_lo = (row_in_bounds && lo_col < w1_q_cols)
                    ? load_canonical_w13_word(
                          raw_slot_ptr, src_row, lo_col, I_local, i_atom, w1_q_cols, atom_bytes, b_half_atom)
                    : 0u;
                const uint32_t w_hi = (row_in_bounds && hi_col < w1_q_cols)
                    ? load_canonical_w13_word(
                          raw_slot_ptr, src_row, hi_col, I_local, i_atom, w1_q_cols, atom_bytes, b_half_atom)
                    : 0u;
                dst_w1[w] = pack_w4a8_canonical_presplit_word(w_lo, w_hi, cgrp);
            } else {
                const bool in_bounds = row_in_bounds && (src_col < w1_q_cols);
                dst_w1[w] = in_bounds
                    ? load_canonical_w13_word(
                          raw_slot_ptr, src_row, src_col, I_local, i_atom, w1_q_cols, atom_bytes, b_half_atom)
                    : 0u;
            }
        }

        const int32_t w2_k_tiles = (I_local + 127) >> 7;
        for (int64_t w = start; w < w2_words; w += stride) {
            int32_t dst_row = 0;
            int32_t src_col = 0;
            decode_w4a8_rp_coords(w, w2_k_tiles, dst_row, src_col);
            const bool row_in_bounds = (dst_row < w2_rows);
            if (canonical_presplit != 0) {
                const int32_t k32_base = src_col & ~3;
                const int32_t cgrp = src_col & 3;
                const int32_t lo_col = k32_base + (cgrp >> 1);
                const int32_t hi_col = lo_col + 2;
                const uint32_t w_lo = (row_in_bounds && lo_col < w2_q_cols)
                    ? load_canonical_w2_word(
                          raw_slot_ptr, dst_row, lo_col, w2_q_cols_atom, atom_bytes, off_w2_in_atom)
                    : 0u;
                const uint32_t w_hi = (row_in_bounds && hi_col < w2_q_cols)
                    ? load_canonical_w2_word(
                          raw_slot_ptr, dst_row, hi_col, w2_q_cols_atom, atom_bytes, off_w2_in_atom)
                    : 0u;
                dst_w2[w] = pack_w4a8_canonical_presplit_word(w_lo, w_hi, cgrp);
            } else {
                const bool in_bounds = row_in_bounds && (src_col < w2_q_cols);
                dst_w2[w] = in_bounds
                    ? load_canonical_w2_word(
                          raw_slot_ptr, dst_row, src_col, w2_q_cols_atom, atom_bytes, off_w2_in_atom)
                    : 0u;
            }
        }
    }
}

// Repack one contiguous logical matrix [rows, K/2] uint8 (`src_words` of shape [rows, q_cols] uint32)
// into b12x W4A8 storage (`dst_words` of `dst_word_count` uint32).
__device__ __forceinline__ void repack_logical_matrix_w4a8_range(
    const uint32_t* __restrict__ src_words,
    uint32_t* __restrict__ dst_words,
    int64_t start,
    int64_t stride,
    int32_t rows,
    int32_t group_rows,
    int32_t k_dim,
    int32_t n64_repack,
    int64_t dst_word_count,
    int32_t canonical_presplit = 0
) {
    const int32_t q_cols = k_dim >> 3;
    if (n64_repack != 0) {
        for (int64_t w = start; w < dst_word_count; w += stride) {
            int32_t row = 0;
            int32_t col = 0;
            decode_w4a8_n64_coords(w, group_rows, q_cols, row, col);
            const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(q_cols);
            if (canonical_presplit != 0) {
                const int32_t k32_base = col & ~3;
                const int32_t cgrp = col & 3;
                const int32_t lo_col = k32_base + (cgrp >> 1);
                const uint32_t w_lo = __ldg(src_words + row_base + static_cast<size_t>(lo_col));
                const uint32_t w_hi = __ldg(src_words + row_base + static_cast<size_t>(lo_col + 2));
                dst_words[w] = pack_w4a8_canonical_presplit_word(w_lo, w_hi, cgrp);
            } else {
                dst_words[w] = __ldg(src_words + row_base + static_cast<size_t>(col));
            }
        }
    } else {
        const int32_t k_tiles = (k_dim + 127) >> 7;
        const bool has_tail = (dst_word_count != static_cast<int64_t>(rows) * static_cast<int64_t>(q_cols));
        const bool gated_tail = has_tail && (group_rows < rows);
        const int32_t half_rows = gated_tail ? group_rows : 0;
        const int32_t half_rows_pad = gated_tail ? (((group_rows + 127) >> 7) << 7) : 0;
        for (int64_t w = start; w < dst_word_count; w += stride) {
            int32_t dst_row = 0;
            int32_t src_col = 0;
            decode_w4a8_rp_coords(w, k_tiles, dst_row, src_col);
            int32_t src_row = dst_row;
            bool row_in_bounds = false;
            if (half_rows_pad > 0) {
                const bool is_gate = (dst_row >= half_rows_pad);
                const int32_t half_dst = dst_row - (is_gate ? half_rows_pad : 0);
                src_row = (is_gate ? half_rows : 0) + half_dst;
                row_in_bounds = (dst_row < 2 * half_rows_pad) && (half_dst < half_rows);
            } else {
                row_in_bounds = (dst_row < rows);
            }
            const size_t row_base = static_cast<size_t>(src_row) * static_cast<size_t>(q_cols);
            if (canonical_presplit != 0) {
                const int32_t k32_base = src_col & ~3;
                const int32_t cgrp = src_col & 3;
                const int32_t lo_col = k32_base + (cgrp >> 1);
                const int32_t hi_col = lo_col + 2;
                const uint32_t w_lo = (row_in_bounds && lo_col < q_cols)
                    ? __ldg(src_words + row_base + static_cast<size_t>(lo_col))
                    : 0u;
                const uint32_t w_hi = (row_in_bounds && hi_col < q_cols)
                    ? __ldg(src_words + row_base + static_cast<size_t>(hi_col))
                    : 0u;
                dst_words[w] = pack_w4a8_canonical_presplit_word(w_lo, w_hi, cgrp);
            } else {
                const bool in_bounds = row_in_bounds && (src_col < q_cols);
                dst_words[w] = in_bounds
                    ? __ldg(src_words + row_base + static_cast<size_t>(src_col))
                    : 0u;
            }
        }
    }
}

}  // namespace tiered_moe
