# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""100% Pure-CuTeDSL SM120 BVT v5 HYB-INT8 (`bvt_pair_int8_v1`) MoE Kernels.

Specialized for ``tile_layout="hyb_n32k64"``, ``sign_xor_mode="hash_msb_d2"``,
header-driven ``rate_s_bits_packed``, and single-plane rates ``{0, 1, 3, 5, 6, 7}``:
  - Carry-free 0-safe 2-op SWAR ``s8`` unpack from 8 KiB ``u7|u7`` SMEM LUT
  - Unit-RMS FP16 on-disk ``row_scales`` (``1.0 / (127.0 * lut_rms)`` folded into FP32 ``act_scale``)
  - Regime 0: ``dp4a.s32.s32`` with exact ``Int32`` accumulation (including 0-ULP associative Split-K!)
  - Regime 1: ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`` (4W/8W M16W1 + M16W2, ZERO ``s_sfa``!)
  - Regime 2: Warp-specialized ``WsFc1`` (4P+8C) + ``PrepInterInt8`` + ``WsFc2`` (2P+4C / 4P+2C)
  - Persistent decode support via ``Bvt33FinalizePrepAInt8Kernel`` (``p8_input_mode="bvt5_int8_h128"``)
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics.memory import shared_ptr_to_u32
from b12x.moe._shared.p8.bvt32.ops import (
    b3_atomic_add_global_i32,
    b3_bar_arrive,
    b3_bar_sync,
    b3_cp_async_16b_cg,
    b3_cp_async_16b_cg_zfill0,
    b3_cp_async_commit,
    b3_cp_async_wait,
    b3_fabs_f32,
    b3_fmax_f32,
    b3_had128_warp4,
    b3_k32_perm_warp4,
    b3_ld_nc_f16_as_f32,
    b3_ld_nc_f32,
    b3_ld_nc_i32,
    b3_ld_nc_i64,
    b3_ld_nc_u32,
    b3_ld_nc_u8,
    b3_ld_nc_v2_u32,
    b3_ld_shared_f32,
    b3_ld_shared_i32,
    b3_ld_shared_i64,
    b3_ld_shared_u32,
    b3_ld_shared_v2_u32,
    b3_ldmatrix_x4,
    b3_pack_f32x2_to_h2,
    b3_shfl_xor_f32,
    b3_st_global_f16_from_f32,
    b3_st_global_f32,
    b3_st_global_i32,
    b3_st_global_u32,
    b3_st_global_v2_f32,
    b3_st_global_v2_u32,
    b3_st_global_v4_u32,
    b3_st_shared_f32,
    b3_st_shared_i32,
    b3_st_shared_i64,
    b3_st_shared_u32,
    b3_unpack_bf16x2_to_f32x2,
    b3_unpack_h2_to_f32x2,
    b3_warp_sched_fence,
)
from b12x.moe._shared.p8.bvt33.lut import CANONICAL_HYB_INT8_8K_D2_RMS
from b12x.moe._shared.p8.bvt33.ops import (
    N32K64_DEFAULT_SBITS_PACKED,
    N32K64_RATE_KSTEP,
    N32K64_RATE_SB_BYTES,
    _p8k_sb_bytes_dyn,
    b3_act_gate,
    b3_act_gated,
    b3_act_ungated,
    b3_act_up,
    b33_cvt_f32_s32,
    b33_ld_nc_v4_u32,
    b33_mma_4x_s8,
    b33_pack_s8x4_rne_f32,
    b33_red_add_f32,
    b33_red_add_v2_f32,
    b33_red_add_v4_f32,
    b33_shfl_xor_i32,
    b33_st_shared_v2_u32,
    b33_st_shared_v4_u32,
    bvt33_dp4a_n32k64_s8_ni,
    bvt33_halo_n32k64_const,
    bvt33_ldg_n32k64_raw,
    bvt33_load_codebook_smem_v4_n,
    bvt33_load_codebook_smem_v4_s8_fullsign,
    bvt33_load_n32k64_const,
    bvt33_unpack_n32k64_s8_fullsign_ni,
    bvt33_unpack_n32k64_s8_ni,
    create_l2_evict_first_policy,
)


def dec_w1_int8_smem_u32(hidden: int, lut_entries: int) -> int:
    """SMEM u32 words for Regime-0 DecW1 INT8: s_x_s8[H] + s_part[128 i32] + s_pair."""
    return (int(hidden) // 4) + 128 + (int(lut_entries) // 2)


def dec_w2_int8_smem_u32(inter: int, lut_entries: int) -> int:
    """SMEM u32 words for Regime-0 DecW2 INT8: s_x_s8[I] + s_part[128 i32] + s_pair."""
    return (int(inter) // 4) + 128 + (int(lut_entries) // 2)


M16_W1_4W_INT8_BASE_SMEM_U32 = 1536 + 16 + 16 + 4  # 6288 B (16B aligned)
M16_W1_8W_INT8_BASE_SMEM_U32 = 2048 + 16 + 16 + 4  # 8336 B (16B aligned)
M16_W2_INT8_BASE_SMEM_U32 = 1536 + 16 + 16 + 4  # 6288 B (16B aligned)
M16_W2_8W_INT8_BASE_SMEM_U32 = 2048 + 16 + 16 + 4  # 8336 B (16B aligned; 8 KiB 16x256 FP16 epilogue + 32 KiB full-sign LUT @ 2 CTAs/SM!)
WS_FC1_INT8_BASE_SMEM_U32 = 8460  # 33840 B (16B aligned)
WS_FC2_INT8_BASE_SMEM_U32 = 4172  # 16688 B (16B aligned; +256 B s_asc[64]: 16688+32768+1024 = 50480 B <= 50688 B -> 2 CTAs/SM!)


# =============================================================================
# 1. Input & Intermediate Per-Token INT8 Prep Kernels (Unit-RMS Scale Folding)
# =============================================================================


class Bvt33PrepAInt8Kernel:
    """1 CTA (8 warps = 256T, 1 sync_threads) per token: BF16 -> H128 -> K32_PERM -> warp-shuffle amax -> s8 + act_scale."""

    def __init__(
        self,
        *,
        hidden: int = 5120,
        apply_h128: bool = True,
        lut_rms: float = CANONICAL_HYB_INT8_8K_D2_RMS,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.apply_h128 = bool(apply_h128)
        self.lut_rms = float(lut_rms)
        self.use_pdl = bool(use_pdl)
        self.n_warps = 8
        self.max_rregcount = 64 if self.hidden <= 5120 else 96

    @cute.jit
    def __call__(
        self,
        x_bf16_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        m_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_bf16_ptr, packed_a_ptr, act_scale_a_ptr, m_tokens
        ).launch(grid=(m_tokens, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_bf16_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        m_tokens: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(Uint32, 8, alignment=16)
        s_wmax = shared_ptr_to_u32(smem)

        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        tok = Int32(bidx)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        n_k128 = self.hidden // 128
        n_iters = (n_k128 + 7) // 8
        rx = cute.make_rmem_tensor((n_iters * 4,), Float32)
        local_max = Float32(0.0)

        if tok < m_tokens:
            x_row_base = Int64(x_bf16_ptr.toint()) + Int64(tok) * Int64(self.hidden * 2)
            for bi in cutlass.range_constexpr(n_iters):
                kb = warp + Int32(bi * 8)
                if cutlass.const_expr(n_k128 % 8 == 0) or (kb < Int32(n_k128)):
                    col = (kb << Int32(7)) + (lane << Int32(2))
                    r0, r1 = b3_ld_nc_v2_u32(x_row_base + Int64(col) * Int64(2))
                    v0, v1 = b3_unpack_bf16x2_to_f32x2(r0)
                    v2, v3 = b3_unpack_bf16x2_to_f32x2(r1)
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    rx[bi * 4 + 0] = v0
                    rx[bi * 4 + 1] = v1
                    rx[bi * 4 + 2] = v2
                    rx[bi * 4 + 3] = v3
                    bmax = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                        b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                    )
                    local_max = b3_fmax_f32(local_max, bmax)

        for sh in cutlass.range_constexpr(5):
            local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 1 << sh))
        if lane == Int32(0):
            b3_st_shared_f32(s_wmax + Uint32(warp << Int32(2)), local_max)
        cute.arch.sync_threads()

        if tok < m_tokens:
            # 1 LDS + 3 warp shuffles + 2x F2IP.S8.F32.NTZ (single sync_threads!)
            row_amax = b3_ld_shared_f32(s_wmax + Uint32((lane & Int32(7)) << Int32(2)))
            row_amax = b3_fmax_f32(row_amax, b3_shfl_xor_f32(row_amax, 1))
            row_amax = b3_fmax_f32(row_amax, b3_shfl_xor_f32(row_amax, 2))
            row_amax = b3_fmax_f32(row_amax, b3_shfl_xor_f32(row_amax, 4))
            safe_amax = b3_fmax_f32(row_amax, Float32(1e-8))
            inv_scale = Float32(127.0) / safe_amax
            pa_row_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            for bi in cutlass.range_constexpr(n_iters):
                kb = warp + Int32(bi * 8)
                if cutlass.const_expr(n_k128 % 8 == 0) or (kb < Int32(n_k128)):
                    col = (kb << Int32(7)) + (lane << Int32(2))
                    q4 = b33_pack_s8x4_rne_f32(
                        rx[bi * 4 + 0],
                        rx[bi * 4 + 1],
                        rx[bi * 4 + 2],
                        rx[bi * 4 + 3],
                        inv_scale,
                    )
                    b3_st_global_u32(pa_row_base + Int64(col), q4)
            if tid == Int32(0):
                act_scale = safe_amax * Float32(1.0 / (127.0 * float(self.lut_rms)))
                b3_st_global_f32(
                    Int64(act_scale_a_ptr.toint()) + Int64(tok) * Int64(4), act_scale
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33FinalizePrepAInt8Kernel:
    """Persistent-decode Stage-2 finalizer for p8_input_mode='bvt5_int8_h128'.

    Reads H128+K32_PERM FP16 [M, H] + per-H512-chunk amax [M, H//512] f32 written by
    TrellisMXPreFfnKernel, computes true per-token amax, and quantizes once to packed_a [M, H] s8
    + act_scale_a [M] f32 (= max(amax, 1e-8) / (127.0 * lut_rms)).
    """

    max_rregcount = 64

    def __init__(
        self,
        *,
        hidden: int = 5120,
        lut_rms: float = CANONICAL_HYB_INT8_8K_D2_RMS,
        use_pdl: bool = True,
    ):
        self.hidden = int(hidden)
        self.lut_rms = float(lut_rms)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        pre_a_fp16_ptr: cute.Pointer,
        chunk_amax_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        m_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            pre_a_fp16_ptr, chunk_amax_ptr, packed_a_ptr, act_scale_a_ptr, m_tokens
        ).launch(grid=(m_tokens, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        pre_a_fp16_ptr: cute.Pointer,
        chunk_amax_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        m_tokens: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        tok = Int32(bidx)
        tid = Int32(tidx)

        if tok < m_tokens:
            num_chunks = max(1, (self.hidden + 511) // 512)
            c_base = (
                Int64(chunk_amax_ptr.toint())
                + Int64(tok) * Int64(num_chunks) * Int64(4)
            )
            row_amax = Float32(0.0)
            for ci in cutlass.range_constexpr(num_chunks):
                row_amax = b3_fmax_f32(
                    row_amax, b3_ld_nc_f32(c_base + Int64(ci * 4))
                )
            safe_amax = b3_fmax_f32(row_amax, Float32(1e-8))
            inv_scale = Float32(127.0) / safe_amax
            act_scale = safe_amax * Float32(1.0 / (127.0 * float(self.lut_rms)))
            if tid == Int32(0):
                b3_st_global_f32(
                    Int64(act_scale_a_ptr.toint()) + Int64(tok) * Int64(4), act_scale
                )
            src_base = Int64(pre_a_fp16_ptr.toint()) + Int64(tok) * Int64(
                self.hidden * 2
            )
            dst_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            n_vec4 = self.hidden // 4
            for it in cutlass.range_constexpr((n_vec4 + 255) // 256):
                idx = Int32(it * 256) + tid
                if idx < Int32(n_vec4):
                    col = idx << Int32(2)
                    p0, p1 = b3_ld_nc_v2_u32(src_base + Int64(col) * Int64(2))
                    v0, v1 = b3_unpack_h2_to_f32x2(p0)
                    v2, v3 = b3_unpack_h2_to_f32x2(p1)
                    q4 = b33_pack_s8x4_rne_f32(v0, v1, v2, v3, inv_scale)
                    b3_st_global_u32(dst_base + Int64(col), q4)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33PrepInterInt8Kernel:
    """Zero-SMEM, zero-barrier 16-lane half-warp intermediate INT8 quantizer (16 routes/CTA, 256T).

    Stores loaded FP16x2 words in packed Uint32 registers (half GPR pressure -> 0 spills),
    reduces per-route amax in 4x shfl_xor_f32, and writes 8B coalesced int8 stores.
    """

    max_rregcount = 64

    def __init__(
        self,
        *,
        inter: int = 1152,
        lut_rms: float = CANONICAL_HYB_INT8_8K_D2_RMS,
        use_pdl: bool = True,
    ):
        self.inter = int(inter)
        self.n_v4 = self.inter // 8
        self.lut_rms = float(lut_rms)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        d_inter_fp16_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        n_routes: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (n_routes + Int32(15)) >> Int32(4)
        self.kernel(
            d_inter_fp16_ptr, d_inter_a_ptr, act_scale_inter_ptr, n_routes
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        d_inter_fp16_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        n_routes: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bidx, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        hw = tid >> Int32(4)  # 0..15 route within CTA
        hl = tid & Int32(15)  # 0..15 lane within half-warp
        srow = (Int32(bidx) << Int32(4)) + hw

        n_iters = (self.n_v4 + 15) // 16
        rp = cute.make_rmem_tensor((n_iters * 4,), Uint32)
        local_max = Float32(0.0)

        if srow < n_routes:
            src_row = Int64(d_inter_fp16_ptr.toint()) + Int64(srow) * Int64(self.inter * 2)
            for bi in cutlass.range_constexpr(n_iters):
                idx = Int32(bi * 16) + hl
                if cutlass.const_expr(self.n_v4 % 16 == 0) or (idx < Int32(self.n_v4)):
                    p0, p1, p2, p3 = b33_ld_nc_v4_u32(src_row + Int64(idx) * Int64(16))
                    o = bi * 4
                    rp[o + 0] = p0
                    rp[o + 1] = p1
                    rp[o + 2] = p2
                    rp[o + 3] = p3
                    v0, v1 = b3_unpack_h2_to_f32x2(p0)
                    v2, v3 = b3_unpack_h2_to_f32x2(p1)
                    v4, v5 = b3_unpack_h2_to_f32x2(p2)
                    v6, v7 = b3_unpack_h2_to_f32x2(p3)
                    m0 = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                        b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                    )
                    m1 = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v4), b3_fabs_f32(v5)),
                        b3_fmax_f32(b3_fabs_f32(v6), b3_fabs_f32(v7)),
                    )
                    local_max = b3_fmax_f32(local_max, b3_fmax_f32(m0, m1))

        # 16-lane half-warp butterfly max (0 SMEM, 0 barriers, warp-uniform mask!)
        local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 1))
        local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 2))
        local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 4))
        local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 8))

        if srow < n_routes:
            safe_amax = b3_fmax_f32(local_max, Float32(1e-8))
            inv_scale = Float32(127.0) / safe_amax
            dst_row = Int64(d_inter_a_ptr.toint()) + Int64(srow) * Int64(self.inter)
            for bi in cutlass.range_constexpr(n_iters):
                idx = Int32(bi * 16) + hl
                if cutlass.const_expr(self.n_v4 % 16 == 0) or (idx < Int32(self.n_v4)):
                    o = bi * 4
                    v0, v1 = b3_unpack_h2_to_f32x2(rp[o + 0])
                    v2, v3 = b3_unpack_h2_to_f32x2(rp[o + 1])
                    v4, v5 = b3_unpack_h2_to_f32x2(rp[o + 2])
                    v6, v7 = b3_unpack_h2_to_f32x2(rp[o + 3])
                    q0 = b33_pack_s8x4_rne_f32(v0, v1, v2, v3, inv_scale)
                    q1 = b33_pack_s8x4_rne_f32(v4, v5, v6, v7, inv_scale)
                    b3_st_global_v2_u32(dst_row + Int64(idx) * Int64(8), q0, q1)
            if hl == Int32(0):
                act_scale = safe_amax * Float32(1.0 / (127.0 * float(self.lut_rms)))
                b3_st_global_f32(
                    Int64(act_scale_inter_ptr.toint()) + Int64(srow) * Int64(4),
                    act_scale,
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 2. REGIME 0 (dp4a.s32.s32, Int32 accum): DecW1N16 / SplitK / DecW2FusedH128
# =============================================================================


@cute.jit
def _n32k64_dec_int8_loop(
    base_n32: Int64,
    s_x_s8: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    l2_policy: Uint64,
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    """Warp-striped (N32, K64) raw s8 dp4a.s32.s32 decode loop with 2-stage LDG prefetch."""
    t4 = lane & Int32(3)
    sb_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step_r = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step_r & 1) != 0 else 0
    acc0 = Int32(0)
    acc1 = Int32(0)
    acc2 = Int32(0)
    acc3 = Int32(0)
    k64 = k64_start
    k64_step2 = k64_step + k64_step
    while k64 + k64_step < n_k64:
        k64_n = k64 + k64_step
        # Issue BOTH LDG.E.128 superblocks back-to-back BEFORE shfl.idx halo blocks!
        raw0 = bvt33_ldg_n32k64_raw(
            base_n32 + Int64(k64) * sb_bytes, lane, rate, l2_policy, use_noalloc
        )
        raw1 = bvt33_ldg_n32k64_raw(
            base_n32 + Int64(k64_n) * sb_bytes, lane, rate, l2_policy, use_noalloc
        )
        sl0_a, sl0_b = bvt33_halo_n32k64_const(raw0, lane, rate)
        # Stage 0: k64
        k32_a0 = k64 << Int32(1)
        xba0 = (k32_a0 << Int32(5)) + (t4 << Int32(2))
        x_lo = b3_ld_shared_u32(s_x_s8 + Uint32(xba0))
        x_hi = b3_ld_shared_u32(s_x_s8 + Uint32(xba0 + Int32(16)))
        acc0 = bvt33_dp4a_n32k64_s8_ni(acc0, sl0_a, s_pair, x_lo, x_hi, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc1 = bvt33_dp4a_n32k64_s8_ni(acc1, sl0_a, s_pair, x_lo, x_hi, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc2 = bvt33_dp4a_n32k64_s8_ni(acc2, sl0_a, s_pair, x_lo, x_hi, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc3 = bvt33_dp4a_n32k64_s8_ni(acc3, sl0_a, s_pair, x_lo, x_hi, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)

        k32_b0 = k32_a0 + Int32(1)
        xbb0 = (k32_b0 << Int32(5)) + (t4 << Int32(2))
        x_lo = b3_ld_shared_u32(s_x_s8 + Uint32(xbb0))
        x_hi = b3_ld_shared_u32(s_x_s8 + Uint32(xbb0 + Int32(16)))
        acc0 = bvt33_dp4a_n32k64_s8_ni(acc0, sl0_b, s_pair, x_lo, x_hi, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc1 = bvt33_dp4a_n32k64_s8_ni(acc1, sl0_b, s_pair, x_lo, x_hi, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc2 = bvt33_dp4a_n32k64_s8_ni(acc2, sl0_b, s_pair, x_lo, x_hi, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc3 = bvt33_dp4a_n32k64_s8_ni(acc3, sl0_b, s_pair, x_lo, x_hi, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)

        # Stage 1: k64_n (raw1 has already returned during Stage 0!)
        sl1_a, sl1_b = bvt33_halo_n32k64_const(raw1, lane, rate)
        k32_a1 = k64_n << Int32(1)
        xba1 = (k32_a1 << Int32(5)) + (t4 << Int32(2))
        x_lo = b3_ld_shared_u32(s_x_s8 + Uint32(xba1))
        x_hi = b3_ld_shared_u32(s_x_s8 + Uint32(xba1 + Int32(16)))
        acc0 = bvt33_dp4a_n32k64_s8_ni(acc0, sl1_a, s_pair, x_lo, x_hi, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc1 = bvt33_dp4a_n32k64_s8_ni(acc1, sl1_a, s_pair, x_lo, x_hi, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc2 = bvt33_dp4a_n32k64_s8_ni(acc2, sl1_a, s_pair, x_lo, x_hi, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc3 = bvt33_dp4a_n32k64_s8_ni(acc3, sl1_a, s_pair, x_lo, x_hi, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)

        k32_b1 = k32_a1 + Int32(1)
        if k32_b1 < n_k32:
            xbb1 = (k32_b1 << Int32(5)) + (t4 << Int32(2))
            x_lo = b3_ld_shared_u32(s_x_s8 + Uint32(xbb1))
            x_hi = b3_ld_shared_u32(s_x_s8 + Uint32(xbb1 + Int32(16)))
            acc0 = bvt33_dp4a_n32k64_s8_ni(acc0, sl1_b, s_pair, x_lo, x_hi, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
            acc1 = bvt33_dp4a_n32k64_s8_ni(acc1, sl1_b, s_pair, x_lo, x_hi, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
            acc2 = bvt33_dp4a_n32k64_s8_ni(acc2, sl1_b, s_pair, x_lo, x_hi, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
            acc3 = bvt33_dp4a_n32k64_s8_ni(acc3, sl1_b, s_pair, x_lo, x_hi, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        k64 = k64 + k64_step2

    while k64 < n_k64:
        sl_a, sl_b = bvt33_load_n32k64_const(
            base_n32 + Int64(k64) * sb_bytes, lane, rate, l2_policy, use_noalloc
        )
        k32_a = k64 << Int32(1)
        xba = (k32_a << Int32(5)) + (t4 << Int32(2))
        x_lo = b3_ld_shared_u32(s_x_s8 + Uint32(xba))
        x_hi = b3_ld_shared_u32(s_x_s8 + Uint32(xba + Int32(16)))
        acc0 = bvt33_dp4a_n32k64_s8_ni(acc0, sl_a, s_pair, x_lo, x_hi, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc1 = bvt33_dp4a_n32k64_s8_ni(acc1, sl_a, s_pair, x_lo, x_hi, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc2 = bvt33_dp4a_n32k64_s8_ni(acc2, sl_a, s_pair, x_lo, x_hi, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        acc3 = bvt33_dp4a_n32k64_s8_ni(acc3, sl_a, s_pair, x_lo, x_hi, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)

        k32_b = k32_a + Int32(1)
        if k32_b < n_k32:
            xbb = (k32_b << Int32(5)) + (t4 << Int32(2))
            x_lo = b3_ld_shared_u32(s_x_s8 + Uint32(xbb))
            x_hi = b3_ld_shared_u32(s_x_s8 + Uint32(xbb + Int32(16)))
            acc0 = bvt33_dp4a_n32k64_s8_ni(acc0, sl_b, s_pair, x_lo, x_hi, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
            acc1 = bvt33_dp4a_n32k64_s8_ni(acc1, sl_b, s_pair, x_lo, x_hi, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
            acc2 = bvt33_dp4a_n32k64_s8_ni(acc2, sl_b, s_pair, x_lo, x_hi, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
            acc3 = bvt33_dp4a_n32k64_s8_ni(acc3, sl_b, s_pair, x_lo, x_hi, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
        k64 = k64 + k64_step
    return acc0, acc1, acc2, acc3


@cute.jit
def _n32k64_dec_int8_dispatch(
    base_n32: Int64,
    s_x_s8: Uint32,
    s_pair: Uint32,
    k64_start: Int32,
    k64_step: Int32,
    n_k64: Int32,
    n_k32: Int32,
    lane: Int32,
    rate: Int32,
    l2_policy: Uint64,
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int],
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
):
    a0 = Int32(0)
    a1 = Int32(0)
    a2 = Int32(0)
    a3 = Int32(0)
    if rate == Int32(0):
        a0, a1, a2, a3 = _n32k64_dec_int8_loop(base_n32, s_x_s8, s_pair, k64_start, k64_step, n_k64, n_k32, lane, l2_policy, 0, use_noalloc, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
    elif rate == Int32(1):
        a0, a1, a2, a3 = _n32k64_dec_int8_loop(base_n32, s_x_s8, s_pair, k64_start, k64_step, n_k64, n_k32, lane, l2_policy, 1, use_noalloc, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
    elif rate == Int32(3):
        a0, a1, a2, a3 = _n32k64_dec_int8_loop(base_n32, s_x_s8, s_pair, k64_start, k64_step, n_k64, n_k32, lane, l2_policy, 3, use_noalloc, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
    elif rate == Int32(5):
        a0, a1, a2, a3 = _n32k64_dec_int8_loop(base_n32, s_x_s8, s_pair, k64_start, k64_step, n_k64, n_k32, lane, l2_policy, 5, use_noalloc, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
    elif rate == Int32(6):
        a0, a1, a2, a3 = _n32k64_dec_int8_loop(base_n32, s_x_s8, s_pair, k64_start, k64_step, n_k64, n_k32, lane, l2_policy, 6, use_noalloc, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
    elif rate == Int32(7):
        a0, a1, a2, a3 = _n32k64_dec_int8_loop(base_n32, s_x_s8, s_pair, k64_start, k64_step, n_k64, n_k32, lane, l2_policy, 7, use_noalloc, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
    return a0, a1, a2, a3


class Bvt33DecW1N16Int8Kernel:
    """Regime-0 HYB-INT8 DecW1 (N32, K64): raw s8 SMEM + dp4a.s32.s32 + exact Int32 reduction."""

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 8,
        hidden: int = 5120,
        inter: int = 1152,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        n_routes: Int32,
        n_rep: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32((self.inter + 31) // 32) // n_rep
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            act_scale_a_ptr,
            topk_ids_ptr,
            d_act_raw_ptr,
            n_rep,
        ).launch(grid=(grid_x, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        n_rep: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        x_u32 = self.hidden // 4
        smem = cute.arch.alloc_smem(
            Uint32, dec_w1_int8_smem_u32(self.hidden, self.lut_entries), alignment=16
        )
        s_x_s8 = shared_ptr_to_u32(smem)
        s_part = s_x_s8 + Uint32(x_u32 * 4)
        s_pair = s_part + Uint32(128 * 4)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            rep = Int32(0)
            while rep < n_rep:
                n32_idx = bidx_i * n_rep + rep
                if tid < Int32(32):
                    col = n32_idx * Int32(32) + tid
                    if col < Int32(self.inter):
                        b3_st_global_f16_from_f32(
                            Int64(d_act_raw_ptr.toint())
                            + (Int64(route) * Int64(self.inter) + Int64(col)) * Int64(2),
                            Float32(0.0),
                        )
                rep = rep + Int32(1)
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, lut_row, tid, 128, self.lut_entries
            )
            tok = route // Int32(self.topk)
            a_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            act_sc = b3_ld_nc_f32(
                Int64(act_scale_a_ptr.toint()) + Int64(tok) * Int64(4)
            )
            n_v4 = self.hidden // 16
            for it in cutlass.range_constexpr((n_v4 + 127) // 128):
                idx = Int32(it * 128) + tid
                if idx < Int32(n_v4):
                    v0, v1, v2, v3 = b33_ld_nc_v4_u32(a_base + Int64(idx) * Int64(16))
                    b33_st_shared_v4_u32(
                        s_x_s8 + Uint32(idx << Int32(4)), v0, v1, v2, v3
                    )
            cute.arch.sync_threads()

            is_up = warp >> Int32(1)
            k_start = (warp & Int32(1)) if cutlass.const_expr(self.gated) else warp
            k_step = Int32(2) if cutlass.const_expr(self.gated) else Int32(4)
            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
            rs_base = Int64(w1_scales_ptr.toint()) + Int64(eid) * Int64(
                (2 * self.inter if cutlass.const_expr(self.gated) else self.inter) * 2
            )
            act_route_base = Int64(d_act_raw_ptr.toint()) + Int64(route) * Int64(
                self.inter * 2
            )
            n_k32 = Int32(self.hidden // 32)
            n_k64 = Int32((self.hidden + 63) // 64)
            n_n32_inter = Int32((self.inter + 31) // 32)
            sb64_stride = Int64(n_k64) * _p8k_sb_bytes_dyn(rate)
            rep = Int32(0)
            while rep < n_rep:
                n32_idx = bidx_i * n_rep + rep
                a0 = Int32(0)
                a1 = Int32(0)
                a2 = Int32(0)
                a3 = Int32(0)
                if n32_idx < n_n32_inter:
                    n32_tot = (
                        ((n_n32_inter + n32_idx) if is_up != Int32(0) else n32_idx)
                        if cutlass.const_expr(self.gated)
                        else n32_idx
                    )
                    base_n32 = w1_base_e + Int64(n32_tot) * sb64_stride
                    a0, a1, a2, a3 = _n32k64_dec_int8_dispatch(
                        base_n32,
                        s_x_s8,
                        s_pair,
                        k_start,
                        k_step,
                        n_k64,
                        n_k32,
                        lane,
                        rate,
                        l2_policy,
                        self.use_noalloc,
                        self.lut_entries,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                    )
                a0 = a0 + b33_shfl_xor_i32(a0, 1)
                a0 = a0 + b33_shfl_xor_i32(a0, 2)
                a1 = a1 + b33_shfl_xor_i32(a1, 1)
                a1 = a1 + b33_shfl_xor_i32(a1, 2)
                a2 = a2 + b33_shfl_xor_i32(a2, 1)
                a2 = a2 + b33_shfl_xor_i32(a2, 2)
                a3 = a3 + b33_shfl_xor_i32(a3, 1)
                a3 = a3 + b33_shfl_xor_i32(a3, 2)
                if t_in_4 == Int32(0):
                    b3_st_shared_i32(
                        s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))), a0
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))),
                        a1,
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))),
                        a2,
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))),
                        a3,
                    )
                cute.arch.sync_threads()
                if tid < Int32(32):
                    col = n32_idx * Int32(32) + tid
                    if col < Int32(self.inter):
                        rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                        if cutlass.const_expr(self.gated):
                            rsu = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(self.inter + col) * Int64(2)
                            )
                            g_i32 = b3_ld_shared_i32(
                                s_part + Uint32(tid << Int32(2))
                            ) + b3_ld_shared_i32(
                                s_part + Uint32((Int32(32) + tid) << Int32(2))
                            )
                            u_i32 = b3_ld_shared_i32(
                                s_part + Uint32((Int32(64) + tid) << Int32(2))
                            ) + b3_ld_shared_i32(
                                s_part + Uint32((Int32(96) + tid) << Int32(2))
                            )
                            g = b33_cvt_f32_s32(g_i32) * act_sc * rsg
                            u = b33_cvt_f32_s32(u_i32) * act_sc * rsu
                            act_v = b3_act_gated(g, u, self.activation, self.clamp_scale)
                        else:
                            g_i32 = (
                                b3_ld_shared_i32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            )
                            g = b33_cvt_f32_s32(g_i32) * act_sc * rsg
                            act_v = b3_act_ungated(g, self.activation, self.clamp_scale)
                        b3_st_global_f16_from_f32(
                            act_route_base + Int64(col) * Int64(2), act_v
                        )
                cute.arch.sync_threads()
                rep = rep + Int32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33DecW1N16SplitKInt8Kernel:
    """Split-K grid_z (2x/4x) HYB-INT8 DecW1 emitting exact Int32 partial sums (0-ULP associativity!)."""

    max_rregcount = 64

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 8,
        hidden: int = 5120,
        inter: int = 1152,
        gated: bool = True,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.gated = bool(gated)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_splitk_ptr: cute.Pointer,
        n_routes: Int32,
        n_rep: Int32,
        split_k: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32((self.inter + 31) // 32) // n_rep
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            lut_ptr,
            packed_a_ptr,
            topk_ids_ptr,
            d_splitk_ptr,
            n_rep,
            split_k,
        ).launch(grid=(grid_x, n_routes, split_k), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_splitk_ptr: cute.Pointer,
        n_rep: Int32,
        split_k: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        x_u32 = self.hidden // 4
        smem = cute.arch.alloc_smem(
            Uint32, dec_w1_int8_smem_u32(self.hidden, self.lut_entries), alignment=16
        )
        s_x_s8 = shared_ptr_to_u32(smem)
        s_part = s_x_s8 + Uint32(x_u32 * 4)
        s_pair = s_part + Uint32(128 * 4)

        bidx, bidy, bidz = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        kz = Int32(bidz)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        planes = Int64(2 if self.gated else 1)
        out_base = (
            Int64(d_splitk_ptr.toint())
            + (
                (Int64(route) * Int64(split_k) + Int64(kz))
                * planes
                * Int64(self.inter)
            )
            * Int64(4)
        )
        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            rep = Int32(0)
            while rep < n_rep:
                n32_idx = bidx_i * n_rep + rep
                if tid < Int32(32):
                    col = n32_idx * Int32(32) + tid
                    if col < Int32(self.inter):
                        b3_st_global_i32(out_base + Int64(col) * Int64(4), Int32(0))
                        if cutlass.const_expr(self.gated):
                            b3_st_global_i32(
                                out_base + Int64(self.inter + col) * Int64(4), Int32(0)
                            )
                rep = rep + Int32(1)
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, lut_row, tid, 128, self.lut_entries
            )
            tok = route // Int32(self.topk)
            a_base = Int64(packed_a_ptr.toint()) + Int64(tok) * Int64(self.hidden)
            n_v4 = self.hidden // 16
            for it in cutlass.range_constexpr((n_v4 + 127) // 128):
                idx = Int32(it * 128) + tid
                if idx < Int32(n_v4):
                    q0, q1, q2, q3 = b33_ld_nc_v4_u32(a_base + Int64(idx) * Int64(16))
                    b33_st_shared_v4_u32(
                        s_x_s8 + Uint32(idx << Int32(4)), q0, q1, q2, q3
                    )
            cute.arch.sync_threads()

            e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
            w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
            is_up = (warp >> Int32(1)) if cutlass.const_expr(self.gated) else Int32(0)
            k_base_step = Int32(2) if cutlass.const_expr(self.gated) else Int32(4)
            w_k_off = (warp & Int32(1)) if cutlass.const_expr(self.gated) else warp
            k_start_z = kz * k_base_step + w_k_off
            k_step_z = k_base_step * split_k

            n_k32 = Int32(self.hidden // 32)
            n_k64 = Int32((self.hidden + 63) // 64)
            n_n32_inter = Int32((self.inter + 31) // 32)
            sb_stride = Int64(n_k64) * _p8k_sb_bytes_dyn(rate)
            rep = Int32(0)
            while rep < n_rep:
                n32_idx = bidx_i * n_rep + rep
                a0 = Int32(0)
                a1 = Int32(0)
                a2 = Int32(0)
                a3 = Int32(0)
                if n32_idx < n_n32_inter:
                    n32_tot = (
                        ((n_n32_inter + n32_idx) if is_up != Int32(0) else n32_idx)
                        if cutlass.const_expr(self.gated)
                        else n32_idx
                    )
                    base_n32 = w1_base_e + Int64(n32_tot) * sb_stride
                    a0, a1, a2, a3 = _n32k64_dec_int8_dispatch(
                        base_n32,
                        s_x_s8,
                        s_pair,
                        k_start_z,
                        k_step_z,
                        n_k64,
                        n_k32,
                        lane,
                        rate,
                        l2_policy,
                        self.use_noalloc,
                        self.lut_entries,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                    )
                a0 = a0 + b33_shfl_xor_i32(a0, 1)
                a0 = a0 + b33_shfl_xor_i32(a0, 2)
                a1 = a1 + b33_shfl_xor_i32(a1, 1)
                a1 = a1 + b33_shfl_xor_i32(a1, 2)
                a2 = a2 + b33_shfl_xor_i32(a2, 1)
                a2 = a2 + b33_shfl_xor_i32(a2, 2)
                a3 = a3 + b33_shfl_xor_i32(a3, 1)
                a3 = a3 + b33_shfl_xor_i32(a3, 2)
                if t_in_4 == Int32(0):
                    b3_st_shared_i32(
                        s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))), a0
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))),
                        a1,
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))),
                        a2,
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))),
                        a3,
                    )
                cute.arch.sync_threads()
                if tid < Int32(32):
                    col = n32_idx * Int32(32) + tid
                    if col < Int32(self.inter):
                        if cutlass.const_expr(self.gated):
                            g_i32 = b3_ld_shared_i32(
                                s_part + Uint32(tid << Int32(2))
                            ) + b3_ld_shared_i32(
                                s_part + Uint32((Int32(32) + tid) << Int32(2))
                            )
                            u_i32 = b3_ld_shared_i32(
                                s_part + Uint32((Int32(64) + tid) << Int32(2))
                            ) + b3_ld_shared_i32(
                                s_part + Uint32((Int32(96) + tid) << Int32(2))
                            )
                            b3_st_global_i32(out_base + Int64(col) * Int64(4), g_i32)
                            b3_st_global_i32(
                                out_base + Int64(self.inter + col) * Int64(4), u_i32
                            )
                        else:
                            g_i32 = (
                                b3_ld_shared_i32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            )
                            b3_st_global_i32(out_base + Int64(col) * Int64(4), g_i32)
                cute.arch.sync_threads()
                rep = rep + Int32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33DecW1SplitKReduceInt8Kernel:
    """Exact Int32 Split-K reducer + act_scale_a[tok] * row_scale + SwiGLU -> d_act_raw (FP16)."""

    def __init__(
        self,
        *,
        experts: int = 384,
        topk: int = 8,
        inter: int = 1152,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        use_pdl: bool = True,
    ):
        self.experts = int(experts)
        self.topk = int(topk)
        self.inter = int(inter)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def __call__(
        self,
        d_splitk_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        n_routes: Int32,
        split_k: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32((self.inter + 127) // 128)
        self.kernel(
            d_splitk_ptr,
            w1_scales_ptr,
            act_scale_a_ptr,
            topk_ids_ptr,
            d_act_raw_ptr,
            split_k,
        ).launch(grid=(grid_x, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        d_splitk_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        split_k: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        col = Int32(bidx) * Int32(128) + Int32(tidx)
        route = Int32(bidy)
        if col < Int32(self.inter):
            eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
            act_addr = (
                Int64(d_act_raw_ptr.toint())
                + (Int64(route) * Int64(self.inter) + Int64(col)) * Int64(2)
            )
            if eid < Int32(0) or eid >= Int32(self.experts):
                b3_st_global_f16_from_f32(act_addr, Float32(0.0))
            else:
                tok = route // Int32(self.topk)
                act_sc = b3_ld_nc_f32(
                    Int64(act_scale_a_ptr.toint()) + Int64(tok) * Int64(4)
                )
                planes = Int64(2 if self.gated else 1)
                stride_z = planes * Int64(self.inter) * Int64(4)
                r_base = (
                    Int64(d_splitk_ptr.toint())
                    + Int64(route) * Int64(split_k) * stride_z
                )
                rs_base = Int64(w1_scales_ptr.toint()) + Int64(eid) * Int64(
                    (2 if self.gated else 1) * self.inter * 2
                )
                g_sum = Int32(0)
                u_sum = Int32(0)
                z = Int32(0)
                while z < split_k:
                    zp = r_base + Int64(z) * stride_z
                    g_sum = g_sum + b3_ld_nc_i32(zp + Int64(col) * Int64(4))
                    if cutlass.const_expr(self.gated):
                        u_sum = u_sum + b3_ld_nc_i32(
                            zp + Int64(self.inter + col) * Int64(4)
                        )
                    z = z + Int32(1)
                rsg = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                if cutlass.const_expr(self.gated):
                    rsu = b3_ld_nc_f16_as_f32(
                        rs_base + Int64(self.inter + col) * Int64(2)
                    )
                    act_v = b3_act_gated(
                        b33_cvt_f32_s32(g_sum) * act_sc * rsg,
                        b33_cvt_f32_s32(u_sum) * act_sc * rsu,
                        self.activation,
                        self.clamp_scale,
                    )
                else:
                    act_v = b3_act_ungated(
                        b33_cvt_f32_s32(g_sum) * act_sc * rsg,
                        self.activation,
                        self.clamp_scale,
                    )
                b3_st_global_f16_from_f32(act_addr, act_v)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33DecW2FusedH128Int8Kernel:
    """Regime-0 HYB-INT8 Multi-N DecW2: fused H128 + K32_PERM + 4-warp amax + s8 quant -> dp4a.s32.s32."""

    def __init__(
        self,
        *,
        experts: int = 384,
        hidden: int = 5120,
        inter: int = 1152,
        n_tile: int = 32,
        out_is_fp16: bool = True,
        apply_h128: bool = True,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        lut_rms: float = CANONICAL_HYB_INT8_8K_D2_RMS,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 64,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.experts = int(experts)
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.n_tile = int(n_tile)
        self.out_is_fp16 = bool(out_is_fp16)
        self.apply_h128 = bool(apply_h128)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.lut_rms = float(lut_rms)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount) if self.inter <= 2048 else max(int(max_rregcount), 96)

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        n_routes: Int32,
        n_rep: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = Int32((self.hidden + self.n_tile - 1) // self.n_tile) // n_rep
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            lut_ptr,
            d_act_raw_ptr,
            topk_ids_ptr,
            routes_out_ptr,
            n_rep,
        ).launch(grid=(grid_x, n_routes, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_act_raw_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        n_rep: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        x_u32 = self.inter // 4
        smem = cute.arch.alloc_smem(
            Uint32, dec_w2_int8_smem_u32(self.inter, self.lut_entries), alignment=16
        )
        s_x_s8 = shared_ptr_to_u32(smem)
        s_part = s_x_s8 + Uint32(x_u32 * 4)
        s_pair = s_part + Uint32(128 * 4)

        bidx, bidy, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        bidx_i = Int32(bidx)
        route = Int32(bidy)
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        r_in_8 = lane >> Int32(2)
        t_in_4 = lane & Int32(3)
        l2_policy = create_l2_evict_first_policy()

        eid = b3_ld_nc_i32(Int64(topk_ids_ptr.toint()) + Int64(route) * Int64(4))
        if eid < Int32(0) or eid >= Int32(self.experts):
            rep = Int32(0)
            while rep < n_rep:
                n_blk = bidx_i * n_rep + rep
                if tid < Int32(self.n_tile):
                    col = n_blk * Int32(self.n_tile) + tid
                    if col < Int32(self.hidden):
                        if cutlass.const_expr(self.out_is_fp16):
                            b3_st_global_f16_from_f32(
                                Int64(routes_out_ptr.toint())
                                + (Int64(route) * Int64(self.hidden) + Int64(col))
                                * Int64(2),
                                Float32(0.0),
                            )
                        else:
                            b3_st_global_f32(
                                Int64(routes_out_ptr.toint())
                                + (Int64(route) * Int64(self.hidden) + Int64(col))
                                * Int64(4),
                                Float32(0.0),
                            )
                rep = rep + Int32(1)
        else:
            rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(eid)))
            lut_row = rate if cutlass.const_expr(self.per_rate_lut) else Int32(0)
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, lut_row, tid, 128, self.lut_entries
            )
            n_i128 = self.inter // 128
            n_iters = (n_i128 + 3) // 4
            rx = cute.make_rmem_tensor((n_iters * 4,), Float32)
            local_max = Float32(0.0)
            act_base = Int64(d_act_raw_ptr.toint()) + Int64(route) * Int64(
                self.inter * 2
            )
            for bi in cutlass.range_constexpr(n_iters):
                blk = warp + Int32(bi * 4)
                if blk < Int32(n_i128):
                    col = (blk << Int32(7)) + (lane << Int32(2))
                    r0, r1 = b3_ld_nc_v2_u32(act_base + Int64(col) * Int64(2))
                    v0, v1 = b3_unpack_h2_to_f32x2(r0)
                    v2, v3 = b3_unpack_h2_to_f32x2(r1)
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    rx[bi * 4 + 0] = v0
                    rx[bi * 4 + 1] = v1
                    rx[bi * 4 + 2] = v2
                    rx[bi * 4 + 3] = v3
                    bmax = b3_fmax_f32(
                        b3_fmax_f32(b3_fabs_f32(v0), b3_fabs_f32(v1)),
                        b3_fmax_f32(b3_fabs_f32(v2), b3_fabs_f32(v3)),
                    )
                    local_max = b3_fmax_f32(local_max, bmax)

            for sh in cutlass.range_constexpr(5):
                local_max = b3_fmax_f32(local_max, b3_shfl_xor_f32(local_max, 1 << sh))
            if lane == Int32(0):
                b3_st_shared_f32(s_part + Uint32(warp << Int32(2)), local_max)
            cute.arch.sync_threads()

            row_amax = b3_fmax_f32(
                b3_fmax_f32(
                    b3_ld_shared_f32(s_part + Uint32(0)),
                    b3_ld_shared_f32(s_part + Uint32(4)),
                ),
                b3_fmax_f32(
                    b3_ld_shared_f32(s_part + Uint32(8)),
                    b3_ld_shared_f32(s_part + Uint32(12)),
                ),
            )
            safe_amax = b3_fmax_f32(row_amax, Float32(1e-8))
            inv_scale = Float32(127.0) / safe_amax
            act_sc = safe_amax * Float32(1.0 / (127.0 * float(self.lut_rms)))
            for bi in cutlass.range_constexpr(n_iters):
                blk = warp + Int32(bi * 4)
                if blk < Int32(n_i128):
                    col = (blk << Int32(7)) + (lane << Int32(2))
                    q4 = b33_pack_s8x4_rne_f32(
                        rx[bi * 4 + 0],
                        rx[bi * 4 + 1],
                        rx[bi * 4 + 2],
                        rx[bi * 4 + 3],
                        inv_scale,
                    )
                    b3_st_shared_u32(s_x_s8 + Uint32(col), q4)
            cute.arch.sync_threads()

            e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
            w2_base_e = Int64(w2_codes_ptr.toint()) + e_off
            rs_base = Int64(w2_scales_ptr.toint()) + Int64(eid) * Int64(self.hidden * 2)
            n_k32 = Int32(self.inter // 32)
            n_k64 = Int32((self.inter + 63) // 64)
            n_n32_hidden = Int32((self.hidden + 31) // 32)
            sb64_stride = Int64(n_k64) * _p8k_sb_bytes_dyn(rate)
            k_start_4 = (
                warp if cutlass.const_expr(self.n_tile == 32) else (warp & Int32(1))
            )
            k_step_4 = Int32(4) if cutlass.const_expr(self.n_tile == 32) else Int32(2)
            rep = Int32(0)
            while rep < n_rep:
                n_blk = bidx_i * n_rep + rep
                n32_tot = (
                    n_blk
                    if cutlass.const_expr(self.n_tile == 32)
                    else (n_blk * Int32(2) + (warp >> Int32(1)))
                )
                a0 = Int32(0)
                a1 = Int32(0)
                a2 = Int32(0)
                a3 = Int32(0)
                if n32_tot < n_n32_hidden:
                    base_n32 = w2_base_e + Int64(n32_tot) * sb64_stride
                    a0, a1, a2, a3 = _n32k64_dec_int8_dispatch(
                        base_n32,
                        s_x_s8,
                        s_pair,
                        k_start_4,
                        k_step_4,
                        n_k64,
                        n_k32,
                        lane,
                        rate,
                        l2_policy,
                        self.use_noalloc,
                        self.lut_entries,
                        rate_s_bits_packed=self.rate_s_bits_packed,
                    )
                a0 = a0 + b33_shfl_xor_i32(a0, 1)
                a0 = a0 + b33_shfl_xor_i32(a0, 2)
                a1 = a1 + b33_shfl_xor_i32(a1, 1)
                a1 = a1 + b33_shfl_xor_i32(a1, 2)
                a2 = a2 + b33_shfl_xor_i32(a2, 1)
                a2 = a2 + b33_shfl_xor_i32(a2, 2)
                a3 = a3 + b33_shfl_xor_i32(a3, 1)
                a3 = a3 + b33_shfl_xor_i32(a3, 2)
                if t_in_4 == Int32(0):
                    b3_st_shared_i32(
                        s_part + Uint32(((warp * Int32(32) + r_in_8) << Int32(2))), a0
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(8)) << Int32(2))),
                        a1,
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(16)) << Int32(2))),
                        a2,
                    )
                    b3_st_shared_i32(
                        s_part
                        + Uint32(((warp * Int32(32) + r_in_8 + Int32(24)) << Int32(2))),
                        a3,
                    )
                cute.arch.sync_threads()
                if cutlass.const_expr(self.n_tile == 32):
                    if tid < Int32(32):
                        col = n_blk * Int32(32) + tid
                        if col < Int32(self.hidden):
                            rs = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                            sum_i32 = (
                                b3_ld_shared_i32(s_part + Uint32(tid << Int32(2)))
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(32) + tid) << Int32(2))
                                )
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(64) + tid) << Int32(2))
                                )
                                + b3_ld_shared_i32(
                                    s_part + Uint32((Int32(96) + tid) << Int32(2))
                                )
                            )
                            val = b33_cvt_f32_s32(sum_i32) * act_sc * rs
                            if cutlass.const_expr(self.out_is_fp16):
                                b3_st_global_f16_from_f32(
                                    Int64(routes_out_ptr.toint())
                                    + (Int64(route) * Int64(self.hidden) + Int64(col))
                                    * Int64(2),
                                    val,
                                )
                            else:
                                b3_st_global_f32(
                                    Int64(routes_out_ptr.toint())
                                    + (Int64(route) * Int64(self.hidden) + Int64(col))
                                    * Int64(4),
                                    val,
                                )
                else:
                    if tid < Int32(64):
                        half_n = tid >> Int32(5)
                        r_loc = tid & Int32(31)
                        col = n_blk * Int32(64) + tid
                        if col < Int32(self.hidden):
                            rs = b3_ld_nc_f16_as_f32(rs_base + Int64(col) * Int64(2))
                            sum_i32 = b3_ld_shared_i32(
                                s_part
                                + Uint32(((half_n * Int32(64) + r_loc) << Int32(2)))
                            ) + b3_ld_shared_i32(
                                s_part
                                + Uint32(
                                    (
                                        (half_n * Int32(64) + Int32(32) + r_loc)
                                        << Int32(2)
                                    )
                                )
                            )
                            val = b33_cvt_f32_s32(sum_i32) * act_sc * rs
                            if cutlass.const_expr(self.out_is_fp16):
                                b3_st_global_f16_from_f32(
                                    Int64(routes_out_ptr.toint())
                                    + (Int64(route) * Int64(self.hidden) + Int64(col))
                                    * Int64(2),
                                    val,
                                )
                            else:
                                b3_st_global_f32(
                                    Int64(routes_out_ptr.toint())
                                    + (Int64(route) * Int64(self.hidden) + Int64(col))
                                    * Int64(4),
                                    val,
                                )
                cute.arch.sync_threads()
                rep = rep + Int32(1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 3. REGIME 1 (mma...s32.s8.s8.s32, ZERO s_sfa): M16W1 (4W/8W) + M16W2
# =============================================================================


@cute.jit
def _m16_stage_a_tok_s8(
    s_a: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    hidden: cutlass.Constexpr[int],
):
    """128T cp.async.cg swizzled A staging for s8 MMA (ZERO s_sfa!)."""
    r = tid >> Int32(3)
    c = tid & Int32(7)
    c_swz = (c ^ (r & Int32(7))) << Int32(4)
    dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
    tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
    if tok >= Int32(0):
        b3_cp_async_16b_cg(
            dst_a,
            packed_a_i64
            + Int64(tok) * Int64(hidden)
            + Int64((k128 << Int32(7)) + (c << Int32(4))),
        )
    else:
        b3_cp_async_16b_cg_zfill0(dst_a, packed_a_i64)
    b3_cp_async_commit()


@cute.jit
def _m16_stage_a_tok_s8_256(
    s_a: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    hidden: cutlass.Constexpr[int],
):
    """256T cp.async.cg swizzled A staging for s8 MMA (ZERO s_sfa!)."""
    if tid < Int32(128):
        r = tid >> Int32(3)
        c = tid & Int32(7)
        c_swz = (c ^ (r & Int32(7))) << Int32(4)
        dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            b3_cp_async_16b_cg(
                dst_a,
                packed_a_i64
                + Int64(tok) * Int64(hidden)
                + Int64((k128 << Int32(7)) + (c << Int32(4))),
            )
        else:
            b3_cp_async_16b_cg_zfill0(dst_a, packed_a_i64)
    b3_cp_async_commit()


@cute.jit
def _m16_stage_a_inter_s8(
    s_a: Uint32,
    inter_a_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    inter: cutlass.Constexpr[int],
):
    """128T cp.async.cg swizzled intermediate s8 staging for M16W2 (ZERO s_sfa!)."""
    r = tid >> Int32(3)
    c = tid & Int32(7)
    c_swz = (c ^ (r & Int32(7))) << Int32(4)
    dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
    if r < t_cnt:
        b3_cp_async_16b_cg(
            dst_a,
            inter_a_i64
            + Int64(t_off + r) * Int64(inter)
            + Int64((k128 << Int32(7)) + (c << Int32(4))),
        )
    else:
        b3_cp_async_16b_cg_zfill0(dst_a, inter_a_i64)
    b3_cp_async_commit()


@cute.jit
def _n32k64_m16_w1_4w_int8_kloop(
    g_acc,
    u_acc,
    w1_base_e: Int64,
    w_n16_g0: Int32,
    w_n16_u0: Int32,
    s_a: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    gated: cutlass.Constexpr[bool] = True,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    use_fullsign_lut: cutlass.Constexpr[bool] = False,
):
    n_k128_c = Int32((hidden + 127) // 128)
    n_k64 = Int32((hidden + 63) // 64)
    n_k32 = Int32(hidden // 32)
    sb64 = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step_r = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step_r & 1) != 0 else 0
    n32_g = w_n16_g0 >> Int32(1)
    n32_u = w_n16_u0 >> Int32(1)
    exact_k128 = (int(hidden) % 128) == 0
    n_n32_lim = (
        Int32((w_n16_u0 - w_n16_g0) >> Int32(1))
        if cutlass.const_expr(gated)
        else Int32(1 << 20)
    )
    valid_n = (
        (n32_g < n_n32_lim) if cutlass.const_expr(gated) else (n32_g >= Int32(0))
    )
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128_c:
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < n_k128_c:
            _m16_stage_a_tok_s8(
                s_a, s_tok, packed_a_i64, tid, nxt, k128 + Int32(1), hidden
            )
        if k128 + Int32(1) < n_k128_c:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        for half in cutlass.range_constexpr(2):
            k64 = (k128 << Int32(1)) + Int32(half)
            if (cutlass.const_expr(exact_k128) or (k64 < n_k64)) and valid_n:
                ks0 = half * 2
                ks1 = half * 2 + 1
                k32_b = (k64 << Int32(1)) + Int32(1)
                # Fire BOTH Gate and Up LDG.E.128 back-to-back BEFORE shfl.idx halo blocks!
                sbg = w1_base_e + (Int64(n32_g) * Int64(n_k64) + Int64(k64)) * sb64
                raw_g = bvt33_ldg_n32k64_raw(sbg, lane, rate, l2_policy, use_noalloc, False)
                if cutlass.const_expr(gated):
                    sbu = w1_base_e + (Int64(n32_u) * Int64(n_k64) + Int64(k64)) * sb64
                    raw_u = bvt33_ldg_n32k64_raw(sbu, lane, rate, l2_policy, use_noalloc, False)
                slg_a, slg_b = bvt33_halo_n32k64_const(raw_g, lane, rate)
                # ks0: load a0..a3 ONCE and reuse across BOTH Gate and Up MMAs!
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a
                    + Uint32(
                        (stg * Int32(16 * 128))
                        + (ld_r * Int32(128))
                        + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                    )
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(slg_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(slg_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(slg_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(slg_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_g = b33_mma_4x_s8(
                    g_acc[0], g_acc[1], g_acc[2], g_acc[3],
                    g_acc[4], g_acc[5], g_acc[6], g_acc[7],
                    g_acc[8], g_acc[9], g_acc[10], g_acc[11],
                    g_acc[12], g_acc[13], g_acc[14], g_acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    g_acc[ii] = out_g[ii]
                if cutlass.const_expr(gated):
                    slu_a, slu_b = bvt33_halo_n32k64_const(raw_u, lane, rate)
                    if cutlass.const_expr(use_fullsign_lut):
                        b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        b00, b01 = bvt33_unpack_n32k64_s8_ni(slu_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_ni(slu_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_ni(slu_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_ni(slu_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    out_u = b33_mma_4x_s8(
                        u_acc[0], u_acc[1], u_acc[2], u_acc[3],
                        u_acc[4], u_acc[5], u_acc[6], u_acc[7],
                        u_acc[8], u_acc[9], u_acc[10], u_acc[11],
                        u_acc[12], u_acc[13], u_acc[14], u_acc[15],
                        a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                    )
                    for ii in cutlass.range_constexpr(16):
                        u_acc[ii] = out_u[ii]
                # ks1: load a0..a3 ONCE and reuse across BOTH Gate and Up MMAs!
                if cutlass.const_expr(exact_k128) or (k32_b < n_k32):
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    if cutlass.const_expr(use_fullsign_lut):
                        b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        b00, b01 = bvt33_unpack_n32k64_s8_ni(slg_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_ni(slg_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_ni(slg_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_ni(slg_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    out_g = b33_mma_4x_s8(
                        g_acc[0], g_acc[1], g_acc[2], g_acc[3],
                        g_acc[4], g_acc[5], g_acc[6], g_acc[7],
                        g_acc[8], g_acc[9], g_acc[10], g_acc[11],
                        g_acc[12], g_acc[13], g_acc[14], g_acc[15],
                        a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                    )
                    for ii in cutlass.range_constexpr(16):
                        g_acc[ii] = out_g[ii]
                    if cutlass.const_expr(gated):
                        if cutlass.const_expr(use_fullsign_lut):
                            b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            b00, b01 = bvt33_unpack_n32k64_s8_ni(slu_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b10, b11 = bvt33_unpack_n32k64_s8_ni(slu_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b20, b21 = bvt33_unpack_n32k64_s8_ni(slu_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b30, b31 = bvt33_unpack_n32k64_s8_ni(slu_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        out_u = b33_mma_4x_s8(
                            u_acc[0], u_acc[1], u_acc[2], u_acc[3],
                            u_acc[4], u_acc[5], u_acc[6], u_acc[7],
                            u_acc[8], u_acc[9], u_acc[10], u_acc[11],
                            u_acc[12], u_acc[13], u_acc[14], u_acc[15],
                            a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                        )
                        for ii in cutlass.range_constexpr(16):
                            u_acc[ii] = out_u[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt33M16W1Fused4WarpInt8Kernel:
    """4-warp (128T) HYB-INT8 M16W1: s8 MMA -> act_scale_a * rs -> SwiGLU -> H128 -> K32_PERM -> FP16."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_fp16_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            act_scale_a_ptr,
            d_sorted_tok_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            d_inter_fp16_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_fp16_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(
            Uint32, M16_W1_4W_INT8_BASE_SMEM_U32 + (self.lut_entries // 2), alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_tok = s_a + Uint32(6144)
        s_asc = s_tok + Uint32(64)
        s_task = s_asc + Uint32(64)
        s_pair = s_task + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 128, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        l2_policy = Uint64(0)

        n_n128 = Int32((self.inter + 127) // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        packed_a_i64 = Int64(packed_a_ptr.toint())
        cute.arch.sync_threads()

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                b3_st_shared_i32(
                    s_task, b3_atomic_add_global_i32(meta_i64 + Int64(4), Int32(1))
                )
            cute.arch.sync_threads()
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                t_idx = task // n_n128
                n128_i = task - t_idx * n_n128
                eid = b3_ld_nc_i32(
                    Int64(d_tile_eid_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_off = b3_ld_nc_i32(
                    Int64(d_tile_off_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_cnt = b3_ld_nc_i32(
                    Int64(d_tile_cnt_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
                e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
                if tid < Int32(16):
                    tk = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_tok_ptr.toint())
                            + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_tok + Uint32(tid << Int32(2)), tk)
                    asc = (
                        b3_ld_nc_f32(Int64(act_scale_a_ptr.toint()) + Int64(tk) * Int64(4))
                        if tk >= Int32(0)
                        else Float32(0.0)
                    )
                    b3_st_shared_f32(s_asc + Uint32(tid << Int32(2)), asc)
                if cutlass.const_expr(self.per_rate_lut):
                    if rate != loaded_rate:
                        bvt33_load_codebook_smem_v4_n(
                            s_pair, lut_ptr, rate, tid, 128, self.lut_entries
                        )
                        loaded_rate = rate
                cute.arch.sync_threads()

                g_acc = cute.make_rmem_tensor((16,), Int32)
                u_acc = cute.make_rmem_tensor((16,), Int32)
                for ii in cutlass.range_constexpr(16):
                    g_acc[ii] = Int32(0)
                    u_acc[ii] = Int32(0)
                _m16_stage_a_tok_s8(
                    s_a, s_tok, packed_a_i64, tid, Int32(0), Int32(0), self.hidden
                )
                w_n16_g0 = n128_i * Int32(8) + warp * Int32(2)
                w_n16_u0 = Int32(self.inter // 16) + w_n16_g0
                w1_base_e = Int64(w1_codes_ptr.toint()) + e_off

                if rate == Int32(0):
                    _n32k64_m16_w1_4w_int8_kloop(g_acc, u_acc, w1_base_e, w_n16_g0, w_n16_u0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 0, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(1):
                    _n32k64_m16_w1_4w_int8_kloop(g_acc, u_acc, w1_base_e, w_n16_g0, w_n16_u0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 1, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(3):
                    _n32k64_m16_w1_4w_int8_kloop(g_acc, u_acc, w1_base_e, w_n16_g0, w_n16_u0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 3, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(5):
                    _n32k64_m16_w1_4w_int8_kloop(g_acc, u_acc, w1_base_e, w_n16_g0, w_n16_u0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 5, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(6):
                    _n32k64_m16_w1_4w_int8_kloop(g_acc, u_acc, w1_base_e, w_n16_g0, w_n16_u0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 6, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(7):
                    _n32k64_m16_w1_4w_int8_kloop(g_acc, u_acc, w1_base_e, w_n16_g0, w_n16_u0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 7, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed)
                cute.arch.sync_threads()

                c_base = warp * Int32(32) + t_id * Int32(2)
                r0 = g_id
                r1 = g_id + Int32(8)
                asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                rsg_base = Int64(w1_scales_ptr.toint()) + (
                    Int64(eid)
                    * Int64(2 * self.inter if cutlass.const_expr(self.gated) else self.inter)
                    + Int64(n128_i << Int32(7))
                ) * Int64(2)
                rsu_base = rsg_base + Int64(self.inter * 2)
                for ni in cutlass.range_constexpr(4):
                    c = c_base + Int32(ni * 8)
                    sg0 = b3_ld_nc_f16_as_f32(rsg_base + Int64(c) * Int64(2))
                    sg1 = b3_ld_nc_f16_as_f32(rsg_base + Int64(c + Int32(1)) * Int64(2))
                    if cutlass.const_expr(self.gated):
                        su0 = b3_ld_nc_f16_as_f32(rsu_base + Int64(c) * Int64(2))
                        su1 = b3_ld_nc_f16_as_f32(
                            rsu_base + Int64(c + Int32(1)) * Int64(2)
                        )
                        h_r0 = b3_pack_f32x2_to_h2(
                            b3_act_gated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 0]) * asc0 * sg0,
                                b33_cvt_f32_s32(u_acc[ni * 4 + 0]) * asc0 * su0,
                                self.activation,
                                self.clamp_scale,
                            ),
                            b3_act_gated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 1]) * asc0 * sg1,
                                b33_cvt_f32_s32(u_acc[ni * 4 + 1]) * asc0 * su1,
                                self.activation,
                                self.clamp_scale,
                            ),
                        )
                        h_r1 = b3_pack_f32x2_to_h2(
                            b3_act_gated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 2]) * asc1 * sg0,
                                b33_cvt_f32_s32(u_acc[ni * 4 + 2]) * asc1 * su0,
                                self.activation,
                                self.clamp_scale,
                            ),
                            b3_act_gated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 3]) * asc1 * sg1,
                                b33_cvt_f32_s32(u_acc[ni * 4 + 3]) * asc1 * su1,
                                self.activation,
                                self.clamp_scale,
                            ),
                        )
                    else:
                        h_r0 = b3_pack_f32x2_to_h2(
                            b3_act_ungated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 0]) * asc0 * sg0,
                                self.activation,
                                self.clamp_scale,
                            ),
                            b3_act_ungated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 1]) * asc0 * sg1,
                                self.activation,
                                self.clamp_scale,
                            ),
                        )
                        h_r1 = b3_pack_f32x2_to_h2(
                            b3_act_ungated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 2]) * asc1 * sg0,
                                self.activation,
                                self.clamp_scale,
                            ),
                            b3_act_ungated(
                                b33_cvt_f32_s32(g_acc[ni * 4 + 3]) * asc1 * sg1,
                                self.activation,
                                self.clamp_scale,
                            ),
                        )
                    b3_st_shared_u32(
                        s_a + Uint32((r0 * Int32(128) + c) * Int32(2)), h_r0
                    )
                    b3_st_shared_u32(
                        s_a + Uint32((r1 * Int32(128) + c) * Int32(2)), h_r1
                    )
                cute.arch.sync_threads()

                rr = warp
                while rr < t_cnt:
                    srow = Int64(t_off + rr)
                    col = lane << Int32(2)
                    p0, p1 = b3_ld_shared_v2_u32(
                        s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    v0, v1 = b3_unpack_h2_to_f32x2(p0)
                    v2, v3 = b3_unpack_h2_to_f32x2(p1)
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    b3_st_global_v2_u32(
                        Int64(d_inter_fp16_ptr.toint())
                        + (
                            srow * Int64(self.inter)
                            + Int64((n128_i << Int32(7)) + col)
                        )
                        * Int64(2),
                        b3_pack_f32x2_to_h2(v0, v1),
                        b3_pack_f32x2_to_h2(v2, v3),
                    )
                    rr = rr + Int32(4)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()



@cute.jit
def _n32k64_m16_w1_8w_int8_kloop(
    acc,
    w1_base_e: Int64,
    w_n16_0: Int32,
    s_a: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    use_fullsign_lut: cutlass.Constexpr[bool] = False,
):
    n_k128_c = Int32((hidden + 127) // 128)
    n_k64 = Int32((hidden + 63) // 64)
    n_k32 = Int32(hidden // 32)
    sb64 = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step_r = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step_r & 1) != 0 else 0
    n32_0 = w_n16_0 >> Int32(1)
    exact_k128 = (int(hidden) % 128) == 0
    valid_n = (
        (n32_0 < Int32(n_n32_max))
        if cutlass.const_expr(int(n_n32_max) > 0)
        else (n32_0 >= Int32(0))
    )
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128_c:
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < n_k128_c:
            _m16_stage_a_tok_s8_256(
                s_a, s_tok, packed_a_i64, tid, nxt, k128 + Int32(1), hidden
            )
        if k128 + Int32(1) < n_k128_c:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(exact_k128):
            if valid_n:
                k64_0 = k128 << Int32(1)
                k64_1 = k64_0 + Int32(1)
                tp0 = w1_base_e + (Int64(n32_0) * Int64(n_k64) + Int64(k64_0)) * sb64
                tp1 = tp0 + sb64
                # Fire BOTH k64_0 and k64_1 LDG.E.128 back-to-back BEFORE shfl.idx halo blocks!
                # evict_first=False: L1::no_allocate keeps L1 clean while hot experts hit GB202 96 MiB L2!
                raw0 = bvt33_ldg_n32k64_raw(tp0, lane, rate, l2_policy, use_noalloc, False)
                raw1 = bvt33_ldg_n32k64_raw(tp1, lane, rate, l2_policy, use_noalloc, False)
                sl0_a, sl0_b = bvt33_halo_n32k64_const(raw0, lane, rate)
                # half=0, ks=0
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
                    acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
                # half=0, ks=1
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(2) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
                    acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
                # half=1, ks=2 (raw1 already returned during half=0!)
                sl1_a, sl1_b = bvt33_halo_n32k64_const(raw1, lane, rate)
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(4) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
                    acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
                # half=1, ks=3
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(6) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7],
                    acc[8], acc[9], acc[10], acc[11], acc[12], acc[13], acc[14], acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = out_d[ii]
        else:
            for half in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(half)
                if k64 < n_k64 and valid_n:
                    tp = w1_base_e + (Int64(n32_0) * Int64(n_k64) + Int64(k64)) * sb64
                    sl_a, sl_b = bvt33_load_n32k64_const(
                        tp, lane, rate, l2_policy, use_noalloc
                    )
                    ks0 = half * 2
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    if cutlass.const_expr(use_fullsign_lut):
                        b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        b00, b01 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    out_d = b33_mma_4x_s8(
                        acc[0], acc[1], acc[2], acc[3],
                        acc[4], acc[5], acc[6], acc[7],
                        acc[8], acc[9], acc[10], acc[11],
                        acc[12], acc[13], acc[14], acc[15],
                        a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                    )
                    for ii in cutlass.range_constexpr(16):
                        acc[ii] = out_d[ii]
                    ks1 = half * 2 + 1
                    k32_b = (k64 << Int32(1)) + Int32(1)
                    if k32_b < n_k32:
                        a0, a1, a2, a3 = b3_ldmatrix_x4(
                            s_a
                            + Uint32(
                                (stg * Int32(16 * 128))
                                + (ld_r * Int32(128))
                                + (((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                            )
                        )
                        if cutlass.const_expr(use_fullsign_lut):
                            b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            b00, b01 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b10, b11 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b20, b21 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b30, b31 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        out_d = b33_mma_4x_s8(
                            acc[0], acc[1], acc[2], acc[3],
                            acc[4], acc[5], acc[6], acc[7],
                            acc[8], acc[9], acc[10], acc[11],
                            acc[12], acc[13], acc[14], acc[15],
                            a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                        )
                        for ii in cutlass.range_constexpr(16):
                            acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt33M16W1Fused8WarpInt8Kernel:
    """8-warp (256T, 2 CTAs/SM) Gate||Up parallel HYB-INT8 M16W1 with 32 KiB full-sign LUT -> H128 -> K32_PERM -> FP16."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.use_fullsign_lut = self.lut_entries <= 4096

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_fp16_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            act_scale_a_ptr,
            d_sorted_tok_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            d_inter_fp16_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_fp16_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        lut_u32 = (self.lut_entries * 2) if self.use_fullsign_lut else (self.lut_entries // 2)
        smem = cute.arch.alloc_smem(
            Uint32, M16_W1_8W_INT8_BASE_SMEM_U32 + lut_u32, alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_tok = s_a + Uint32(8192)
        s_asc = s_tok + Uint32(64)
        s_task = s_asc + Uint32(64)
        s_pair = s_task + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            if cutlass.const_expr(self.use_fullsign_lut):
                bvt33_load_codebook_smem_v4_s8_fullsign(
                    s_pair, lut_ptr, Int32(0), tid, 256, self.lut_entries
                )
            else:
                bvt33_load_codebook_smem_v4_n(
                    s_pair, lut_ptr, Int32(0), tid, 256, self.lut_entries
                )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        is_up = warp >> Int32(2)
        w_loc = warp & Int32(3)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        l2_policy = Uint64(0)

        n_n128 = Int32((self.inter + 127) // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        packed_a_i64 = Int64(packed_a_ptr.toint())
        cute.arch.sync_threads()

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                b3_st_shared_i32(
                    s_task, b3_atomic_add_global_i32(meta_i64 + Int64(4), Int32(1))
                )
            cute.arch.sync_threads()
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                t_idx = task // n_n128
                n128_i = task - t_idx * n_n128
                eid = b3_ld_nc_i32(
                    Int64(d_tile_eid_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_off = b3_ld_nc_i32(
                    Int64(d_tile_off_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_cnt = b3_ld_nc_i32(
                    Int64(d_tile_cnt_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                rate = Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(eid)))
                e_off = b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(eid) * Int64(8))
                if tid < Int32(16):
                    tk = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_tok_ptr.toint())
                            + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_tok + Uint32(tid << Int32(2)), tk)
                    asc = (
                        b3_ld_nc_f32(Int64(act_scale_a_ptr.toint()) + Int64(tk) * Int64(4))
                        if tk >= Int32(0)
                        else Float32(0.0)
                    )
                    b3_st_shared_f32(s_asc + Uint32(tid << Int32(2)), asc)
                if cutlass.const_expr(self.per_rate_lut):
                    if rate != loaded_rate:
                        if cutlass.const_expr(self.use_fullsign_lut):
                            bvt33_load_codebook_smem_v4_s8_fullsign(
                                s_pair, lut_ptr, rate, tid, 256, self.lut_entries
                            )
                        else:
                            bvt33_load_codebook_smem_v4_n(
                                s_pair, lut_ptr, rate, tid, 256, self.lut_entries
                            )
                        loaded_rate = rate
                cute.arch.sync_threads()

                acc = cute.make_rmem_tensor((16,), Int32)
                for ii in cutlass.range_constexpr(16):
                    acc[ii] = Int32(0)
                _m16_stage_a_tok_s8_256(
                    s_a, s_tok, packed_a_i64, tid, Int32(0), Int32(0), self.hidden
                )
                w_n16_0 = (
                    (Int32(self.inter // 16) if is_up != Int32(0) else Int32(0))
                    + n128_i * Int32(8)
                    + w_loc * Int32(2)
                )
                w1_base_e = Int64(w1_codes_ptr.toint()) + e_off
                n32_lim_8w = 0 if (self.inter % 128) == 0 else ((2 * self.inter) // 32)

                if rate == Int32(0):
                    _n32k64_m16_w1_8w_int8_kloop(acc, w1_base_e, w_n16_0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 0, self.use_noalloc, self.lut_entries, n32_lim_8w, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                elif rate == Int32(1):
                    _n32k64_m16_w1_8w_int8_kloop(acc, w1_base_e, w_n16_0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 1, self.use_noalloc, self.lut_entries, n32_lim_8w, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                elif rate == Int32(3):
                    _n32k64_m16_w1_8w_int8_kloop(acc, w1_base_e, w_n16_0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 3, self.use_noalloc, self.lut_entries, n32_lim_8w, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                elif rate == Int32(5):
                    _n32k64_m16_w1_8w_int8_kloop(acc, w1_base_e, w_n16_0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 5, self.use_noalloc, self.lut_entries, n32_lim_8w, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                elif rate == Int32(6):
                    _n32k64_m16_w1_8w_int8_kloop(acc, w1_base_e, w_n16_0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 6, self.use_noalloc, self.lut_entries, n32_lim_8w, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                elif rate == Int32(7):
                    _n32k64_m16_w1_8w_int8_kloop(acc, w1_base_e, w_n16_0, s_a, s_tok, s_pair, packed_a_i64, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.hidden, 7, self.use_noalloc, self.lut_entries, n32_lim_8w, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                cute.arch.sync_threads()

                c_base = w_loc * Int32(32) + t_id * Int32(2)
                r0 = g_id
                r1 = g_id + Int32(8)
                asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                rs_base = Int64(w1_scales_ptr.toint()) + (
                    Int64(eid) * Int64(2 * self.inter)
                    + (Int64(self.inter) if is_up != Int32(0) else Int64(0))
                    + Int64(n128_i << Int32(7))
                ) * Int64(2)
                plane_off = Uint32(4096) if is_up != Int32(0) else Uint32(0)
                for ni in cutlass.range_constexpr(4):
                    c = c_base + Int32(ni * 8)
                    s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                    s1 = b3_ld_nc_f16_as_f32(rs_base + Int64(c + Int32(1)) * Int64(2))
                    v0 = b33_cvt_f32_s32(acc[ni * 4 + 0]) * asc0 * s0
                    v1 = b33_cvt_f32_s32(acc[ni * 4 + 1]) * asc0 * s1
                    v2 = b33_cvt_f32_s32(acc[ni * 4 + 2]) * asc1 * s0
                    v3 = b33_cvt_f32_s32(acc[ni * 4 + 3]) * asc1 * s1
                    if is_up == Int32(0):
                        v0 = b3_act_gate(v0, self.activation, self.clamp_scale)
                        v1 = b3_act_gate(v1, self.activation, self.clamp_scale)
                        v2 = b3_act_gate(v2, self.activation, self.clamp_scale)
                        v3 = b3_act_gate(v3, self.activation, self.clamp_scale)
                    else:
                        v0 = b3_act_up(v0, self.clamp_scale, self.activation)
                        v1 = b3_act_up(v1, self.clamp_scale, self.activation)
                        v2 = b3_act_up(v2, self.clamp_scale, self.activation)
                        v3 = b3_act_up(v3, self.clamp_scale, self.activation)
                    b3_st_shared_u32(
                        s_a + plane_off + Uint32((r0 * Int32(128) + c) * Int32(2)),
                        b3_pack_f32x2_to_h2(v0, v1),
                    )
                    b3_st_shared_u32(
                        s_a + plane_off + Uint32((r1 * Int32(128) + c) * Int32(2)),
                        b3_pack_f32x2_to_h2(v2, v3),
                    )
                cute.arch.sync_threads()

                rr = warp
                while rr < t_cnt:
                    srow = Int64(t_off + rr)
                    col = lane << Int32(2)
                    rg0, rg1 = b3_ld_shared_v2_u32(
                        s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    ru0, ru1 = b3_ld_shared_v2_u32(
                        s_a + Uint32(4096) + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    g0, g1 = b3_unpack_h2_to_f32x2(rg0)
                    g2, g3 = b3_unpack_h2_to_f32x2(rg1)
                    u0, u1 = b3_unpack_h2_to_f32x2(ru0)
                    u2, u3 = b3_unpack_h2_to_f32x2(ru1)
                    v0, v1, v2, v3 = g0 * u0, g1 * u1, g2 * u2, g3 * u3
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    b3_st_global_v2_u32(
                        Int64(d_inter_fp16_ptr.toint())
                        + (
                            srow * Int64(self.inter)
                            + Int64((n128_i << Int32(7)) + col)
                        )
                        * Int64(2),
                        b3_pack_f32x2_to_h2(v0, v1),
                        b3_pack_f32x2_to_h2(v2, v3),
                    )
                    rr = rr + Int32(8)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()



@cute.jit
def _m16_stage_a_inter_s8_256(
    s_a: Uint32,
    inter_a_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    tid: Int32,
    stg: Int32,
    k128: Int32,
    inter: cutlass.Constexpr[int],
):
    """256T cp.async.cg swizzled intermediate s8 staging for 8-warp M16W2 (ZERO s_sfa!)."""
    if tid < Int32(128):
        r = tid >> Int32(3)
        c = tid & Int32(7)
        c_swz = (c ^ (r & Int32(7))) << Int32(4)
        dst_a = s_a + Uint32((stg * Int32(16 * 128)) + (r * Int32(128)) + c_swz)
        if r < t_cnt:
            b3_cp_async_16b_cg(
                dst_a,
                inter_a_i64
                + Int64(t_off + r) * Int64(inter)
                + Int64((k128 << Int32(7)) + (c << Int32(4))),
            )
        else:
            b3_cp_async_16b_cg_zfill0(dst_a, inter_a_i64)
    b3_cp_async_commit()


@cute.jit
def _n32k64_m16_w2_int8_kloop(
    d_acc,
    w2_base_e: Int64,
    w_n16_0: Int32,
    s_a: Uint32,
    s_pair: Uint32,
    inter_a_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    tid: Int32,
    lane: Int32,
    ld_r: Int32,
    ld_c_hi: Int32,
    ld_swz: Int32,
    l2_policy: Uint64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    use_fullsign_lut: cutlass.Constexpr[bool] = False,
    is_256t: cutlass.Constexpr[bool] = False,
):
    n_k128_c = Int32((inter + 127) // 128)
    n_k64 = Int32((inter + 63) // 64)
    n_k32 = Int32(inter // 32)
    sb64 = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step_r = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step_r & 1) != 0 else 0
    n32_0 = w_n16_0 >> Int32(1)
    exact_k128 = (int(inter) % 128) == 0
    valid_n = (
        (n32_0 < Int32(n_n32_max))
        if cutlass.const_expr(int(n_n32_max) > 0)
        else (n32_0 >= Int32(0))
    )
    stg = Int32(0)
    k128 = Int32(0)
    while k128 < n_k128_c:
        nxt = Int32(0) if stg == Int32(2) else (stg + Int32(1))
        if k128 + Int32(1) < n_k128_c:
            if cutlass.const_expr(is_256t):
                _m16_stage_a_inter_s8_256(
                    s_a, inter_a_i64, t_off, t_cnt, tid, nxt, k128 + Int32(1), inter
                )
            else:
                _m16_stage_a_inter_s8(
                    s_a, inter_a_i64, t_off, t_cnt, tid, nxt, k128 + Int32(1), inter
                )
        if k128 + Int32(1) < n_k128_c:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        cute.arch.sync_threads()
        if cutlass.const_expr(exact_k128):
            if cutlass.const_expr(int(n_n32_max) == 0) or valid_n:
                k64_0 = k128 << Int32(1)
                tp0 = w2_base_e + (Int64(n32_0) * Int64(n_k64) + Int64(k64_0)) * sb64
                tp1 = tp0 + sb64
                raw0 = bvt33_ldg_n32k64_raw(tp0, lane, rate, l2_policy, use_noalloc, False)
                raw1 = bvt33_ldg_n32k64_raw(tp1, lane, rate, l2_policy, use_noalloc, False)
                sl0_a, sl0_b = bvt33_halo_n32k64_const(raw0, lane, rate)
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(0) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    d_acc[0], d_acc[1], d_acc[2], d_acc[3], d_acc[4], d_acc[5], d_acc[6], d_acc[7],
                    d_acc[8], d_acc[9], d_acc[10], d_acc[11], d_acc[12], d_acc[13], d_acc[14], d_acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(2) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    d_acc[0], d_acc[1], d_acc[2], d_acc[3], d_acc[4], d_acc[5], d_acc[6], d_acc[7],
                    d_acc[8], d_acc[9], d_acc[10], d_acc[11], d_acc[12], d_acc[13], d_acc[14], d_acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
                sl1_a, sl1_b = bvt33_halo_n32k64_const(raw1, lane, rate)
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(4) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    d_acc[0], d_acc[1], d_acc[2], d_acc[3], d_acc[4], d_acc[5], d_acc[6], d_acc[7],
                    d_acc[8], d_acc[9], d_acc[10], d_acc[11], d_acc[12], d_acc[13], d_acc[14], d_acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
                a0, a1, a2, a3 = b3_ldmatrix_x4(
                    s_a + Uint32((stg * Int32(16 * 128)) + (ld_r * Int32(128)) + (((Int32(6) + ld_c_hi) ^ ld_swz) << Int32(4)))
                )
                if cutlass.const_expr(use_fullsign_lut):
                    b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    b00, b01 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b10, b11 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b20, b21 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b30, b31 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                out_d = b33_mma_4x_s8(
                    d_acc[0], d_acc[1], d_acc[2], d_acc[3], d_acc[4], d_acc[5], d_acc[6], d_acc[7],
                    d_acc[8], d_acc[9], d_acc[10], d_acc[11], d_acc[12], d_acc[13], d_acc[14], d_acc[15],
                    a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                )
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = out_d[ii]
        else:
            for half in cutlass.range_constexpr(2):
                k64 = (k128 << Int32(1)) + Int32(half)
                if k64 < n_k64 and valid_n:
                    tp = w2_base_e + (Int64(n32_0) * Int64(n_k64) + Int64(k64)) * sb64
                    sl_a, sl_b = bvt33_load_n32k64_const(
                        tp, lane, rate, l2_policy, use_noalloc
                    )
                    ks0 = half * 2
                    a0, a1, a2, a3 = b3_ldmatrix_x4(
                        s_a
                        + Uint32(
                            (stg * Int32(16 * 128))
                            + (ld_r * Int32(128))
                            + (((Int32(ks0 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                        )
                    )
                    if cutlass.const_expr(use_fullsign_lut):
                        b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        b00, b01 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 0, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b10, b11 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 1, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b20, b21 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 2, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b30, b31 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, 3, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    out_d = b33_mma_4x_s8(
                        d_acc[0], d_acc[1], d_acc[2], d_acc[3],
                        d_acc[4], d_acc[5], d_acc[6], d_acc[7],
                        d_acc[8], d_acc[9], d_acc[10], d_acc[11],
                        d_acc[12], d_acc[13], d_acc[14], d_acc[15],
                        a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                    )
                    for ii in cutlass.range_constexpr(16):
                        d_acc[ii] = out_d[ii]
                    ks1 = half * 2 + 1
                    k32_b = (k64 << Int32(1)) + Int32(1)
                    if k32_b < n_k32:
                        a0, a1, a2, a3 = b3_ldmatrix_x4(
                            s_a
                            + Uint32(
                                (stg * Int32(16 * 128))
                                + (ld_r * Int32(128))
                                + (((Int32(ks1 * 2) + ld_c_hi) ^ ld_swz) << Int32(4))
                            )
                        )
                        if cutlass.const_expr(use_fullsign_lut):
                            b00, b01 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b10, b11 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b20, b21 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b30, b31 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            b00, b01 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 0, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b10, b11 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 1, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b20, b21 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 2, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b30, b31 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, 3, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        out_d = b33_mma_4x_s8(
                            d_acc[0], d_acc[1], d_acc[2], d_acc[3],
                            d_acc[4], d_acc[5], d_acc[6], d_acc[7],
                            d_acc[8], d_acc[9], d_acc[10], d_acc[11],
                            d_acc[12], d_acc[13], d_acc[14], d_acc[15],
                            a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
                        )
                        for ii in cutlass.range_constexpr(16):
                            d_acc[ii] = out_d[ii]
        stg = nxt
        k128 = k128 + Int32(1)


class Bvt33M16W2Int8Kernel:
    """4-warp (128T) persistent HYB-INT8 M16W2: s8 MMA -> act_scale_inter[route] * rs_w2 -> route_output."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        out_is_fp16: bool = True,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.out_is_fp16 = bool(out_is_fp16)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            lut_ptr,
            d_inter_a_ptr,
            act_scale_inter_ptr,
            d_sorted_route_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            routes_out_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        smem = cute.arch.alloc_smem(
            Uint32, M16_W2_INT8_BASE_SMEM_U32 + (self.lut_entries // 2), alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_route = s_a + Uint32(6144)
        s_asc = s_route + Uint32(64)
        s_task = s_asc + Uint32(64)
        s_pair = s_task + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            bvt33_load_codebook_smem_v4_n(
                s_pair, lut_ptr, Int32(0), tid, 128, self.lut_entries
            )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        l2_policy = create_l2_evict_first_policy()

        n_n128 = Int32((self.hidden + 127) // 128)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n128
        ia_i64 = Int64(d_inter_a_ptr.toint())
        act_scale_inter_i64 = Int64(act_scale_inter_ptr.toint())
        cute.arch.sync_threads()

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                b3_st_shared_i32(
                    s_task, b3_atomic_add_global_i32(meta_i64 + Int64(8), Int32(1))
                )
            cute.arch.sync_threads()
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                t_idx = task // n_n128
                n128_i = task - t_idx * n_n128
                eid = b3_ld_nc_i32(
                    Int64(d_tile_eid_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_off = b3_ld_nc_i32(
                    Int64(d_tile_off_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_cnt = b3_ld_nc_i32(
                    Int64(d_tile_cnt_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(eid)))
                e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
                if tid < Int32(16):
                    rt = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_route_ptr.toint())
                            + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_route + Uint32(tid << Int32(2)), rt)
                    asc = (
                        b3_ld_nc_f32(
                            act_scale_inter_i64 + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Float32(0.0)
                    )
                    b3_st_shared_f32(s_asc + Uint32(tid << Int32(2)), asc)
                if cutlass.const_expr(self.per_rate_lut):
                    if rate != loaded_rate:
                        bvt33_load_codebook_smem_v4_n(
                            s_pair, lut_ptr, rate, tid, 128, self.lut_entries
                        )
                        loaded_rate = rate
                cute.arch.sync_threads()

                d_acc = cute.make_rmem_tensor((16,), Int32)
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = Int32(0)
                _m16_stage_a_inter_s8(
                    s_a, ia_i64, t_off, t_cnt, tid, Int32(0), Int32(0), self.inter
                )
                w_n16_0 = n128_i * Int32(8) + warp * Int32(2)
                w2_base_e = Int64(w2_codes_ptr.toint()) + e_off
                n32_lim_w2 = 0 if (self.hidden % 128) == 0 else (self.hidden // 32)

                if rate == Int32(0):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 0, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(1):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 1, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(3):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 3, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(5):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 5, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(6):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 6, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed)
                elif rate == Int32(7):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 7, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed)
                cute.arch.sync_threads()

                rs_base = Int64(w2_scales_ptr.toint()) + (
                    Int64(eid) * Int64(self.hidden) + Int64(n128_i << Int32(7))
                ) * Int64(2)
                cb = warp * Int32(32) + t_id * Int32(2)
                r0 = g_id
                r1 = g_id + Int32(8)
                asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                if cutlass.const_expr(self.out_is_fp16):
                    for ni in cutlass.range_constexpr(4):
                        c = cb + Int32(ni * 8)
                        s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(c + Int32(1)) * Int64(2)
                        )
                        b3_st_shared_u32(
                            s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                            b3_pack_f32x2_to_h2(
                                b33_cvt_f32_s32(d_acc[ni * 4 + 0]) * asc0 * s0,
                                b33_cvt_f32_s32(d_acc[ni * 4 + 1]) * asc0 * s1,
                            ),
                        )
                        b3_st_shared_u32(
                            s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                            b3_pack_f32x2_to_h2(
                                b33_cvt_f32_s32(d_acc[ni * 4 + 2]) * asc1 * s0,
                                b33_cvt_f32_s32(d_acc[ni * 4 + 3]) * asc1 * s1,
                            ),
                        )
                    cute.arch.sync_threads()
                    ro_i64 = Int64(routes_out_ptr.toint())
                    rr = warp
                    while rr < t_cnt:
                        rt = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                        if rt >= Int32(0):
                            v0, v1 = b3_ld_shared_v2_u32(
                                s_a
                                + Uint32(
                                    (rr * Int32(128) + (lane << Int32(2))) * Int32(2)
                                )
                            )
                            b3_st_global_v2_u32(
                                ro_i64
                                + (
                                    Int64(rt) * Int64(self.hidden)
                                    + Int64((n128_i << Int32(7)) + (lane << Int32(2)))
                                )
                                * Int64(2),
                                v0,
                                v1,
                            )
                        rr = rr + Int32(4)
                else:
                    ro_i64 = Int64(routes_out_ptr.toint())
                    rt0 = b3_ld_shared_i32(s_route + Uint32(r0 << Int32(2)))
                    rt1 = b3_ld_shared_i32(s_route + Uint32(r1 << Int32(2)))
                    col0 = (n128_i << Int32(7)) + cb
                    for ni in cutlass.range_constexpr(4):
                        c = cb + Int32(ni * 8)
                        s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                        s1 = b3_ld_nc_f16_as_f32(
                            rs_base + Int64(c + Int32(1)) * Int64(2)
                        )
                        if rt0 >= Int32(0):
                            b3_st_global_v2_f32(
                                ro_i64
                                + (
                                    Int64(rt0) * Int64(self.hidden)
                                    + Int64(col0 + Int32(ni * 8))
                                )
                                * Int64(4),
                                b33_cvt_f32_s32(d_acc[ni * 4 + 0]) * asc0 * s0,
                                b33_cvt_f32_s32(d_acc[ni * 4 + 1]) * asc0 * s1,
                            )
                        if rt1 >= Int32(0):
                            b3_st_global_v2_f32(
                                ro_i64
                                + (
                                    Int64(rt1) * Int64(self.hidden)
                                    + Int64(col0 + Int32(ni * 8))
                                )
                                * Int64(4),
                                b33_cvt_f32_s32(d_acc[ni * 4 + 2]) * asc1 * s0,
                                b33_cvt_f32_s32(d_acc[ni * 4 + 3]) * asc1 * s1,
                            )
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class Bvt33M16W2_8WInt8Kernel:
    """8-warp (256T, 2 CTAs/SM, N256) persistent HYB-INT8 M16W2 with 32 KiB full-sign LUT & 16B coalesced stores."""

    max_rregcount = 128

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        out_is_fp16: bool = True,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 128,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.out_is_fp16 = bool(out_is_fp16)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.use_fullsign_lut = self.lut_entries <= 4096

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            lut_ptr,
            d_inter_a_ptr,
            act_scale_inter_ptr,
            d_sorted_route_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            routes_out_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        routes_out_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        lut_u32 = (self.lut_entries * 2) if self.use_fullsign_lut else (self.lut_entries // 2)
        smem = cute.arch.alloc_smem(
            Uint32, M16_W2_8W_INT8_BASE_SMEM_U32 + lut_u32, alignment=16
        )
        s_a = shared_ptr_to_u32(smem)  # 8192 B (6144 B 3-stage s_a in K-loop; 8192 B 16x256 FP16 in epilogue!)
        s_route = s_a + Uint32(8192)
        s_asc = s_route + Uint32(64)
        s_task = s_asc + Uint32(64)
        s_pair = s_task + Uint32(16)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            if cutlass.const_expr(self.use_fullsign_lut):
                bvt33_load_codebook_smem_v4_s8_fullsign(
                    s_pair, lut_ptr, Int32(0), tid, 256, self.lut_entries
                )
            else:
                bvt33_load_codebook_smem_v4_n(
                    s_pair, lut_ptr, Int32(0), tid, 256, self.lut_entries
                )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        ld_swz = ld_r & Int32(7)
        l2_policy = create_l2_evict_first_policy()

        n_n256 = Int32((self.hidden + 255) // 256)
        meta_i64 = Int64(d_meta_ptr.toint())
        total_tasks = b3_ld_nc_i32(meta_i64) * n_n256
        ia_i64 = Int64(d_inter_a_ptr.toint())
        act_scale_inter_i64 = Int64(act_scale_inter_ptr.toint())
        cute.arch.sync_threads()

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                b3_st_shared_i32(
                    s_task, b3_atomic_add_global_i32(meta_i64 + Int64(8), Int32(1))
                )
            cute.arch.sync_threads()
            task = b3_ld_shared_i32(s_task)
            if task >= total_tasks:
                keep_going = Int32(0)
            else:
                t_idx = task // n_n256
                n256_i = task - t_idx * n_n256
                eid = b3_ld_nc_i32(
                    Int64(d_tile_eid_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_off = b3_ld_nc_i32(
                    Int64(d_tile_off_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                t_cnt = b3_ld_nc_i32(
                    Int64(d_tile_cnt_ptr.toint()) + Int64(t_idx) * Int64(4)
                )
                rate = Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(eid)))
                e_off = b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(eid) * Int64(8))
                if tid < Int32(16):
                    rt = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_route_ptr.toint())
                            + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_route + Uint32(tid << Int32(2)), rt)
                    asc = (
                        b3_ld_nc_f32(
                            act_scale_inter_i64 + Int64(t_off + tid) * Int64(4)
                        )
                        if tid < t_cnt
                        else Float32(0.0)
                    )
                    b3_st_shared_f32(s_asc + Uint32(tid << Int32(2)), asc)
                if cutlass.const_expr(self.per_rate_lut):
                    if rate != loaded_rate:
                        if cutlass.const_expr(self.use_fullsign_lut):
                            bvt33_load_codebook_smem_v4_s8_fullsign(
                                s_pair, lut_ptr, rate, tid, 256, self.lut_entries
                            )
                        else:
                            bvt33_load_codebook_smem_v4_n(
                                s_pair, lut_ptr, rate, tid, 256, self.lut_entries
                            )
                        loaded_rate = rate
                cute.arch.sync_threads()

                d_acc = cute.make_rmem_tensor((16,), Int32)
                for ii in cutlass.range_constexpr(16):
                    d_acc[ii] = Int32(0)
                _m16_stage_a_inter_s8_256(
                    s_a, ia_i64, t_off, t_cnt, tid, Int32(0), Int32(0), self.inter
                )
                w_n16_0 = n256_i * Int32(16) + warp * Int32(2)
                w2_base_e = Int64(w2_codes_ptr.toint()) + e_off
                n32_lim_w2 = 0 if (self.hidden % 256) == 0 else (self.hidden // 32)

                if rate == Int32(0):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 0, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut, is_256t=True)
                elif rate == Int32(1):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 1, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut, is_256t=True)
                elif rate == Int32(3):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 3, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut, is_256t=True)
                elif rate == Int32(5):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 5, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut, is_256t=True)
                elif rate == Int32(6):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 6, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut, is_256t=True)
                elif rate == Int32(7):
                    _n32k64_m16_w2_int8_kloop(d_acc, w2_base_e, w_n16_0, s_a, s_pair, ia_i64, t_off, t_cnt, tid, lane, ld_r, ld_c_hi, ld_swz, l2_policy, self.inter, 7, self.use_noalloc, self.lut_entries, n32_lim_w2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut, is_256t=True)
                cute.arch.sync_threads()

                col_base = n256_i << Int32(8)
                rs_base = Int64(w2_scales_ptr.toint()) + (
                    Int64(eid) * Int64(self.hidden) + Int64(col_base)
                ) * Int64(2)
                cb = warp * Int32(32) + t_id * Int32(2)
                r0 = g_id
                r1 = g_id + Int32(8)
                asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                exact_h256 = (self.hidden % 256) == 0
                if cutlass.const_expr(self.out_is_fp16):
                    if cutlass.const_expr(exact_h256) or (col_base + warp * Int32(32) < Int32(self.hidden)):
                        for ni in cutlass.range_constexpr(4):
                            c = cb + Int32(ni * 8)
                            s0, s1 = b3_unpack_h2_to_f32x2(
                                b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                            )
                            b3_st_shared_u32(
                                s_a + Uint32((r0 * Int32(256) + c) * Int32(2)),
                                b3_pack_f32x2_to_h2(
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 0]) * asc0 * s0,
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 1]) * asc0 * s1,
                                ),
                            )
                            b3_st_shared_u32(
                                s_a + Uint32((r1 * Int32(256) + c) * Int32(2)),
                                b3_pack_f32x2_to_h2(
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 2]) * asc1 * s0,
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 3]) * asc1 * s1,
                                ),
                            )
                    cute.arch.sync_threads()
                    ro_i64 = Int64(routes_out_ptr.toint())
                    rr = warp
                    while rr < t_cnt:
                        rt = b3_ld_shared_i32(s_route + Uint32(rr << Int32(2)))
                        if rt >= Int32(0):
                            c_loc = lane << Int32(3)
                            g_col = col_base + c_loc
                            if cutlass.const_expr(exact_h256) or (g_col < Int32(self.hidden)):
                                s_off = Uint32((rr * Int32(256) + c_loc) * Int32(2))
                                v0, v1 = b3_ld_shared_v2_u32(s_a + s_off)
                                v2, v3 = b3_ld_shared_v2_u32(s_a + s_off + Uint32(8))
                                b3_st_global_v4_u32(
                                    ro_i64
                                    + (Int64(rt) * Int64(self.hidden) + Int64(g_col))
                                    * Int64(2),
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                )
                        rr = rr + Int32(8)
                else:
                    ro_i64 = Int64(routes_out_ptr.toint())
                    rt0 = b3_ld_shared_i32(s_route + Uint32(r0 << Int32(2)))
                    rt1 = b3_ld_shared_i32(s_route + Uint32(r1 << Int32(2)))
                    if cutlass.const_expr(exact_h256) or (col_base + warp * Int32(32) < Int32(self.hidden)):
                        for ni in cutlass.range_constexpr(4):
                            c = cb + Int32(ni * 8)
                            s0 = b3_ld_nc_f16_as_f32(rs_base + Int64(c) * Int64(2))
                            s1 = b3_ld_nc_f16_as_f32(
                                rs_base + Int64(c + Int32(1)) * Int64(2)
                            )
                            if rt0 >= Int32(0):
                                b3_st_global_v2_f32(
                                    ro_i64
                                    + (Int64(rt0) * Int64(self.hidden) + Int64(col_base + c))
                                    * Int64(4),
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 0]) * asc0 * s0,
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 1]) * asc0 * s1,
                                )
                            if rt1 >= Int32(0):
                                b3_st_global_v2_f32(
                                    ro_i64
                                    + (Int64(rt1) * Int64(self.hidden) + Int64(col_base + c))
                                    * Int64(4),
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 2]) * asc1 * s0,
                                    b33_cvt_f32_s32(d_acc[ni * 4 + 3]) * asc1 * s1,
                                )
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


# =============================================================================
# 4. REGIME 2 (Prefill Warp-Specialized, mma...s32.s8.s8.s32): WsFc1 + WsFc2
# =============================================================================


@cute.jit
def _int8_fc1_stage_a_4p(
    s_a: Uint32,
    s_tok: Uint32,
    packed_a_i64: Int64,
    ptid: Int32,
    a_stg: Int32,
    k32: Int32,
    is_m64: Int32,
    hidden: cutlass.Constexpr[int],
):
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 32))
    if is_m64 != Int32(0):
        r = ptid >> Int32(1)
        c = ptid & Int32(1)
        swz = (r >> Int32(2)) & Int32(1)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            a_src = (
                packed_a_i64
                + Int64(tok) * Int64(hidden)
                + Int64(k32 << Int32(5))
                + Int64(c << Int32(4))
            )
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))), a_src
            )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))),
                packed_a_i64,
            )
    else:
        r = ptid
        swz = (r >> Int32(2)) & Int32(1)
        tok = b3_ld_shared_i32(s_tok + Uint32(r << Int32(2)))
        if tok >= Int32(0):
            a_src = packed_a_i64 + Int64(tok) * Int64(hidden) + Int64(k32 << Int32(5))
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                a_src,
            )
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                a_src + Int64(16),
            )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                packed_a_i64,
            )
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                packed_a_i64,
            )
    b3_cp_async_commit()


@cute.jit
def _int8_fc1_prod_1plane_rate(
    w1_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    is_m64: Int32,
    s_a: Uint32,
    s_b_plane: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    exact_n128: cutlass.Constexpr[bool] = False,
    use_fullsign_lut: cutlass.Constexpr[bool] = False,
    stage_a: cutlass.Constexpr[bool] = True,
    n_n32_lim: Int32 = Int32(0),
):
    """Single-plane producer for adaptive 8P+4C M64 WsFc1 with k64+1 raw-LDG double-buffering."""
    n_k32 = Int32(hidden // 32)
    n8_0 = pwarp * Int32(4)
    sb64_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step & 1) != 0 else 0
    n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
    n32_p = (n16_base >> Int32(1)) + pwarp
    valid_n = (n32_p < n_n32_lim) if cutlass.const_expr(not exact_n128) else (n32_p >= Int32(0))
    n_k64 = Int32((hidden + 63) // 64)
    row_base = (
        w1_base_e
        + Int64(n32_p if (cutlass.const_expr(exact_n128) or valid_n) else Int32(0))
        * Int64(n_k64)
        * sb64_bytes
    )
    # Peel k64=0 raw LDG (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
    cur_buf = cute.make_rmem_tensor((n_words,), Uint32)
    raw0 = bvt33_ldg_n32k64_raw(row_base, lane, rate, l2_policy, use_noalloc, False)
    for wi in cutlass.range_constexpr(n_words):
        cur_buf[wi] = raw0[wi]

    k64 = Int32(0)
    while k64 < n_k64:
        k32_a = k64 << Int32(1)
        k32_b = k32_a + Int32(1)
        raw_cur = tuple(cur_buf[wi] for wi in range(n_words))
        # Issue k64+1 LDG.E.128 BEFORE bar_sync(3) & unpack -> hides 100% of Cold-L2 GDDR7 latency!
        if k64 + Int32(1) < n_k64:
            raw_nxt = bvt33_ldg_n32k64_raw(
                row_base + Int64(k64 + Int32(1)) * sb64_bytes,
                lane,
                rate,
                l2_policy,
                use_noalloc,
                False,
            )
            for wi in cutlass.range_constexpr(n_words):
                cur_buf[wi] = raw_nxt[wi]
        # ks = 0 (k32_a, b_stg = 0)
        if k32_a >= Int32(2):
            b3_bar_sync(3, 384)
        if cutlass.const_expr(stage_a):
            if k32_a + Int32(1) < n_k32:
                _int8_fc1_stage_a_4p(
                    s_a, s_tok, packed_a_i64, ptid, (k32_a + Int32(1)) & Int32(3), k32_a + Int32(1), is_m64, hidden
                )
        b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
        sl_a, sl_b = bvt33_halo_n32k64_const(raw_cur, lane, rate)
        if cutlass.const_expr(exact_n128) or valid_n:
            for ni in cutlass.range_constexpr(4):
                if cutlass.const_expr(use_fullsign_lut):
                    p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    p0, p1 = bvt33_unpack_n32k64_s8_ni(sl_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                b33_st_shared_v2_u32(s_b_plane + b_off0 + Uint32(ni * 256), p0, p1)
        else:
            for ni in cutlass.range_constexpr(4):
                b33_st_shared_v2_u32(s_b_plane + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0))
        if cutlass.const_expr(stage_a):
            if k32_a + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
        b3_bar_arrive(1, 384)
        # ks = 1 (k32_b, b_stg = 1)
        if k32_b < n_k32:
            if k32_b >= Int32(2):
                b3_bar_sync(4, 384)
            if cutlass.const_expr(stage_a):
                if k32_b + Int32(1) < n_k32:
                    _int8_fc1_stage_a_4p(
                        s_a, s_tok, packed_a_i64, ptid, (k32_b + Int32(1)) & Int32(3), k32_b + Int32(1), is_m64, hidden
                    )
            b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            if cutlass.const_expr(exact_n128) or valid_n:
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(sl_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_b_plane + b_off1 + Uint32(ni * 256), p0, p1)
            else:
                for ni in cutlass.range_constexpr(4):
                    b33_st_shared_v2_u32(s_b_plane + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0))
            if cutlass.const_expr(stage_a):
                if k32_b + Int32(1) < n_k32:
                    b3_cp_async_wait(1)
                else:
                    b3_cp_async_wait(0)
            b3_bar_arrive(2, 384)
        k64 = k64 + Int32(1)


@cute.jit
def _int8_fc1_prod_loop_rate(
    w1_base_e: Int64,
    n16_g_base: Int32,
    n16_u_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    is_m64: Int32,
    s_a: Uint32,
    s_bg: Uint32,
    s_bu: Uint32,
    s_tok: Uint32,
    s_pair: Uint32,
    packed_a_i64: Int64,
    l2_policy: Uint64,
    hidden: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    gated: cutlass.Constexpr[bool] = True,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    exact_n128: cutlass.Constexpr[bool] = False,
    use_fullsign_lut: cutlass.Constexpr[bool] = False,
):
    n_k32 = Int32(hidden // 32)
    n8_0 = pwarp * Int32(4)
    sb64_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step & 1) != 0 else 0
    n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
    n32_g = (n16_g_base >> Int32(1)) + pwarp
    n32_u = (n16_u_base >> Int32(1)) + pwarp
    n_n32_lim = (n16_u_base - n16_g_base) >> Int32(1)
    valid_n = (
        (n32_g < n_n32_lim) if cutlass.const_expr(gated) else (n32_g >= Int32(0))
    )
    n_k64 = Int32((hidden + 63) // 64)
    row_g = (
        w1_base_e
        + Int64(n32_g if (cutlass.const_expr(exact_n128) or valid_n) else Int32(0))
        * Int64(n_k64)
        * sb64_bytes
    )
    row_u = (
        w1_base_e
        + Int64(n32_u if (cutlass.const_expr(exact_n128) or valid_n) else Int32(0))
        * Int64(n_k64)
        * sb64_bytes
    )
    # Peel k64=0 raw LDGs (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
    cur_g = cute.make_rmem_tensor((n_words,), Uint32)
    cur_u = cute.make_rmem_tensor((n_words,), Uint32)
    raw_g0 = bvt33_ldg_n32k64_raw(row_g, lane, rate, l2_policy, use_noalloc, False)
    for wi in cutlass.range_constexpr(n_words):
        cur_g[wi] = raw_g0[wi]
    if cutlass.const_expr(gated):
        raw_u0 = bvt33_ldg_n32k64_raw(row_u, lane, rate, l2_policy, use_noalloc, False)
        for wi in cutlass.range_constexpr(n_words):
            cur_u[wi] = raw_u0[wi]

    k64 = Int32(0)
    while k64 < n_k64:
        k32_a = k64 << Int32(1)
        k32_b = k32_a + Int32(1)
        raw_g = tuple(cur_g[wi] for wi in range(n_words))
        raw_u = tuple(cur_u[wi] for wi in range(n_words))
        # Issue k64+1 Gate & Up LDG.E.128 BEFORE bar_sync(3) & unpack -> hides 100% of GDDR7 latency!
        if k64 + Int32(1) < n_k64:
            nxt_off = Int64(k64 + Int32(1)) * sb64_bytes
            ng = bvt33_ldg_n32k64_raw(row_g + nxt_off, lane, rate, l2_policy, use_noalloc, False)
            for wi in cutlass.range_constexpr(n_words):
                cur_g[wi] = ng[wi]
            if cutlass.const_expr(gated):
                nu = bvt33_ldg_n32k64_raw(row_u + nxt_off, lane, rate, l2_policy, use_noalloc, False)
                for wi in cutlass.range_constexpr(n_words):
                    cur_u[wi] = nu[wi]
        # ks = 0 (k32_a, b_stg = 0)
        if k32_a >= Int32(2):
            b3_bar_sync(3, 384)
        if k32_a + Int32(1) < n_k32:
            _int8_fc1_stage_a_4p(
                s_a,
                s_tok,
                packed_a_i64,
                ptid,
                (k32_a + Int32(1)) & Int32(3),
                k32_a + Int32(1),
                is_m64,
                hidden,
            )
        b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
        slg_a, slg_b = bvt33_halo_n32k64_const(raw_g, lane, rate)
        if cutlass.const_expr(exact_n128):
            for ni in cutlass.range_constexpr(4):
                if cutlass.const_expr(use_fullsign_lut):
                    p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    p0, p1 = bvt33_unpack_n32k64_s8_ni(slg_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                b33_st_shared_v2_u32(s_bg + b_off0 + Uint32(ni * 256), p0, p1)
            if cutlass.const_expr(gated):
                slu_a, slu_b = bvt33_halo_n32k64_const(raw_u, lane, rate)
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(slu_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_bu + b_off0 + Uint32(ni * 256), p0, p1)
        else:
            if cutlass.const_expr(gated):
                slu_a, slu_b = bvt33_halo_n32k64_const(raw_u, lane, rate)
            if valid_n:
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(slg_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_bg + b_off0 + Uint32(ni * 256), p0, p1)
                if cutlass.const_expr(gated):
                    for ni in cutlass.range_constexpr(4):
                        if cutlass.const_expr(use_fullsign_lut):
                            p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            p0, p1 = bvt33_unpack_n32k64_s8_ni(slu_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b33_st_shared_v2_u32(s_bu + b_off0 + Uint32(ni * 256), p0, p1)
            else:
                for ni in cutlass.range_constexpr(4):
                    b33_st_shared_v2_u32(s_bg + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0))
                    if cutlass.const_expr(gated):
                        b33_st_shared_v2_u32(s_bu + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0))
        if k32_a + Int32(1) < n_k32:
            b3_cp_async_wait(1)
        else:
            b3_cp_async_wait(0)
        b3_bar_arrive(1, 384)
        # ks = 1 (k32_b, b_stg = 1)
        if k32_b < n_k32:
            if k32_b >= Int32(2):
                b3_bar_sync(4, 384)
            if k32_b + Int32(1) < n_k32:
                _int8_fc1_stage_a_4p(
                    s_a,
                    s_tok,
                    packed_a_i64,
                    ptid,
                    (k32_b + Int32(1)) & Int32(3),
                    k32_b + Int32(1),
                    is_m64,
                    hidden,
                )
            b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            if cutlass.const_expr(exact_n128):
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(slg_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_bg + b_off1 + Uint32(ni * 256), p0, p1)
                if cutlass.const_expr(gated):
                    for ni in cutlass.range_constexpr(4):
                        if cutlass.const_expr(use_fullsign_lut):
                            p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            p0, p1 = bvt33_unpack_n32k64_s8_ni(slu_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b33_st_shared_v2_u32(s_bu + b_off1 + Uint32(ni * 256), p0, p1)
            else:
                if valid_n:
                    for ni in cutlass.range_constexpr(4):
                        if cutlass.const_expr(use_fullsign_lut):
                            p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slg_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            p0, p1 = bvt33_unpack_n32k64_s8_ni(slg_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b33_st_shared_v2_u32(s_bg + b_off1 + Uint32(ni * 256), p0, p1)
                    if cutlass.const_expr(gated):
                        for ni in cutlass.range_constexpr(4):
                            if cutlass.const_expr(use_fullsign_lut):
                                p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(slu_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            else:
                                p0, p1 = bvt33_unpack_n32k64_s8_ni(slu_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                            b33_st_shared_v2_u32(s_bu + b_off1 + Uint32(ni * 256), p0, p1)
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(s_bg + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0))
                        if cutlass.const_expr(gated):
                            b33_st_shared_v2_u32(s_bu + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0))
            if k32_b + Int32(1) < n_k32:
                b3_cp_async_wait(1)
            else:
                b3_cp_async_wait(0)
            b3_bar_arrive(2, 384)
        k64 = k64 + Int32(1)


@cute.jit
def _int8_fc1_cons_k32_4m(
    acc,
    s_a: Uint32,
    s_b_plane: Uint32,
    a_cur: Int32,
    b_stg: Int32,
    m_base: Int32,
    n8_base: Int32,
    lane: Int32,
    ld_r_loc: Int32,
    ld_c_hi: Int32,
):
    b_off = Uint32(b_stg * Int32(4096) + ((n8_base * Int32(32) + lane) << Int32(3)))
    b00, b01 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(0 * 256))
    b10, b11 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(1 * 256))
    b20, b21 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(2 * 256))
    b30, b31 = b3_ld_shared_v2_u32(s_b_plane + b_off + Uint32(3 * 256))
    a_stg_base = s_a + Uint32(a_cur * Int32(128 * 32))
    for mi in cutlass.range_constexpr(4):
        mr = m_base + Int32(mi * 16)
        ld_row = mr + ld_r_loc
        swz = (ld_row >> Int32(2)) & Int32(1)
        a0, a1, a2, a3 = b3_ldmatrix_x4(
            a_stg_base + Uint32((ld_row << Int32(5)) + ((ld_c_hi ^ swz) << Int32(4)))
        )
        o = mi * 16
        res = b33_mma_4x_s8(
            acc[o + 0], acc[o + 1], acc[o + 2], acc[o + 3],
            acc[o + 4], acc[o + 5], acc[o + 6], acc[o + 7],
            acc[o + 8], acc[o + 9], acc[o + 10], acc[o + 11],
            acc[o + 12], acc[o + 13], acc[o + 14], acc[o + 15],
            a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


class Bvt33WsFc1M128SiluInt8Kernel:
    """Regime-2 4P+8C (384T) HYB-INT8 WsFc1 -> SwiGLU + H128 + K32_PERM -> d_inter_fp16 (FP16)."""

    max_rregcount = 168

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        apply_h128: bool = True,
        gated: bool = True,
        activation: str = "silu",
        clamp_scale: float = 10.0,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 168,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.apply_h128 = bool(apply_h128)
        self.gated = bool(gated)
        self.activation = str(activation)
        self.clamp_scale = float(clamp_scale)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.use_fullsign_lut = self.lut_entries <= 4096

    @cute.jit
    def __call__(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_fp16_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w1_codes_ptr,
            w1_offs_ptr,
            w1_rates_ptr,
            w1_scales_ptr,
            lut_ptr,
            packed_a_ptr,
            act_scale_a_ptr,
            d_sorted_tok_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            d_inter_fp16_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(384, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w1_codes_ptr: cute.Pointer,
        w1_offs_ptr: cute.Pointer,
        w1_rates_ptr: cute.Pointer,
        w1_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        packed_a_ptr: cute.Pointer,
        act_scale_a_ptr: cute.Pointer,
        d_sorted_tok_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        d_inter_fp16_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        # Union: s_a[16384] + s_bg[8192] + s_bu[8192] = 32768 B (exact 128x128 FP16 epilogue staging!)
        lut_u32 = (self.lut_entries * 2) if self.use_fullsign_lut else (self.lut_entries // 2)
        smem = cute.arch.alloc_smem(
            Uint32, WS_FC1_INT8_BASE_SMEM_U32 + lut_u32, alignment=16
        )
        s_a = shared_ptr_to_u32(smem)
        s_bg = s_a + Uint32(16384)
        s_bu = s_bg + Uint32(8192)
        s_tok = s_bu + Uint32(8192)  # offset 32768 B
        s_asc = s_tok + Uint32(512)  # offset 33280 B
        s_meta = s_asc + Uint32(512)  # offset 33792 B
        s_eoff = s_meta + Uint32(32)  # offset 33824 B
        s_pair = s_eoff + Uint32(16)  # offset 33840 B (16B aligned)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            if cutlass.const_expr(self.use_fullsign_lut):
                bvt33_load_codebook_smem_v4_s8_fullsign(
                    s_pair, lut_ptr, Int32(0), tid, 384, self.lut_entries
                )
            else:
                bvt33_load_codebook_smem_v4_n(
                    s_pair, lut_ptr, Int32(0), tid, 384, self.lut_entries
                )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        g_id = lane >> Int32(2)
        t_id = lane & Int32(3)
        ld_r_loc = lane & Int32(15)
        ld_c_hi = lane >> Int32(4)
        l2_policy = create_l2_evict_first_policy()

        meta_i64 = Int64(d_meta_ptr.toint())
        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24),
                b3_ld_nc_i32(meta_i64) * Int32((self.inter + 127) // 128),
            )
        cute.arch.sync_threads()

        n_k32 = Int32(self.hidden // 32)
        exact_n128_fc1 = (self.inter % 128) == 0

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                tk = b3_atomic_add_global_i32(meta_i64 + Int64(4), Int32(1))
                b3_st_shared_i32(s_meta + Uint32(0), tk)
                if tk < b3_ld_shared_i32(s_meta + Uint32(24)):
                    nn = Int32((self.inter + 127) // 128)
                    ti = tk // nn
                    e = b3_ld_nc_i32(
                        Int64(d_tile_eid_ptr.toint()) + Int64(ti) * Int64(4)
                    )
                    b3_st_shared_i32(s_meta + Uint32(12), tk - ti * nn)
                    b3_st_shared_i32(
                        s_meta + Uint32(4),
                        b3_ld_nc_i32(
                            Int64(d_tile_off_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(
                        s_meta + Uint32(8),
                        b3_ld_nc_i32(
                            Int64(d_tile_cnt_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(s_meta + Uint32(16), e)
                    b3_st_shared_i32(
                        s_meta + Uint32(20),
                        Int32(b3_ld_nc_u8(Int64(w1_rates_ptr.toint()) + Int64(e))),
                    )
                    b3_st_shared_i64(
                        s_eoff,
                        b3_ld_nc_i64(Int64(w1_offs_ptr.toint()) + Int64(e) * Int64(8)),
                    )
            cute.arch.sync_threads()
            if b3_ld_shared_i32(s_meta + Uint32(0)) >= b3_ld_shared_i32(
                s_meta + Uint32(24)
            ):
                keep_going = Int32(0)
            else:
                t_off_m = b3_ld_shared_i32(s_meta + Uint32(4))
                t_cnt_m = b3_ld_shared_i32(s_meta + Uint32(8))
                is_m64 = Int32(1) if t_cnt_m <= Int32(64) else Int32(0)
                if tid < Int32(128):
                    tk = (
                        b3_ld_nc_i32(
                            Int64(d_sorted_tok_ptr.toint())
                            + Int64(t_off_m + tid) * Int64(4)
                        )
                        if tid < t_cnt_m
                        else Int32(-1)
                    )
                    b3_st_shared_i32(s_tok + Uint32(tid << Int32(2)), tk)
                    asc = (
                        b3_ld_nc_f32(Int64(act_scale_a_ptr.toint()) + Int64(tk) * Int64(4))
                        if tk >= Int32(0)
                        else Float32(0.0)
                    )
                    b3_st_shared_f32(s_asc + Uint32(tid << Int32(2)), asc)
                if cutlass.const_expr(self.per_rate_lut):
                    rate_l = b3_ld_shared_i32(s_meta + Uint32(20))
                    if rate_l != loaded_rate:
                        if cutlass.const_expr(self.use_fullsign_lut):
                            bvt33_load_codebook_smem_v4_s8_fullsign(
                                s_pair, lut_ptr, rate_l, tid, 384, self.lut_entries
                            )
                        else:
                            bvt33_load_codebook_smem_v4_n(
                                s_pair, lut_ptr, rate_l, tid, 384, self.lut_entries
                            )
                        loaded_rate = rate_l
                cute.arch.sync_threads()

                if cutlass.const_expr(self.gated) and is_m64 != Int32(0):
                    # Adaptive 8P+4C on M64 tiles (doubles producer unpack+LDG BW, 0 extra regs!):
                    #   warp 4..7  = Gate producers + s_a stagers
                    #   warp 8..11 = Up producers
                    #   warp 0..3  = Gate+Up consumers (g_acc[64] + u_acc[64]) -> fused act_gated into s_a[0..63]
                    if warp >= Int32(4):
                        n128_p = b3_ld_shared_i32(s_meta + Uint32(12))
                        rate_p = b3_ld_shared_i32(s_meta + Uint32(20))
                        w1_base_e = Int64(w1_codes_ptr.toint()) + b3_ld_shared_i64(s_eoff)
                        packed_a_i64 = Int64(packed_a_ptr.toint())
                        n_n32_lim = Int32(self.inter // 32)
                        if warp < Int32(8):
                            ptid = tid - Int32(128)
                            pwarp = warp - Int32(4)
                            n16_g_base = n128_p * Int32(8)
                            _int8_fc1_stage_a_4p(
                                s_a, s_tok, packed_a_i64, ptid, Int32(0), Int32(0), is_m64, self.hidden
                            )
                            if rate_p == Int32(0):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_g_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 0, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=True, n_n32_lim=n_n32_lim)
                            elif rate_p == Int32(1):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_g_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 1, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=True, n_n32_lim=n_n32_lim)
                            elif rate_p == Int32(3):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_g_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 3, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=True, n_n32_lim=n_n32_lim)
                            elif rate_p == Int32(5):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_g_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 5, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=True, n_n32_lim=n_n32_lim)
                            elif rate_p == Int32(6):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_g_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 6, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=True, n_n32_lim=n_n32_lim)
                            elif rate_p == Int32(7):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_g_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 7, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=True, n_n32_lim=n_n32_lim)
                        else:
                            ptid = tid - Int32(256)
                            pwarp = warp - Int32(8)
                            n16_u_base = Int32(self.inter // 16) + n128_p * Int32(8)
                            n_n32_u_lim = Int32((2 * self.inter) // 32)
                            if rate_p == Int32(0):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 0, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=False, n_n32_lim=n_n32_u_lim)
                            elif rate_p == Int32(1):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 1, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=False, n_n32_lim=n_n32_u_lim)
                            elif rate_p == Int32(3):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 3, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=False, n_n32_lim=n_n32_u_lim)
                            elif rate_p == Int32(5):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 5, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=False, n_n32_lim=n_n32_u_lim)
                            elif rate_p == Int32(6):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 6, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=False, n_n32_lim=n_n32_u_lim)
                            elif rate_p == Int32(7):
                                _int8_fc1_prod_1plane_rate(w1_base_e, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 7, self.use_noalloc, self.lut_entries, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut, stage_a=False, n_n32_lim=n_n32_u_lim)
                        b3_bar_arrive(5, 384)
                    else:
                        n_grp = warp
                        n8_base = n_grp * Int32(4)
                        g_acc = cute.make_rmem_tensor((64,), Int32)
                        u_acc = cute.make_rmem_tensor((64,), Int32)
                        for ii in cutlass.range_constexpr(64):
                            g_acc[ii] = Int32(0)
                            u_acc[ii] = Int32(0)
                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = k32 & Int32(3)
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 384)
                            else:
                                b3_bar_sync(2, 384)
                            _int8_fc1_cons_k32_4m(
                                g_acc, s_a, s_bg, a_cur, b_stg, Int32(0), n8_base, lane, ld_r_loc, ld_c_hi
                            )
                            _int8_fc1_cons_k32_4m(
                                u_acc, s_a, s_bu, a_cur, b_stg, Int32(0), n8_base, lane, ld_r_loc, ld_c_hi
                            )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 384)
                                else:
                                    b3_bar_arrive(4, 384)
                            k32 = k32 + Int32(1)
                        b3_bar_sync(5, 384)
                        eid_ep = b3_ld_shared_i32(s_meta + Uint32(16))
                        n128_ep = b3_ld_shared_i32(s_meta + Uint32(12))
                        c_base = n_grp * Int32(32) + t_id * Int32(2)
                        rsg_base = Int64(w1_scales_ptr.toint()) + (
                            Int64(eid_ep) * Int64(2 * self.inter)
                            + Int64(n128_ep << Int32(7))
                        ) * Int64(2)
                        # ni-outer with packed u32 scale loads -> 4 scalar scale regs, 0 spills!
                        for ni in cutlass.range_constexpr(4):
                            c = c_base + Int32(ni * 8)
                            sg0_v, sg1_v = b3_unpack_h2_to_f32x2(
                                b3_ld_nc_u32(rsg_base + Int64(c) * Int64(2))
                            )
                            su0_v, su1_v = b3_unpack_h2_to_f32x2(
                                b3_ld_nc_u32(rsg_base + Int64(c + Int32(self.inter)) * Int64(2))
                            )
                            for mi in cutlass.range_constexpr(4):
                                r0 = Int32(mi * 16) + g_id
                                r1 = r0 + Int32(8)
                                asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                                asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                                o = mi * 16 + ni * 4
                                h_r0 = b3_pack_f32x2_to_h2(
                                    b3_act_gated(
                                        b33_cvt_f32_s32(g_acc[o + 0]) * asc0 * sg0_v,
                                        b33_cvt_f32_s32(u_acc[o + 0]) * asc0 * su0_v,
                                        self.activation,
                                        self.clamp_scale,
                                    ),
                                    b3_act_gated(
                                        b33_cvt_f32_s32(g_acc[o + 1]) * asc0 * sg1_v,
                                        b33_cvt_f32_s32(u_acc[o + 1]) * asc0 * su1_v,
                                        self.activation,
                                        self.clamp_scale,
                                    ),
                                )
                                h_r1 = b3_pack_f32x2_to_h2(
                                    b3_act_gated(
                                        b33_cvt_f32_s32(g_acc[o + 2]) * asc1 * sg0_v,
                                        b33_cvt_f32_s32(u_acc[o + 2]) * asc1 * su0_v,
                                        self.activation,
                                        self.clamp_scale,
                                    ),
                                    b3_act_gated(
                                        b33_cvt_f32_s32(g_acc[o + 3]) * asc1 * sg1_v,
                                        b33_cvt_f32_s32(u_acc[o + 3]) * asc1 * su1_v,
                                        self.activation,
                                        self.clamp_scale,
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    h_r0,
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    h_r1,
                                )
                else:
                    # 4P+8C for M128 (and ungated) tiles
                    if warp >= Int32(8):
                        n128_p = b3_ld_shared_i32(s_meta + Uint32(12))
                        rate_p = b3_ld_shared_i32(s_meta + Uint32(20))
                        ptid = tid - Int32(256)
                        pwarp = warp - Int32(8)
                        w1_base_e = Int64(w1_codes_ptr.toint()) + b3_ld_shared_i64(s_eoff)
                        packed_a_i64 = Int64(packed_a_ptr.toint())
                        n16_g_base = n128_p * Int32(8)
                        n16_u_base = Int32(self.inter // 16) + n16_g_base
                        _int8_fc1_stage_a_4p(
                            s_a, s_tok, packed_a_i64, ptid, Int32(0), Int32(0), is_m64, self.hidden
                        )
                        if rate_p == Int32(0):
                            _int8_fc1_prod_loop_rate(w1_base_e, n16_g_base, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 0, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(1):
                            _int8_fc1_prod_loop_rate(w1_base_e, n16_g_base, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 1, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(3):
                            _int8_fc1_prod_loop_rate(w1_base_e, n16_g_base, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 3, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(5):
                            _int8_fc1_prod_loop_rate(w1_base_e, n16_g_base, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 5, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(6):
                            _int8_fc1_prod_loop_rate(w1_base_e, n16_g_base, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 6, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(7):
                            _int8_fc1_prod_loop_rate(w1_base_e, n16_g_base, n16_u_base, pwarp, ptid, lane, is_m64, s_a, s_bg, s_bu, s_tok, s_pair, packed_a_i64, l2_policy, self.hidden, 7, self.use_noalloc, self.lut_entries, self.gated, rate_s_bits_packed=self.rate_s_bits_packed, exact_n128=exact_n128_fc1, use_fullsign_lut=self.use_fullsign_lut)
                        b3_bar_arrive(5, 384)
                    else:
                        m_grp = warp >> Int32(2)
                        n_grp = warp & Int32(3)
                        m_base = m_grp * Int32(64)
                        n8_base = n_grp * Int32(4)
                        g_acc = cute.make_rmem_tensor((64,), Int32)
                        u_acc = cute.make_rmem_tensor((64,), Int32)
                        for ii in cutlass.range_constexpr(64):
                            g_acc[ii] = Int32(0)
                            u_acc[ii] = Int32(0)
                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = k32 & Int32(3)
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 384)
                            else:
                                b3_bar_sync(2, 384)
                            _int8_fc1_cons_k32_4m(
                                g_acc, s_a, s_bg, a_cur, b_stg, m_base, n8_base, lane, ld_r_loc, ld_c_hi
                            )
                            if cutlass.const_expr(self.gated):
                                _int8_fc1_cons_k32_4m(
                                    u_acc, s_a, s_bu, a_cur, b_stg, m_base, n8_base, lane, ld_r_loc, ld_c_hi
                                )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 384)
                                else:
                                    b3_bar_arrive(4, 384)
                            k32 = k32 + Int32(1)
                        b3_bar_sync(5, 384)
                        eid_ep = b3_ld_shared_i32(s_meta + Uint32(16))
                        n128_ep = b3_ld_shared_i32(s_meta + Uint32(12))
                        c_base = n_grp * Int32(32) + t_id * Int32(2)
                        rsg_base = Int64(w1_scales_ptr.toint()) + (
                            Int64(eid_ep)
                            * Int64(
                                2 * self.inter if cutlass.const_expr(self.gated) else self.inter
                            )
                            + Int64(n128_ep << Int32(7))
                        ) * Int64(2)
                        # ni-outer with packed u32 scale loads -> 4 scalar scale regs, 0 spills!
                        for ni in cutlass.range_constexpr(4):
                            c = c_base + Int32(ni * 8)
                            sg0_v, sg1_v = b3_unpack_h2_to_f32x2(
                                b3_ld_nc_u32(rsg_base + Int64(c) * Int64(2))
                            )
                            if cutlass.const_expr(self.gated):
                                su0_v, su1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rsg_base + Int64(c + Int32(self.inter)) * Int64(2))
                                )
                            for mi in cutlass.range_constexpr(4):
                                r0 = m_base + Int32(mi * 16) + g_id
                                r1 = r0 + Int32(8)
                                asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                                asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                                o = mi * 16 + ni * 4
                                if cutlass.const_expr(self.gated):
                                    h_r0 = b3_pack_f32x2_to_h2(
                                        b3_act_gated(
                                            b33_cvt_f32_s32(g_acc[o + 0]) * asc0 * sg0_v,
                                            b33_cvt_f32_s32(u_acc[o + 0]) * asc0 * su0_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                        b3_act_gated(
                                            b33_cvt_f32_s32(g_acc[o + 1]) * asc0 * sg1_v,
                                            b33_cvt_f32_s32(u_acc[o + 1]) * asc0 * su1_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                    )
                                    h_r1 = b3_pack_f32x2_to_h2(
                                        b3_act_gated(
                                            b33_cvt_f32_s32(g_acc[o + 2]) * asc1 * sg0_v,
                                            b33_cvt_f32_s32(u_acc[o + 2]) * asc1 * su0_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                        b3_act_gated(
                                            b33_cvt_f32_s32(g_acc[o + 3]) * asc1 * sg1_v,
                                            b33_cvt_f32_s32(u_acc[o + 3]) * asc1 * su1_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                    )
                                else:
                                    h_r0 = b3_pack_f32x2_to_h2(
                                        b3_act_ungated(
                                            b33_cvt_f32_s32(g_acc[o + 0]) * asc0 * sg0_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                        b3_act_ungated(
                                            b33_cvt_f32_s32(g_acc[o + 1]) * asc0 * sg1_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                    )
                                    h_r1 = b3_pack_f32x2_to_h2(
                                        b3_act_ungated(
                                            b33_cvt_f32_s32(g_acc[o + 2]) * asc1 * sg0_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                        b3_act_ungated(
                                            b33_cvt_f32_s32(g_acc[o + 3]) * asc1 * sg1_v,
                                            self.activation,
                                            self.clamp_scale,
                                        ),
                                    )
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    h_r0,
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    h_r1,
                                )
                cute.arch.sync_threads()

                t_off_ep = b3_ld_shared_i32(s_meta + Uint32(4))
                t_cnt_ep = b3_ld_shared_i32(s_meta + Uint32(8))
                n128_ep2 = b3_ld_shared_i32(s_meta + Uint32(12))
                inter_fp16_i64 = Int64(d_inter_fp16_ptr.toint())
                rr = warp
                while rr < t_cnt_ep:
                    srow = Int64(t_off_ep + rr)
                    col = lane << Int32(2)
                    r0, r1 = b3_ld_shared_v2_u32(
                        s_a + Uint32((rr * Int32(128) + col) * Int32(2))
                    )
                    v0, v1 = b3_unpack_h2_to_f32x2(r0)
                    v2, v3 = b3_unpack_h2_to_f32x2(r1)
                    if cutlass.const_expr(self.apply_h128):
                        v0, v1, v2, v3 = b3_had128_warp4(v0, v1, v2, v3, lane)
                    v0, v1, v2, v3 = b3_k32_perm_warp4(v0, v1, v2, v3, lane)
                    b3_st_global_v2_u32(
                        inter_fp16_i64
                        + (
                            srow * Int64(self.inter)
                            + Int64((n128_ep2 << Int32(7)) + col)
                        )
                        * Int64(2),
                        b3_pack_f32x2_to_h2(v0, v1),
                        b3_pack_f32x2_to_h2(v2, v3),
                    )
                    rr = rr + Int32(12)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()



@cute.jit
def _int8_fc2_stage_a_m128_2p(
    s_a: Uint32,
    ia_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    ptid: Int32,
    a_stg: Int32,
    k32: Int32,
    inter: cutlass.Constexpr[int],
):
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 32))
    for rj in cutlass.range_constexpr(2):
        r = ptid + Int32(rj * 64)
        swz = (r >> Int32(2)) & Int32(1)
        if r < t_cnt:
            a_src = ia_i64 + Int64(t_off + r) * Int64(inter) + Int64(k32 << Int32(5))
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                a_src,
            )
            b3_cp_async_16b_cg(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                a_src + Int64(16),
            )
        else:
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(0) ^ swz) << Int32(4))),
                ia_i64,
            )
            b3_cp_async_16b_cg_zfill0(
                a_stg_base + Uint32((r << Int32(5)) + ((Int32(1) ^ swz) << Int32(4))),
                ia_i64,
            )
    b3_cp_async_commit()


@cute.jit
def _int8_fc2_stage_a_m64_4p(
    s_a: Uint32,
    ia_i64: Int64,
    t_off: Int32,
    t_cnt: Int32,
    ptid: Int32,
    a_stg: Int32,
    k32: Int32,
    inter: cutlass.Constexpr[int],
):
    a_stg_base = s_a + Uint32(a_stg * Int32(128 * 32))
    r = ptid >> Int32(1)
    c = ptid & Int32(1)
    swz = (r >> Int32(2)) & Int32(1)
    if r < t_cnt:
        a_src = (
            ia_i64
            + Int64(t_off + r) * Int64(inter)
            + Int64(k32 << Int32(5))
            + Int64(c << Int32(4))
        )
        b3_cp_async_16b_cg(
            a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))), a_src
        )
    else:
        b3_cp_async_16b_cg_zfill0(
            a_stg_base + Uint32((r << Int32(5)) + ((c ^ swz) << Int32(4))), ia_i64
        )
    b3_cp_async_commit()


@cute.jit
def _int8_fc2_prod_2p_rate(
    w2_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    t_off: Int32,
    t_cnt: Int32,
    s_a: Uint32,
    s_b: Uint32,
    s_pair: Uint32,
    ia_i64: Int64,
    l2_policy: Uint64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    use_fullsign_lut: cutlass.Constexpr[bool] = False,
):
    n_k32 = Int32(inter // 32)
    n8_0 = pwarp * Int32(8)
    sb64_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step & 1) != 0 else 0
    n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
    n32_0 = (n16_base >> Int32(1)) + pwarp * Int32(2)
    n32_1 = n32_0 + Int32(1)
    exact_n = int(n_n32_max) == 0
    v0 = (
        (n32_0 < Int32(n_n32_max))
        if cutlass.const_expr(not exact_n)
        else (n32_0 >= Int32(0))
    )
    v1 = (
        (n32_1 < Int32(n_n32_max))
        if cutlass.const_expr(not exact_n)
        else (n32_1 >= Int32(0))
    )
    n_k64 = Int32((inter + 63) // 64)
    row0 = (
        w2_base_e
        + Int64(n32_0 if (cutlass.const_expr(exact_n) or v0) else Int32(0))
        * Int64(n_k64)
        * sb64_bytes
    )
    row1 = (
        w2_base_e
        + Int64(n32_1 if (cutlass.const_expr(exact_n) or v1) else Int32(0))
        * Int64(n_k64)
        * sb64_bytes
    )
    # Peel k64=0 raw LDGs (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
    cur0 = cute.make_rmem_tensor((n_words,), Uint32)
    cur1 = cute.make_rmem_tensor((n_words,), Uint32)
    r0_init = bvt33_ldg_n32k64_raw(row0, lane, rate, l2_policy, use_noalloc, False)
    r1_init = bvt33_ldg_n32k64_raw(row1, lane, rate, l2_policy, use_noalloc, False)
    for wi in cutlass.range_constexpr(n_words):
        cur0[wi] = r0_init[wi]
        cur1[wi] = r1_init[wi]

    k64 = Int32(0)
    while k64 < n_k64:
        k32_a = k64 << Int32(1)
        k32_b = k32_a + Int32(1)
        raw0 = tuple(cur0[wi] for wi in range(n_words))
        raw1 = tuple(cur1[wi] for wi in range(n_words))
        # Slot 0 (k32_a): wait for consumer to release slot 0 (s_a[0] & s_b[0])!
        if k32_a >= Int32(2):
            b3_bar_sync(3, 192)
        _int8_fc2_stage_a_m128_2p(
            s_a, ia_i64, t_off, t_cnt, ptid, Int32(0), k32_a, inter
        )
        b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
        sl0_a, sl0_b = bvt33_halo_n32k64_const(raw0, lane, rate)
        if cutlass.const_expr(exact_n):
            for ni in cutlass.range_constexpr(4):
                if cutlass.const_expr(use_fullsign_lut):
                    p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
            sl1_a, sl1_b = bvt33_halo_n32k64_const(raw1, lane, rate)
            for ni in cutlass.range_constexpr(4):
                if cutlass.const_expr(use_fullsign_lut):
                    p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    p0, p1 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                b33_st_shared_v2_u32(s_b + b_off0 + Uint32((4 + ni) * 256), p0, p1)
        else:
            sl1_a, sl1_b = bvt33_halo_n32k64_const(raw1, lane, rate)
            if v0:
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
            else:
                for ni in cutlass.range_constexpr(4):
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0))
            if v1:
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(sl1_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32((4 + ni) * 256), p0, p1)
            else:
                for ni in cutlass.range_constexpr(4):
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32((4 + ni) * 256), Uint32(0), Uint32(0))
        b3_cp_async_wait(0)
        b3_bar_arrive(1, 192)
        # Issue k64+1 LDGs AFTER sl0_a/sl1_a are consumed -> 0 overlap with raw0/raw1 AND hides latency during sl0_b/sl1_b + MMA!
        if k64 + Int32(1) < n_k64:
            nxt_off = Int64(k64 + Int32(1)) * sb64_bytes
            n0 = bvt33_ldg_n32k64_raw(row0 + nxt_off, lane, rate, l2_policy, use_noalloc, False)
            n1 = bvt33_ldg_n32k64_raw(row1 + nxt_off, lane, rate, l2_policy, use_noalloc, False)
            for wi in cutlass.range_constexpr(n_words):
                cur0[wi] = n0[wi]
                cur1[wi] = n1[wi]
        # Slot 1 (k32_b): wait for consumer to release slot 1 (s_a[1] & s_b[1])!
        if k32_b < n_k32:
            if k32_b >= Int32(2):
                b3_bar_sync(4, 192)
            _int8_fc2_stage_a_m128_2p(
                s_a, ia_i64, t_off, t_cnt, ptid, Int32(1), k32_b, inter
            )
            b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            if cutlass.const_expr(exact_n):
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), p0, p1)
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_b + b_off1 + Uint32((4 + ni) * 256), p0, p1)
            else:
                if v0:
                    for ni in cutlass.range_constexpr(4):
                        if cutlass.const_expr(use_fullsign_lut):
                            p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), p0, p1)
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0))
                if v1:
                    for ni in cutlass.range_constexpr(4):
                        if cutlass.const_expr(use_fullsign_lut):
                            p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl1_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            p0, p1 = bvt33_unpack_n32k64_s8_ni(sl1_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32((4 + ni) * 256), p0, p1)
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32((4 + ni) * 256), Uint32(0), Uint32(0))
            b3_cp_async_wait(0)
            b3_bar_arrive(2, 192)
        k64 = k64 + Int32(1)


@cute.jit
def _int8_fc2_prod_4p_rate(
    w2_base_e: Int64,
    n16_base: Int32,
    pwarp: Int32,
    ptid: Int32,
    lane: Int32,
    t_off: Int32,
    t_cnt: Int32,
    s_a: Uint32,
    s_b: Uint32,
    s_pair: Uint32,
    ia_i64: Int64,
    l2_policy: Uint64,
    inter: cutlass.Constexpr[int],
    rate: cutlass.Constexpr[int],
    use_noalloc: cutlass.Constexpr[bool],
    lut_entries: cutlass.Constexpr[int] = 4096,
    n_n32_max: cutlass.Constexpr[int] = 0,
    rate_s_bits_packed: cutlass.Constexpr[int] = N32K64_DEFAULT_SBITS_PACKED,
    use_fullsign_lut: cutlass.Constexpr[bool] = False,
):
    n_k32 = Int32(inter // 32)
    n8_0 = pwarp * Int32(4)
    sb64_bytes = Int64(N32K64_RATE_SB_BYTES[int(rate)])
    k_step = N32K64_RATE_KSTEP[int(rate)]
    bb_hi = 16 if (k_step & 1) != 0 else 0
    n_words = N32K64_RATE_SB_BYTES[int(rate)] // 128
    n32_0 = (n16_base >> Int32(1)) + pwarp
    exact_n = int(n_n32_max) == 0
    v0 = (
        (n32_0 < Int32(n_n32_max))
        if cutlass.const_expr(not exact_n)
        else (n32_0 >= Int32(0))
    )
    n_k64 = Int32((inter + 63) // 64)
    row0 = (
        w2_base_e
        + Int64(n32_0 if (cutlass.const_expr(exact_n) or v0) else Int32(0))
        * Int64(n_k64)
        * sb64_bytes
    )
    # Peel k64=0 raw LDG (evict_first=False: L1::no_allocate, hot experts stay in 96 MiB L2)
    cur0 = cute.make_rmem_tensor((n_words,), Uint32)
    r0_init = bvt33_ldg_n32k64_raw(row0, lane, rate, l2_policy, use_noalloc, False)
    for wi in cutlass.range_constexpr(n_words):
        cur0[wi] = r0_init[wi]

    k64 = Int32(0)
    while k64 < n_k64:
        k32_a = k64 << Int32(1)
        k32_b = k32_a + Int32(1)
        raw0 = tuple(cur0[wi] for wi in range(n_words))
        # Issue k64+1 LDG.E.128 BEFORE bar_sync(3) & unpack!
        if k64 + Int32(1) < n_k64:
            n0 = bvt33_ldg_n32k64_raw(
                row0 + Int64(k64 + Int32(1)) * sb64_bytes, lane, rate, l2_policy, use_noalloc, False
            )
            for wi in cutlass.range_constexpr(n_words):
                cur0[wi] = n0[wi]
        if k32_a >= Int32(2):
            b3_bar_sync(3, 192)
        _int8_fc2_stage_a_m64_4p(
            s_a, ia_i64, t_off, t_cnt, ptid, Int32(0), k32_a, inter
        )
        b_off0 = Uint32((n8_0 * Int32(32) + lane) << Int32(3))
        sl0_a, sl0_b = bvt33_halo_n32k64_const(raw0, lane, rate)
        if cutlass.const_expr(exact_n):
            for ni in cutlass.range_constexpr(4):
                if cutlass.const_expr(use_fullsign_lut):
                    p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                else:
                    p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
        else:
            if v0:
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_a, s_pair, ni, rate, 0, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), p0, p1)
            else:
                for ni in cutlass.range_constexpr(4):
                    b33_st_shared_v2_u32(s_b + b_off0 + Uint32(ni * 256), Uint32(0), Uint32(0))
        b3_cp_async_wait(0)
        b3_bar_arrive(1, 192)
        if k32_b < n_k32:
            if k32_b >= Int32(2):
                b3_bar_sync(4, 192)
            _int8_fc2_stage_a_m64_4p(
                s_a, ia_i64, t_off, t_cnt, ptid, Int32(1), k32_b, inter
            )
            b_off1 = Uint32(4096) + Uint32((n8_0 * Int32(32) + lane) << Int32(3))
            if cutlass.const_expr(exact_n):
                for ni in cutlass.range_constexpr(4):
                    if cutlass.const_expr(use_fullsign_lut):
                        p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    else:
                        p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                    b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), p0, p1)
            else:
                if v0:
                    for ni in cutlass.range_constexpr(4):
                        if cutlass.const_expr(use_fullsign_lut):
                            p0, p1 = bvt33_unpack_n32k64_s8_fullsign_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        else:
                            p0, p1 = bvt33_unpack_n32k64_s8_ni(sl0_b, s_pair, ni, rate, bb_hi, lut_entries, rate_s_bits_packed=rate_s_bits_packed)
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), p0, p1)
                else:
                    for ni in cutlass.range_constexpr(4):
                        b33_st_shared_v2_u32(s_b + b_off1 + Uint32(ni * 256), Uint32(0), Uint32(0))
            b3_cp_async_wait(0)
            b3_bar_arrive(2, 192)
        k64 = k64 + Int32(1)


@cute.jit
def _int8_fc2_cons_k32_8m(
    acc,
    s_a: Uint32,
    s_b: Uint32,
    a_cur: Int32,
    b_stg: Int32,
    n8_base: Int32,
    lane: Int32,
    ld_r_loc: Int32,
    ld_c_hi: Int32,
    m_count: cutlass.Constexpr[int],
    acc_off: cutlass.Constexpr[int],
):
    b_off = Uint32(b_stg * Int32(4096) + ((n8_base * Int32(32) + lane) << Int32(3)))
    b00, b01 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(0 * 256))
    b10, b11 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(1 * 256))
    b20, b21 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(2 * 256))
    b30, b31 = b3_ld_shared_v2_u32(s_b + b_off + Uint32(3 * 256))
    a_stg_base = s_a + Uint32(a_cur * Int32(128 * 32))
    for mi in cutlass.range_constexpr(m_count):
        mr = Int32(mi * 16)
        ld_row = mr + ld_r_loc
        swz = (ld_row >> Int32(2)) & Int32(1)
        a0, a1, a2, a3 = b3_ldmatrix_x4(
            a_stg_base + Uint32((ld_row << Int32(5)) + ((ld_c_hi ^ swz) << Int32(4)))
        )
        o = (acc_off + mi) * 16
        res = b33_mma_4x_s8(
            acc[o + 0], acc[o + 1], acc[o + 2], acc[o + 3],
            acc[o + 4], acc[o + 5], acc[o + 6], acc[o + 7],
            acc[o + 8], acc[o + 9], acc[o + 10], acc[o + 11],
            acc[o + 12], acc[o + 13], acc[o + 14], acc[o + 15],
            a0, a1, a2, a3, b00, b01, b10, b11, b20, b21, b30, b31,
        )
        for ii in cutlass.range_constexpr(16):
            acc[o + ii] = res[ii]
        b3_warp_sched_fence()


class Bvt33WsFc2M128Int8Kernel:
    """Regime-2 6-warp (192T, 2 CTAs/SM) HYB-INT8 WsFc2 -> act_scale_inter * rs_w2 * wt -> red.global.add.f32."""

    max_rregcount = 168

    def __init__(
        self,
        *,
        hidden: int = 5120,
        inter: int = 1152,
        topk: int = 8,
        lut_entries: int = 4096,
        per_rate_lut: bool = False,
        use_noalloc: bool = True,
        use_pdl: bool = True,
        max_rregcount: int = 168,
        rate_s_bits_packed: int = N32K64_DEFAULT_SBITS_PACKED,
    ):
        self.hidden = int(hidden)
        self.inter = int(inter)
        self.topk = int(topk)
        self.lut_entries = int(lut_entries)
        self.per_rate_lut = bool(per_rate_lut)
        self.rate_s_bits_packed = int(rate_s_bits_packed)
        self.use_noalloc = bool(use_noalloc)
        self.use_pdl = bool(use_pdl)
        self.max_rregcount = int(max_rregcount)
        self.use_fullsign_lut = self.lut_entries <= 4096

    @cute.jit
    def __call__(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_topk_weights_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        accum_f32_ptr: cute.Pointer,
        grid_ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            w2_codes_ptr,
            w2_offs_ptr,
            w2_rates_ptr,
            w2_scales_ptr,
            lut_ptr,
            d_inter_a_ptr,
            act_scale_inter_ptr,
            d_sorted_route_ptr,
            d_topk_weights_ptr,
            d_tile_eid_ptr,
            d_tile_off_ptr,
            d_tile_cnt_ptr,
            d_meta_ptr,
            accum_f32_ptr,
        ).launch(grid=(grid_ctas, 1, 1), block=(192, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        w2_codes_ptr: cute.Pointer,
        w2_offs_ptr: cute.Pointer,
        w2_rates_ptr: cute.Pointer,
        w2_scales_ptr: cute.Pointer,
        lut_ptr: cute.Pointer,
        d_inter_a_ptr: cute.Pointer,
        act_scale_inter_ptr: cute.Pointer,
        d_sorted_route_ptr: cute.Pointer,
        d_topk_weights_ptr: cute.Pointer,
        d_tile_eid_ptr: cute.Pointer,
        d_tile_off_ptr: cute.Pointer,
        d_tile_cnt_ptr: cute.Pointer,
        d_meta_ptr: cute.Pointer,
        accum_f32_ptr: cute.Pointer,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        # 2-stage s_a (8192 B) + 2-stage s_b (8192 B) = 16384 B contiguous 64x128 FP16 epilogue staging!
        # + s_meta (32 B) + s_eoff (16 B) + s_asc (256 B, 64 f32) = 16688 B
        # Total = 16688 + 32768 + 1024 (CuTeDSL hdr) = 50480 B (49.30 KiB <= 49.5 KiB -> 2 CTAs/SM!)
        lut_u32 = (self.lut_entries * 2) if self.use_fullsign_lut else (self.lut_entries // 2)
        smem = cute.arch.alloc_smem(
            Uint32, WS_FC2_INT8_BASE_SMEM_U32 + lut_u32, alignment=16
        )
        s_a = shared_ptr_to_u32(smem)  # 0..8191 (2-stage s_a)
        s_b = s_a + Uint32(8192)  # 8192..16383 (2-stage s_b; s_a+s_b = 16384 B epilogue!)
        s_meta = s_b + Uint32(8192)  # 16384..16415 (32 B)
        s_eoff = s_meta + Uint32(32)  # 16416..16431 (16 B)
        s_asc = s_eoff + Uint32(16)  # 16432..16687 (256 B: 64 f32 act_scale_inter!)
        s_pair = s_asc + Uint32(256)  # 16688.. (16B aligned)

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        loaded_rate = Int32(-1)
        if cutlass.const_expr(not self.per_rate_lut):
            if cutlass.const_expr(self.use_fullsign_lut):
                bvt33_load_codebook_smem_v4_s8_fullsign(
                    s_pair, lut_ptr, Int32(0), tid, 192, self.lut_entries
                )
            else:
                bvt33_load_codebook_smem_v4_n(
                    s_pair, lut_ptr, Int32(0), tid, 192, self.lut_entries
                )
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        l2_policy = Uint64(0)

        if tid == Int32(0):
            b3_st_shared_i32(
                s_meta + Uint32(24),
                b3_ld_nc_i32(Int64(d_meta_ptr.toint())) * Int32((self.hidden + 127) // 128),
            )
            # Store n_k32 in unused s_meta+28 so LLVM never unrolls short-K consumer loops (e.g. Kimi I=384)
            b3_st_shared_i32(s_meta + Uint32(28), Int32(self.inter // 32))
        cute.arch.sync_threads()

        n_k32 = b3_ld_shared_i32(s_meta + Uint32(28))
        n32_lim_fc2 = 0 if (self.hidden % 128) == 0 else (self.hidden // 32)

        keep_going = Int32(1)
        while keep_going != Int32(0):
            if tid == Int32(0):
                tk = b3_atomic_add_global_i32(Int64(d_meta_ptr.toint()) + Int64(8), Int32(1))
                b3_st_shared_i32(s_meta + Uint32(0), tk)
                if tk < b3_ld_shared_i32(s_meta + Uint32(24)):
                    nn = Int32((self.hidden + 127) // 128)
                    ti = tk // nn
                    e = b3_ld_nc_i32(
                        Int64(d_tile_eid_ptr.toint()) + Int64(ti) * Int64(4)
                    )
                    b3_st_shared_i32(s_meta + Uint32(12), tk - ti * nn)
                    b3_st_shared_i32(
                        s_meta + Uint32(4),
                        b3_ld_nc_i32(
                            Int64(d_tile_off_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(
                        s_meta + Uint32(8),
                        b3_ld_nc_i32(
                            Int64(d_tile_cnt_ptr.toint()) + Int64(ti) * Int64(4)
                        ),
                    )
                    b3_st_shared_i32(s_meta + Uint32(16), e)
                    b3_st_shared_i32(
                        s_meta + Uint32(20),
                        Int32(b3_ld_nc_u8(Int64(w2_rates_ptr.toint()) + Int64(e))),
                    )
                    b3_st_shared_i64(
                        s_eoff,
                        b3_ld_nc_i64(Int64(w2_offs_ptr.toint()) + Int64(e) * Int64(8)),
                    )
            cute.arch.sync_threads()
            if b3_ld_shared_i32(s_meta + Uint32(0)) >= b3_ld_shared_i32(
                s_meta + Uint32(24)
            ):
                keep_going = Int32(0)
            else:
                t_off_m = b3_ld_shared_i32(s_meta + Uint32(4))
                t_cnt_m = b3_ld_shared_i32(s_meta + Uint32(8))
                is_m64 = Int32(1) if t_cnt_m <= Int32(64) else Int32(0)
                if tid < Int32(64):
                    asc_v = (
                        b3_ld_nc_f32(
                            Int64(act_scale_inter_ptr.toint())
                            + Int64(t_off_m + tid) * Int64(4)
                        )
                        if tid < t_cnt_m
                        else Float32(0.0)
                    )
                    b3_st_shared_f32(s_asc + Uint32(tid << Int32(2)), asc_v)
                if cutlass.const_expr(self.per_rate_lut):
                    rate_l = b3_ld_shared_i32(s_meta + Uint32(20))
                    if rate_l != loaded_rate:
                        if cutlass.const_expr(self.use_fullsign_lut):
                            bvt33_load_codebook_smem_v4_s8_fullsign(
                                s_pair, lut_ptr, rate_l, tid, 192, self.lut_entries
                            )
                        else:
                            bvt33_load_codebook_smem_v4_n(
                                s_pair, lut_ptr, rate_l, tid, 192, self.lut_entries
                            )
                        loaded_rate = rate_l
                cute.arch.sync_threads()

                if is_m64 != Int32(0):
                    if warp >= Int32(2):
                        t_off_p = b3_ld_shared_i32(s_meta + Uint32(4))
                        n128_p = b3_ld_shared_i32(s_meta + Uint32(12))
                        rate_p = b3_ld_shared_i32(s_meta + Uint32(20))
                        ptid = tid - Int32(64)
                        pwarp = warp - Int32(2)
                        ia_i64 = Int64(d_inter_a_ptr.toint())
                        w2_base_e = Int64(w2_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_base = n128_p * Int32(8)
                        if rate_p == Int32(0):
                            _int8_fc2_prod_4p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 0, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(1):
                            _int8_fc2_prod_4p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 1, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(3):
                            _int8_fc2_prod_4p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 3, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(5):
                            _int8_fc2_prod_4p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 5, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(6):
                            _int8_fc2_prod_4p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 6, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(7):
                            _int8_fc2_prod_4p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 7, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        srt_p = Int64(d_sorted_route_ptr.toint())
                        wts_p = Int64(d_topk_weights_ptr.toint())
                        acc_p = Int64(accum_f32_ptr.toint())
                        rr = warp
                        while rr < t_cnt_m:
                            rt = b3_ld_nc_i32(srt_p + Int64(t_off_p + rr) * Int64(4))
                            if rt >= Int32(0):
                                tok = rt // Int32(self.topk)
                                wt = b3_ld_nc_f32(wts_p + Int64(rt) * Int64(4))
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (rr * Int32(128) + (lane << Int32(2)))
                                        * Int32(2)
                                    )
                                )
                                f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                dst = acc_p + (
                                    Int64(tok) * Int64(self.hidden)
                                    + Int64((n128_p << Int32(7)) + (lane << Int32(2)))
                                ) * Int64(4)
                                b33_red_add_v4_f32(dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt)
                            rr = rr + Int32(6)
                    else:
                        acc = cute.make_rmem_tensor((128,), Int32)
                        for ii in cutlass.range_constexpr(128):
                            acc[ii] = Int32(0)
                        n8_base = warp * Int32(8)
                        ld_r_loc = lane & Int32(15)
                        ld_c_hi = lane >> Int32(4)
                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = b_stg
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 192)
                            else:
                                b3_bar_sync(2, 192)
                            _int8_fc2_cons_k32_8m(
                                acc, s_a, s_b, a_cur, b_stg, n8_base, lane, ld_r_loc, ld_c_hi, 4, 0
                            )
                            _int8_fc2_cons_k32_8m(
                                acc, s_a, s_b, a_cur, b_stg, n8_base + Int32(4), lane, ld_r_loc, ld_c_hi, 4, 4
                            )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 192)
                                else:
                                    b3_bar_arrive(4, 192)
                            k32 = k32 + Int32(1)
                        b3_bar_sync(5, 192)
                        g_id = lane >> Int32(2)
                        t_id = lane & Int32(3)
                        n128_c = b3_ld_shared_i32(s_meta + Uint32(12))
                        eid_c = b3_ld_shared_i32(s_meta + Uint32(16))
                        rs_base = Int64(w2_scales_ptr.toint()) + (
                            Int64(eid_c) * Int64(self.hidden)
                            + Int64(n128_c << Int32(7))
                        ) * Int64(2)
                        cb = warp * Int32(64) + t_id * Int32(2)
                        # Zero global asc loads (read s_asc from SMEM) + sched fence -> <=160 regs, 0 spills!
                        for mi in cutlass.range_constexpr(4):
                            r0 = Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                            asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rsa0_v, rsa1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                oa = mi * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[oa + 0]) * asc0 * rsa0_v,
                                        b33_cvt_f32_s32(acc[oa + 1]) * asc0 * rsa1_v,
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[oa + 2]) * asc1 * rsa0_v,
                                        b33_cvt_f32_s32(acc[oa + 3]) * asc1 * rsa1_v,
                                    ),
                                )
                                rsb0_v, rsb1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c + Int32(32)) * Int64(2))
                                )
                                ob = (mi + 4) * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (r0 * Int32(128) + c + Int32(32)) * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[ob + 0]) * asc0 * rsb0_v,
                                        b33_cvt_f32_s32(acc[ob + 1]) * asc0 * rsb1_v,
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a
                                    + Uint32(
                                        (r1 * Int32(128) + c + Int32(32)) * Int32(2)
                                    ),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[ob + 2]) * asc1 * rsb0_v,
                                        b33_cvt_f32_s32(acc[ob + 3]) * asc1 * rsb1_v,
                                    ),
                                )
                            b3_warp_sched_fence()
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 64)
                        t_off_c = b3_ld_shared_i32(s_meta + Uint32(4))
                        t_cnt_c = b3_ld_shared_i32(s_meta + Uint32(8))
                        srt_c = Int64(d_sorted_route_ptr.toint())
                        wts_c = Int64(d_topk_weights_ptr.toint())
                        acc_c = Int64(accum_f32_ptr.toint())
                        rr = warp
                        while rr < t_cnt_c:
                            rt = b3_ld_nc_i32(srt_c + Int64(t_off_c + rr) * Int64(4))
                            if rt >= Int32(0):
                                tok = rt // Int32(self.topk)
                                wt = b3_ld_nc_f32(wts_c + Int64(rt) * Int64(4))
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (rr * Int32(128) + (lane << Int32(2)))
                                        * Int32(2)
                                    )
                                )
                                f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                dst = acc_c + (
                                    Int64(tok) * Int64(self.hidden)
                                    + Int64((n128_c << Int32(7)) + (lane << Int32(2)))
                                ) * Int64(4)
                                b33_red_add_v4_f32(dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt)
                            rr = rr + Int32(6)
                else:
                    if warp >= Int32(4):
                        t_off_p = b3_ld_shared_i32(s_meta + Uint32(4))
                        n128_p = b3_ld_shared_i32(s_meta + Uint32(12))
                        rate_p = b3_ld_shared_i32(s_meta + Uint32(20))
                        ptid = tid - Int32(128)
                        pwarp = warp - Int32(4)
                        ia_i64 = Int64(d_inter_a_ptr.toint())
                        w2_base_e = Int64(w2_codes_ptr.toint()) + b3_ld_shared_i64(
                            s_eoff
                        )
                        n16_base = n128_p * Int32(8)
                        if rate_p == Int32(0):
                            _int8_fc2_prod_2p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 0, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(1):
                            _int8_fc2_prod_2p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 1, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(3):
                            _int8_fc2_prod_2p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 3, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(5):
                            _int8_fc2_prod_2p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 5, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(6):
                            _int8_fc2_prod_2p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 6, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        elif rate_p == Int32(7):
                            _int8_fc2_prod_2p_rate(w2_base_e, n16_base, pwarp, ptid, lane, t_off_p, t_cnt_m, s_a, s_b, s_pair, ia_i64, l2_policy, self.inter, 7, self.use_noalloc, self.lut_entries, n32_lim_fc2, rate_s_bits_packed=self.rate_s_bits_packed, use_fullsign_lut=self.use_fullsign_lut)
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        srt_p = Int64(d_sorted_route_ptr.toint())
                        wts_p = Int64(d_topk_weights_ptr.toint())
                        acc_p = Int64(accum_f32_ptr.toint())
                        rr = warp
                        while rr < Int32(64):
                            rt = b3_ld_nc_i32(srt_p + Int64(t_off_p + rr) * Int64(4))
                            if rt >= Int32(0):
                                tok = rt // Int32(self.topk)
                                wt = b3_ld_nc_f32(wts_p + Int64(rt) * Int64(4))
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (rr * Int32(128) + (lane << Int32(2)))
                                        * Int32(2)
                                    )
                                )
                                f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                dst = acc_p + (
                                    Int64(tok) * Int64(self.hidden)
                                    + Int64((n128_p << Int32(7)) + (lane << Int32(2)))
                                ) * Int64(4)
                                b33_red_add_v4_f32(dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt)
                            rr = rr + Int32(6)
                        b3_bar_arrive(5, 192)
                        b3_bar_sync(6, 192)
                        cnt1 = t_cnt_m - Int32(64)
                        rr = warp
                        while rr < cnt1:
                            rt = b3_ld_nc_i32(
                                srt_p + Int64(t_off_p + Int32(64) + rr) * Int64(4)
                            )
                            if rt >= Int32(0):
                                tok = rt // Int32(self.topk)
                                wt = b3_ld_nc_f32(wts_p + Int64(rt) * Int64(4))
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (rr * Int32(128) + (lane << Int32(2)))
                                        * Int32(2)
                                    )
                                )
                                f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                dst = acc_p + (
                                    Int64(tok) * Int64(self.hidden)
                                    + Int64((n128_p << Int32(7)) + (lane << Int32(2)))
                                ) * Int64(4)
                                b33_red_add_v4_f32(dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt)
                            rr = rr + Int32(6)
                    else:
                        acc = cute.make_rmem_tensor((128,), Int32)
                        for ii in cutlass.range_constexpr(128):
                            acc[ii] = Int32(0)
                        n8_base = warp * Int32(4)
                        ld_r_loc = lane & Int32(15)
                        ld_c_hi = lane >> Int32(4)
                        k32 = Int32(0)
                        while k32 < n_k32:
                            b_stg = k32 & Int32(1)
                            a_cur = b_stg
                            if b_stg == Int32(0):
                                b3_bar_sync(1, 192)
                            else:
                                b3_bar_sync(2, 192)
                            _int8_fc2_cons_k32_8m(
                                acc, s_a, s_b, a_cur, b_stg, n8_base, lane, ld_r_loc, ld_c_hi, 8, 0
                            )
                            if k32 + Int32(2) < n_k32:
                                if b_stg == Int32(0):
                                    b3_bar_arrive(3, 192)
                                else:
                                    b3_bar_arrive(4, 192)
                            k32 = k32 + Int32(1)
                        b3_bar_sync(5, 192)
                        g_id = lane >> Int32(2)
                        t_id = lane & Int32(3)
                        n128_c = b3_ld_shared_i32(s_meta + Uint32(12))
                        eid_c = b3_ld_shared_i32(s_meta + Uint32(16))
                        rs_base = Int64(w2_scales_ptr.toint()) + (
                            Int64(eid_c) * Int64(self.hidden)
                            + Int64(n128_c << Int32(7))
                        ) * Int64(2)
                        cb = warp * Int32(32) + t_id * Int32(2)
                        # First half: rows 0..63 (read s_asc from SMEM + sched fence -> <=160 regs, 0 spills!)
                        for mi in cutlass.range_constexpr(4):
                            r0 = Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                            asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rs0_v, rs1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                o = mi * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[o + 0]) * asc0 * rs0_v,
                                        b33_cvt_f32_s32(acc[o + 1]) * asc0 * rs1_v,
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[o + 2]) * asc1 * rs0_v,
                                        b33_cvt_f32_s32(acc[o + 3]) * asc1 * rs1_v,
                                    ),
                                )
                            b3_warp_sched_fence()
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 128)
                        t_off_c = b3_ld_shared_i32(s_meta + Uint32(4))
                        t_cnt_c = b3_ld_shared_i32(s_meta + Uint32(8))
                        srt_c = Int64(d_sorted_route_ptr.toint())
                        wts_c = Int64(d_topk_weights_ptr.toint())
                        acc_c = Int64(accum_f32_ptr.toint())
                        rr = warp
                        while rr < Int32(64):
                            rt = b3_ld_nc_i32(srt_c + Int64(t_off_c + rr) * Int64(4))
                            if rt >= Int32(0):
                                tok = rt // Int32(self.topk)
                                wt = b3_ld_nc_f32(wts_c + Int64(rt) * Int64(4))
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (rr * Int32(128) + (lane << Int32(2)))
                                        * Int32(2)
                                    )
                                )
                                f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                dst = acc_c + (
                                    Int64(tok) * Int64(self.hidden)
                                    + Int64((n128_c << Int32(7)) + (lane << Int32(2)))
                                ) * Int64(4)
                                b33_red_add_v4_f32(dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt)
                            rr = rr + Int32(6)
                        # Reload s_asc[0..63] with rows 64..127 right before existing bar_sync(5, 192)!
                        if tid < Int32(64):
                            rg = Int32(64) + tid
                            asc2_v = (
                                b3_ld_nc_f32(
                                    Int64(act_scale_inter_ptr.toint())
                                    + Int64(t_off_c + rg) * Int64(4)
                                )
                                if rg < t_cnt_c
                                else Float32(0.0)
                            )
                            b3_st_shared_f32(s_asc + Uint32(tid << Int32(2)), asc2_v)
                        b3_bar_sync(5, 192)
                        # Second half: rows 64..127 (all acc[0..63] are DEAD -> 64+ free regs!)
                        for mi in cutlass.range_constexpr(4):
                            r0 = Int32(mi * 16) + g_id
                            r1 = r0 + Int32(8)
                            asc0 = b3_ld_shared_f32(s_asc + Uint32(r0 << Int32(2)))
                            asc1 = b3_ld_shared_f32(s_asc + Uint32(r1 << Int32(2)))
                            for ni in cutlass.range_constexpr(4):
                                c = cb + Int32(ni * 8)
                                rs0_v, rs1_v = b3_unpack_h2_to_f32x2(
                                    b3_ld_nc_u32(rs_base + Int64(c) * Int64(2))
                                )
                                o = (mi + 4) * 16 + ni * 4
                                b3_st_shared_u32(
                                    s_a + Uint32((r0 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[o + 0]) * asc0 * rs0_v,
                                        b33_cvt_f32_s32(acc[o + 1]) * asc0 * rs1_v,
                                    ),
                                )
                                b3_st_shared_u32(
                                    s_a + Uint32((r1 * Int32(128) + c) * Int32(2)),
                                    b3_pack_f32x2_to_h2(
                                        b33_cvt_f32_s32(acc[o + 2]) * asc1 * rs0_v,
                                        b33_cvt_f32_s32(acc[o + 3]) * asc1 * rs1_v,
                                    ),
                                )
                            b3_warp_sched_fence()
                        b3_bar_arrive(6, 192)
                        b3_bar_sync(7, 128)
                        cnt1 = t_cnt_c - Int32(64)
                        rr = warp
                        while rr < cnt1:
                            rt = b3_ld_nc_i32(
                                srt_c + Int64(t_off_c + Int32(64) + rr) * Int64(4)
                            )
                            if rt >= Int32(0):
                                tok = rt // Int32(self.topk)
                                wt = b3_ld_nc_f32(wts_c + Int64(rt) * Int64(4))
                                v0, v1 = b3_ld_shared_v2_u32(
                                    s_a
                                    + Uint32(
                                        (rr * Int32(128) + (lane << Int32(2)))
                                        * Int32(2)
                                    )
                                )
                                f0, f1 = b3_unpack_h2_to_f32x2(v0)
                                f2, f3 = b3_unpack_h2_to_f32x2(v1)
                                dst = acc_c + (
                                    Int64(tok) * Int64(self.hidden)
                                    + Int64((n128_c << Int32(7)) + (lane << Int32(2)))
                                ) * Int64(4)
                                b33_red_add_v4_f32(dst, f0 * wt, f1 * wt, f2 * wt, f3 * wt)
                            rr = rr + Int32(6)
                cute.arch.sync_threads()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()



__all__ = [
    "M16_W1_4W_INT8_BASE_SMEM_U32",
    "M16_W1_8W_INT8_BASE_SMEM_U32",
    "M16_W2_INT8_BASE_SMEM_U32",
    "M16_W2_8W_INT8_BASE_SMEM_U32",
    "WS_FC1_INT8_BASE_SMEM_U32",
    "WS_FC2_INT8_BASE_SMEM_U32",
    "Bvt33DecW1N16Int8Kernel",
    "Bvt33DecW1N16SplitKInt8Kernel",
    "Bvt33DecW1SplitKReduceInt8Kernel",
    "Bvt33DecW2FusedH128Int8Kernel",
    "Bvt33FinalizePrepAInt8Kernel",
    "Bvt33M16W1Fused4WarpInt8Kernel",
    "Bvt33M16W1Fused8WarpInt8Kernel",
    "Bvt33M16W2Int8Kernel",
    "Bvt33M16W2_8WInt8Kernel",
    "Bvt33PrepAInt8Kernel",
    "Bvt33PrepInterInt8Kernel",
    "Bvt33WsFc1M128SiluInt8Kernel",
    "Bvt33WsFc2M128Int8Kernel",
    "dec_w1_int8_smem_u32",
    "dec_w2_int8_smem_u32",
]
