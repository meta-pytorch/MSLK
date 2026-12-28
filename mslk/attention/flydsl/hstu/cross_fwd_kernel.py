# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FlyDSL kernel for the HSTU cross-attention forward (gfx950).

One workgroup per (sequence, query tile, head), 32 query rows per wave, K/V
streamed through LDS by the generic FlyDSL attention helpers
(``mslk/attention/flydsl/flash_attn_utils.py``). Differences from the generic
varlen kernel, which this forward used before:

- query tiles past their sequence's length run no KV iterations (the grid is
  sized by the longest query sequence);
- the KV padding mask runs only on the tile that crosses the sequence's KV
  length, behind a branch uniform across the workgroup;
- the output accumulator is rescaled only when a row maximum in the wave
  changed (the rescale factor is exactly 1 otherwise);
- the kernel writes the op's ``M`` (base-2 LSE ``[T_q, H]``, ``-inf`` for
  rows with no keys) directly.
"""

import dataclasses
import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import const_expr, gpu, math as fmath, range_constexpr, rocdl
from flydsl.expr.typing import T, Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value
from flydsl.runtime.device import get_rocm_arch
from flydsl.utils.smem_allocator import SmemAllocator
from mslk.attention.flydsl._common import tensor_cache_sig
from mslk.attention.flydsl.flash_attn_utils import (
    _fmax,
    _make_flash_attn_generic_traits,
    _waitcnt_vm_n,
    GenericFlashAttnContext,
    GenericGemmHelper,
    GenericKvGmemToLdsLoader,
    GenericKvLdsToVgprLoader,
    GenericQLoader,
    GenericSoftmaxHelper,
    GenericStoreHelper,
    scf_if_dispatch,
    wait_lds_copies,
)
from mslk.flydsl import buffer_ops

_LOG2E = 1.0 / math.log(2.0)
LAZY_RESCALE_THRESHOLD = 8.0


@functools.lru_cache(maxsize=64)
def build_cross_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_qk: int,
    head_dim_v: int,
    causal: bool,
    dtype_str: str,
    sm_scale: float,
    block_m: int = 128,
    num_waves: int = 4,
    waves_per_eu: int = 2,
    lazy_rescale: bool = False,
    shared_kv: bool = False,
    xcd_remap: bool = True,
):
    """Launcher ``fn(q, k, v, out, M, cu_q, cu_kv, batch, max_q, max_kv, stream)``.

    ``q``/``k``/``v``/``out`` are packed ``[T, H, D]``, ``M`` is fp32
    ``[T_q, H]``, the offsets int32. ``head_dim`` is the compute width
    (64/128/256) and must cover both stored head dims.

    ``lazy_rescale`` (non-causal only) keeps each row's softmax reference
    max until a row max in the wave exceeds it by more than
    ``LAZY_RESCALE_THRESHOLD`` in log2 units, so most tiles skip the output
    rescale; probabilities then reach at most ``2**threshold``.

    ``shared_kv`` (``v`` is ``k``): on the DMA path the PV product reads V
    from the K tile already in LDS, so K/V is loaded once."""
    assert not (lazy_rescale and causal)
    # The kernel maps 32 query rows to each wave (MFMA 32 layout).
    assert block_m == 32 * num_waves, (
        f"block_m ({block_m}) must be 32 rows per wave ({num_waves} waves)"
    )
    gpu_arch = get_rocm_arch()
    fwg = 64 * num_waves
    traits = _make_flash_attn_generic_traits(
        num_heads,
        num_kv_heads,
        head_dim,
        gpu_arch,
        causal=causal,
        dtype_str=dtype_str,
        flat_work_group_size=fwg,
        block_m=block_m,
        varlen=True,
        cross_seqlen=True,
        waves_per_eu=waves_per_eu,
        sm_scale=sm_scale,
        # The kernel masks the KV tail itself (below), so the generic mask is
        # only used for causal calls.
        skip_kv_pad_mask=not causal,
        head_dim_qk=head_dim_qk,
        head_dim_v=head_dim_v,
        force_dma=True,
    )
    # QK runs over the stored Q/K head dim only: past it Q and K read as zero.
    k_steps_qk = -(-head_dim_qk // traits.K_STEP_QK)
    # Read every K pack of a tile ahead of its MFMAs (up to 8), not 3.
    traits = dataclasses.replace(
        traits, K_STEPS_QK=k_steps_qk, QK_PREFETCH_DEPTH=min(8, k_steps_qk)
    )
    use_dma_dbuf = traits.ENABLE_DMA
    assert not traits.PAGED and not traits.SPLITK and not traits.ENABLE_PREFETCH_3BUF
    # V from the K tile: same row stride (DMA layouts are unpadded), read with
    # K's swizzle. The swizzle XORs whole 16-column blocks and the transposed
    # reads step rows by multiples of 8, so the reads stay within one block.
    # (D <= 128: at D=256 the swizzle keys on row bit 3 too.)
    v_from_k = (
        shared_kv
        and use_dma_dbuf
        and traits.USE_HW_TR
        and traits.USE_K16
        and traits.K_STRIDE == traits.V_STRIDE
        and traits.K_SWZ_ROWMASK <= 7
    )
    cache_tag = ("hstu_cross_fwd", traits.cache_tag, lazy_rescale, v_from_k, xcd_remap)
    scale_log2e = sm_scale * _LOG2E

    allocator = SmemAllocator(
        None, arch=gpu_arch, global_sym_name=f"hstu_cross_fwd_smem_{traits.PATH_TAG}"
    )
    lds_kv_offset = allocator._align(allocator.ptr, 16)
    allocator.ptr = lds_kv_offset + traits.LDS_KV_TOTAL_SIZE * 2

    def _xcd_remap_1d(pid):
        """Give each XCD (they take workgroups round-robin) a contiguous
        range of tiles, so a sequence's query tiles share its K/V in one L2."""
        total = fx.Index(gpu.grid_dim.x)
        n_xcd = fx.Index(8)
        per_xcd = (total + n_xcd - fx.Index(1)) // n_xcd
        tall = total % n_xcd
        tall = (tall == fx.Index(0)).select(n_xcd, tall)
        xcd = pid % n_xcd
        local = pid // n_xcd
        short_base = tall * per_xcd + (xcd - tall) * (per_xcd - fx.Index(1))
        return (xcd < tall).select(xcd * per_xcd, short_base) + local

    def _pad_mask(ctx, s_lo, s_hi, kv_start):
        """-inf for KV columns at or past the sequence's KV length, on the one
        tile that crosses it (a workgroup-uniform branch)."""
        seq_kv = fx.Int32(ctx.seqlen_kv_b)
        kv_start_i32 = fx.Int32(kv_start)
        needs = kv_start_i32 + fx.Int32(traits.BLOCK_N) > seq_kv
        lane_off = fx.Int32(ctx.lane_div_32) * fx.Int32(4)
        col_base = kv_start_i32 + lane_off
        moff = (0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27)

        def _apply(_names, *scores):
            out = []
            for r in range_constexpr(16):
                col = col_base + fx.Int32(moff[r])
                out.append((col >= seq_kv).select(ctx.c_neg_inf, scores[2 * r]))
                out.append(
                    (col + fx.Int32(traits.K_SUB_N) >= seq_kv).select(
                        ctx.c_neg_inf, scores[2 * r + 1]
                    )
                )
            return out

        inter = [v for r in range(16) for v in (s_lo[r], s_hi[r])]
        masked = scf_if_dispatch(
            needs,
            _apply,
            state_names=tuple("_pm%d" % i for i in range(32)),
            state_values=inter,
        )
        return [masked[2 * r] for r in range(16)], [
            masked[2 * r + 1] for r in range(16)
        ]

    def _rescale_if_changed(ctx, o_accs, corr, m_old, m_new):
        """O *= corr, skipped when no row max in the wave changed (corr == 1)."""
        changed_i1 = as_mlir_value(fx.Float32(m_new) != fx.Float32(m_old))
        ballot = fx.Int64(rocdl.ballot(T.i64, changed_i1))
        any_changed = ballot != fx.Int64(0)
        corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(16)

        def _apply(_names, *accs):
            return [Vec(a) * corr_vec for a in accs]

        res = scf_if_dispatch(
            any_changed,
            _apply,
            state_names=tuple("_oa%d" % i for i in range(traits.D_CHUNKS)),
            state_values=list(o_accs),
        )
        if const_expr(traits.D_CHUNKS == 1):
            res = [res]
        return [res[i] for i in range(traits.D_CHUNKS)]

    def _lazy_softmax(ctx, softmax, o_accs, m_run, l_run, s_lo, s_hi):
        """Online softmax whose reference max advances only past the threshold."""
        fm = ctx.fm_fast
        local = s_lo[0]
        for r in range_constexpr(15):
            local = _fmax(local, s_lo[r + 1], ctx.fm_fast)
        for r in range_constexpr(16):
            local = _fmax(local, s_hi[r], ctx.fm_fast)
        row_max = _fmax(local, softmax.reduction_peer(local), ctx.fm_fast)
        grow = (fx.Float32(row_max) - fx.Float32(m_run)) * fx.Float32(scale_log2e)
        over_i1 = as_mlir_value(grow > fx.Float32(LAZY_RESCALE_THRESHOLD))
        advance = fx.Int64(rocdl.ballot(T.i64, over_i1)) != fx.Int64(0)

        def _advance(_names, m, l_old, *accs):
            m_new = _fmax(m, row_max, ctx.fm_fast)
            corr = softmax._exp2(
                (fx.Float32(m) - fx.Float32(m_new)) * fx.Float32(scale_log2e)
            )
            corr_vec = Vec.from_elements([corr], fx.Float32).broadcast_to(16)
            return [m_new, fx.Float32(l_old) * fx.Float32(corr)] + [
                Vec(a) * corr_vec for a in accs
            ]

        names = ("_lm", "_ll") + tuple("_la%d" % i for i in range(traits.D_CHUNKS))
        res = scf_if_dispatch(
            advance,
            _advance,
            state_names=names,
            state_values=[m_run, l_run] + list(o_accs),
        )
        m_new, l_scaled = res[0], res[1]
        o_accs = [res[2 + i] for i in range(traits.D_CHUNKS)]
        neg = fx.Float32(0.0) - fx.Float32(m_new) * fx.Float32(scale_log2e)
        p_lo, p_hi = [], []
        tile_sum = ctx.c_zero_f
        for r in range_constexpr(16):
            p = softmax._exp2(
                fmath.fma(s_lo[r], fx.Float32(scale_log2e), neg, fastmath=fm)
            )
            p_lo.append(p)
            tile_sum = fx.Float32(tile_sum) + fx.Float32(p)
        for r in range_constexpr(16):
            p = softmax._exp2(
                fmath.fma(s_hi[r], fx.Float32(scale_log2e), neg, fastmath=fm)
            )
            p_hi.append(p)
            tile_sum = fx.Float32(tile_sum) + fx.Float32(p)
        tile_sum = fx.Float32(tile_sum) + fx.Float32(softmax.reduction_peer(tile_sum))
        l_new = fx.Float32(l_scaled) + tile_sum
        return m_new, l_new, o_accs, p_lo, p_hi

    def _gemm1(gemm, kv_l2r, kv_g2l, k_lo, k_hi, q_b_packs, kv_start):
        """S = K Q^T; on the DMA path, V's copy is issued halfway through."""
        depth = traits.QK_PREFETCH_DEPTH
        s_lo = s_hi = kv_l2r.ctx.c_zero_v16f32
        for ks in range_constexpr(traits.K_STEPS_QK):
            if const_expr(
                use_dma_dbuf and not v_from_k and ks == traits.K_STEPS_QK // 2
            ):
                kv_g2l.coop_dma_v(kv_start, 0)
                rocdl.sched_barrier(0)
            s_lo = gemm.mfma_acc(k_lo[ks], q_b_packs[ks], s_lo)
            s_hi = gemm.mfma_acc(k_hi[ks], q_b_packs[ks], s_hi)
            if const_expr(ks + depth < traits.K_STEPS_QK):
                k_lo[ks + depth], k_hi[ks + depth] = kv_l2r.load_k_pack_at(ks + depth)
        return s_lo, s_hi

    def _read_v_from_k(kv_l2r, step, k_base):
        """``read_v_pack`` (gfx950 transposed reads) on a K tile."""
        ctx = kv_l2r.ctx
        dc, pks = kv_l2r._pv_steps[step]
        d_col = (
            fx.Index(dc * traits.D_CHUNK) + ctx.tr_col_half * 16 + ctx.tr_col_sub * 4
        )
        k_row = fx.Index(pks * traits.PV_K_STEP) + ctx.lane_div_32 * 4 + ctx.tr_k_group
        lo = k_base + k_row * traits.K_STRIDE + ctx.k_swizzle(k_row, d_col)
        hi = lo + fx.Index(traits.K_SUB_N * traits.K_STRIDE)
        packs = []
        for base in (lo, hi):
            a = kv_l2r.ds_read_tr_v4f16(base)
            b = kv_l2r.ds_read_tr_v4f16(base + fx.Index(8 * traits.K_STRIDE))
            packs.append(Vec(a).shuffle(Vec(b), [0, 1, 2, 3, 4, 5, 6, 7]).ir_value())
        return packs[0], packs[1]

    def _gemm2(gemm, kv_l2r, o_accs, p_lo, p_hi, v_base):
        """O += V^T P, each V pack read one step ahead."""
        steps = kv_l2r._pv_steps
        total = kv_l2r.total_pv
        read = (
            _read_v_from_k
            if const_expr(v_from_k)
            else (lambda l2r, i, base: l2r.read_v_pack(i, base))
        )
        v_next = read(kv_l2r, 0, v_base)
        for si in range_constexpr(total):
            dc, pks = steps[si]
            v_lo, v_hi = v_next
            if const_expr(si + 1 < total):
                v_next = read(kv_l2r, si + 1, v_base)
            o_accs[dc] = gemm.mfma_acc(v_lo, p_lo[pks], o_accs[dc])
            o_accs[dc] = gemm.mfma_acc(v_hi, p_hi[pks], o_accs[dc])
        return o_accs

    def _store_m(ctx, M, m_final, l_final):
        """
        M[q_tok_base + q_row, head] = m * scale * log2(e) + log2(l); -inf if l == 0.
        """
        nh = traits.NUM_HEADS_Q
        m_rsrc = buffer_ops.create_buffer_resource(
            M,
            max_size=False,
            num_records_bytes=as_mlir_value(ctx.seqlen_q_b * fx.Index(nh * 4)),
            base_byte_offset=as_mlir_value(ctx.q_tok_base * fx.Index(nh * 4)),
        )
        val = fmath.fma(
            fx.Float32(m_final),
            fx.Float32(scale_log2e),
            fmath.log2(fx.Float32(l_final), fastmath=ctx.fm_fast),
            fastmath=ctx.fm_fast,
        )
        val = (fx.Float32(l_final) > ctx.c_zero_f).select(val, ctx.c_neg_inf)
        oob = ctx.seqlen_q_b * fx.Index(nh)
        idx = ctx.q_row * fx.Index(nh) + ctx.q_head_idx
        idx = (ctx.q_row < ctx.seqlen_q_b).select(idx, oob)
        idx = (ctx.lane_div_32 == fx.Index(0)).select(idx, oob)
        buffer_ops.buffer_store(
            as_mlir_value(fx.Float32(val)), m_rsrc, as_mlir_value(fx.Int32(idx))
        )

    @flyc.kernel(known_block_size=[traits.BLOCK_SIZE, 1, 1])
    def hstu_cross_fwd_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        M: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
    ):
        _ = cache_tag
        ctx = GenericFlashAttnContext(
            traits, K, V, seq_len, seq_len_kv, allocator, lds_kv_offset
        )
        ctx.init_types_and_pointers()
        gemm = GenericGemmHelper(ctx)
        softmax = GenericSoftmaxHelper(ctx)
        kv_g2l = GenericKvGmemToLdsLoader(ctx)
        kv_l2r = GenericKvLdsToVgprLoader(ctx)
        q_loader = GenericQLoader(ctx)
        store = GenericStoreHelper(ctx)

        ctx.pin_kernel_args(Q, CuSeqQ, CuSeqKv, Q, Q, 0)
        ctx.init_sequence_indices()
        ctx.init_lds_view()
        ctx.init_thread_mapping()
        if const_expr(xcd_remap):
            ctx.block_id = _xcd_remap_1d(ctx.block_id)
        ctx.init_block_mapping()
        ctx.init_sequence_lengths(CuSeqQ, CuSeqKv)
        ctx.init_load_mapping()
        ctx.init_kv_batch_pointers()
        ctx.init_descriptors(Q, O)
        if const_expr(traits.ENABLE_DMA):
            kv_g2l.init_dma()
        ctx.init_q_row()
        q_b_packs = q_loader.load_all(ctx.q_rsrc, ctx.q_row)
        ctx.init_constants(sm_scale)
        ctx.init_kv_bounds()
        # Query tiles past this sequence's length (the grid covers the longest
        # one) run no KV iterations; their loads and stores are out of bounds.
        kv_lower = ctx.kv_lower
        kv_upper = (ctx.q_start < ctx.seqlen_q_b).select(ctx.kv_upper, kv_lower)

        init_args = [ctx.c_neg_inf, ctx.c_zero_f]
        for _ in range_constexpr(traits.D_CHUNKS):
            init_args.append(ctx.c_zero_v16f32)
        if const_expr(use_dma_dbuf):
            init_args.append(fx.Index(0))

            def _first_k(*_):
                kv_g2l.coop_dma_k(kv_lower, buf_id=0)
                wait_lds_copies(0)

            # Tiles with no work skip the copy: waiting for it behind other
            # workgroups' traffic is what an empty tile would cost.
            scf_if_dispatch(kv_lower < kv_upper, _first_k)

        loop_results = init_args
        for kv_block_start, it in range(
            kv_lower, kv_upper, traits.BLOCK_N_OUT, init=init_args
        ):
            m_run = it[0]
            l_run = it[1]
            o_accs = [it[2 + i] for i in range_constexpr(traits.D_CHUNKS)]
            cur_buf = it[2 + traits.D_CHUNKS] if const_expr(use_dma_dbuf) else None

            for kv_sub in range_constexpr(traits.N_SUBTILES):
                kv_start = kv_block_start + kv_sub * traits.BLOCK_N
                if const_expr(use_dma_dbuf):
                    # Once every wave is done with the previous tile, prefetch
                    # the next K tile into the other buffer. Past the end it
                    # reads out of bounds, which returns zeros.
                    k_buf = cur_buf if kv_sub % 2 == 0 else fx.Index(1) - cur_buf
                    wait_lds_copies(0)
                    gpu.barrier()
                    kv_g2l.coop_dma_k(
                        kv_start + fx.Index(traits.BLOCK_N), fx.Index(1) - k_buf
                    )
                    rocdl.sched_barrier(0)
                    k_base = kv_g2l.k_buf_base(k_buf)
                else:
                    kv_g2l.coop_load_k(kv_start, 0)
                    gpu.barrier()
                    k_base = kv_g2l.k_buf_base(0)
                    if const_expr(not traits.USE_HW_TR or not traits.ENABLE_DMA):
                        v_vecs = kv_g2l.coop_load_v_global(kv_start)

                # S = K Q^T (the DMA path issues V's copy halfway through).
                k_lo, k_hi = kv_l2r.load_k_packs(k_base)
                s_lo, s_hi = _gemm1(
                    gemm, kv_l2r, kv_g2l, k_lo, k_hi, q_b_packs, kv_start
                )
                s_lo, s_hi = softmax.split_scores(s_lo, s_hi)
                if const_expr(causal):
                    s_lo, s_hi = softmax.apply_kv_mask(s_lo, s_hi, kv_start)
                else:
                    s_lo, s_hi = _pad_mask(ctx, s_lo, s_hi, kv_start)
                if const_expr(lazy_rescale):
                    m_new, l_new, o_accs, p_lo, p_hi = _lazy_softmax(
                        ctx, softmax, o_accs, m_run, l_run, s_lo, s_hi
                    )
                else:
                    m_new, l_new, corr, p_lo, p_hi = softmax.online_softmax(
                        m_run, l_run, s_lo, s_hi
                    )
                    o_accs = _rescale_if_changed(ctx, o_accs, corr, m_run, m_new)

                if const_expr(v_from_k):
                    # K(s) is in LDS since the barrier at the tile's top.
                    v_base = k_base
                elif const_expr(use_dma_dbuf):
                    v_base = kv_g2l.v_buf_base(0)
                    wait_lds_copies(0)
                    gpu.barrier()
                else:
                    v_base = kv_g2l.v_buf_base(0)
                    _waitcnt_vm_n(0)
                    if const_expr(traits.V_PERM_TR):
                        kv_g2l.coop_store_v_lds_perm(v_vecs, 0)
                    else:
                        kv_g2l.coop_store_v_lds(v_vecs, 0)
                    rocdl.sched_group_barrier(rocdl.mask_dswr, 1, 0)
                    gpu.barrier()

                p_packs_lo = softmax.build_p_packs(p_lo)
                p_packs_hi = softmax.build_p_packs(p_hi)
                o_accs = _gemm2(gemm, kv_l2r, o_accs, p_packs_lo, p_packs_hi, v_base)
                m_run = m_new
                l_run = l_new

            yield_args = [m_run, l_run] + o_accs
            if const_expr(use_dma_dbuf):
                if const_expr(traits.N_SUBTILES % 2 == 1):
                    yield_args.append(fx.Index(1) - cur_buf)
                else:
                    yield_args.append(cur_buf)
            loop_results = yield yield_args

        if const_expr(use_dma_dbuf):
            # The last tile's next-K prefetch (and, reading V from K, nothing
            # else) may still be landing in LDS: finish it before the workgroup
            # exits and its LDS is reallocated.
            wait_lds_copies(0)
        store.finalize_o(loop_results)
        _store_m(ctx, M, loop_results[0], loop_results[1])

    @flyc.jit
    def launch(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        O: fx.Tensor,  # noqa: E741
        M: fx.Tensor,
        CuSeqQ: fx.Tensor,
        CuSeqKv: fx.Tensor,
        batch_size: fx.Int32,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        allocator.finalized = False
        cctx = CompilationContext.get_current()
        with ir.InsertionPoint(cctx.gpu_module_body):
            allocator.finalize()
        num_q_tiles = (fx.Index(seq_len) + traits.BLOCK_M - 1) // traits.BLOCK_M
        grid_x = fx.Index(batch_size) * num_q_tiles * traits.NUM_HEADS_Q
        hstu_cross_fwd_kernel(
            Q,
            K,
            V,
            O,
            M,
            CuSeqQ,
            CuSeqKv,
            batch_size,
            seq_len,
            seq_len_kv,
            value_attrs={
                "rocdl.waves_per_eu": waves_per_eu,
                "rocdl.flat_work_group_size": f"{fwg},{fwg}",
                "passthrough": [
                    ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                    ["no-nans-fp-math", "true"],
                    ["unsafe-fp-math", "true"],
                ],
            },
        ).launch(grid=(grid_x, 1, 1), block=(traits.BLOCK_SIZE, 1, 1), stream=stream)

    hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": {"enable-post-misched": False, "lsr-drop-solution": True},
    }
    compiled = {}

    def run(q, k, v, out, M, cu_q, cu_kv, batch, max_q, max_kv, stream=None):
        args = (q, k, v, out, M, cu_q, cu_kv)
        key = tuple(tensor_cache_sig(t) for t in args)
        cf = compiled.get(key)
        st = fx.Stream(stream)
        if cf is None:
            # Compiling with live tensors also launches the kernel once.
            with CompilationContext.compile_hints(hints):
                compiled[key] = flyc.compile(launch, *args, batch, max_q, max_kv, st)
            return None
        return cf(*args, batch, max_q, max_kv, st)

    run.traits = traits
    return run
