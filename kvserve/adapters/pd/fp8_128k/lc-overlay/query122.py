# SPDX-License-Identifier: MIT
"""Shared HCU TileLang paged MQA decode kernels."""

import tilelang
from tilelang import language as T


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        tilelang.PassConfigKey.TL_DEVICE_COMPILE_FLAGS: ["-ffast-math"],
        tilelang.PassConfigKey.TL_Z3_RLIMIT: 50000,
    }
)
def _tilelang_qsa_mqa_decode_kernel(
    heads: int,
    head_dim: int,
    page_size: int = 64,
    group_size: int = 64,
    groups_per_cta: int = 1,
    threads: int = 256,
    num_stages: int = 0,
    use_async: bool = False,
):
    """Decode with one cooperative K-cache load over a complete GEMM group.

    Expressing the load as ``GROUP x head_dim`` lets layout inference distribute
    all packed sub-pages across the complete CTA, instead of independently
    mapping one ``page_size x head_dim`` copy for every physical page.
    """
    assert group_size % page_size == 0, page_size
    sub_pages = group_size // page_size
    block_heads = max(16, 1 << (heads - 1).bit_length())
    batch = T.dynamic("batch")
    pages = T.dynamic("pages")
    max_pages = T.dynamic("max_pages")
    max_model_len = T.dynamic("max_model_len")
    gemm_policy = T.GemmWarpPolicy.FullRow

    @T.macro
    def load_full_group(KCache, Codes, Palette, PageTable, k_shared, bx, group, context_len):
        if (group * group_size < 32768) & (context_len >= 32768):
            for token, dim in T.Parallel(group_size, head_dim):
                slot = group * group_size + token
                code_pair = Codes[slot, dim // 8]
                code = (code_pair >> (4 * (dim % 8))) & 15
                k_shared[token, dim] = T.Cast("bfloat16", T.Cast("float32", code - 8) * Palette[slot])
        else:
            for token, dim in T.Parallel(
                group_size,
                head_dim,
                prefer_async=use_async,
            ):
                page_slot = token // page_size
                page_offset = token % page_size
                page_id = PageTable[bx, group * sub_pages + page_slot]
                k_shared[token, dim] = KCache[page_id, page_offset, 0, dim]

    @T.macro
    def load_tail_group(KCache, PageTable, k_shared, bx, group, context_len):
        for token, dim in T.Parallel(group_size, head_dim):
            position = group * group_size + token
            page_slot = token // page_size
            page_offset = token % page_size
            if position < context_len:
                page_id = PageTable[bx, group * sub_pages + page_slot]
                k_shared[token, dim] = KCache[page_id, page_offset, 0, dim]
            else:
                k_shared[token, dim] = T.bfloat16(0)

    @T.macro
    def compute_and_store(
        k_shared,
        k_local,
        q_local,
        scores,
        reduced,
        Logits,
        Scale,
        bx,
        group_start,
        context_len,
        tx,
        check_context,
    ):
        T.copy(k_shared, k_local)
        T.gemm(
            k_local,
            q_local,
            scores,
            transpose_B=True,
            clear_accum=True,
            k_pack=2,
            # Keep all head columns for a token in one wave.  With four waves,
            # FullRow partitions the 64 token rows as 4 x 16 and avoids an
            # inter-wave head reduction for H32/H64.
            policy=gemm_policy,
        )
        for token, head in T.Parallel(group_size, block_heads):
            scores[token, head] = T.max(scores[token, head], 0.0)
        T.reduce_sum(scores, reduced, dim=1, clear=True)
        for token in T.Parallel(group_size):
            position = group_start + token
            if (tx % 64) // 16 == 0:
                reduced[token] = reduced[token] / Scale
                if check_context:
                    if position < context_len:
                        Logits[bx, position] = reduced[token]
                else:
                    Logits[bx, position] = reduced[token]

    @T.prim_func
    def qsa_mqa_decode_kernel(
        Q: T.Tensor([batch, 1, heads, head_dim], T.bfloat16),  # type: ignore
        KCache: T.Tensor([pages, page_size, 1, head_dim], T.bfloat16),  # type: ignore
        Codes: T.Tensor([32768, 16], T.int32),
        Palette: T.Tensor([32768], T.float32),
        PageTable: T.Tensor([batch, max_pages], T.int32),  # type: ignore
        ContextLens: T.Tensor([batch], T.int32),  # type: ignore
        Logits: T.Tensor([batch, max_model_len], T.float32),  # type: ignore
        Scale: T.float32,
    ):
        with T.Kernel(
            batch,
            T.ceildiv(T.ceildiv(max_pages, sub_pages), groups_per_cta),
            threads=threads,
        ) as (bx, group_block):
            tx = T.get_thread_binding()
            # Keep the public Q shape at the logical head count.  T.copy
            # predicates the source loads and zero-fills the padded MMAC
            # columns in shared memory.
            q_shared = T.alloc_shared([block_heads, head_dim], T.bfloat16)
            k_shared = T.alloc_shared([group_size, head_dim], T.bfloat16)
            shared_layouts = {
                q_shared: tilelang.layout.make_hcu_swizzled_layout(
                    q_shared, major_pack=2
                )
            }
            if not use_async:
                shared_layouts[k_shared] = tilelang.layout.make_hcu_swizzled_layout(
                    k_shared, major_pack=2
                )
            T.annotate_layout(shared_layouts)
            q_local = T.alloc_fragment([block_heads, head_dim], T.bfloat16)
            k_local = T.alloc_fragment([group_size, head_dim], T.bfloat16)
            scores = T.alloc_fragment([group_size, block_heads], T.float32)
            reduced = T.alloc_fragment([group_size], T.float32)
            for head, dim in T.Parallel(block_heads, head_dim):
                q_shared[head, dim] = Q[bx, 0, head, dim]
            # Materialize Q before entering the group loop.  Besides avoiding
            # repeated LDS reads, this makes Q and K shared storage reusable.
            T.copy(q_shared, q_local)
            context_len = ContextLens[bx]
            T.assume(context_len >= 0)
            T.assume(context_len <= max_pages * page_size)
            block_group_start = group_block * groups_per_cta
            full_context_groups = context_len // group_size
            context_groups = T.ceildiv(context_len, group_size)
            full_groups = T.max(
                0,
                T.min(groups_per_cta, full_context_groups - block_group_start),
            )
            valid_groups = T.max(
                0, T.min(groups_per_cta, context_groups - block_group_start)
            )

            for gi in T.Pipelined(full_groups, num_stages=num_stages):
                group = block_group_start + gi
                group_start = group * group_size
                load_full_group(KCache, Codes, Palette, PageTable, k_shared, bx, group, context_len)
                compute_and_store(
                    k_shared,
                    k_local,
                    q_local,
                    scores,
                    reduced,
                    Logits,
                    Scale,
                    bx,
                    group_start,
                    context_len,
                    tx,
                    False,
                )

            if full_groups < valid_groups:
                group = block_group_start + full_groups
                group_start = group * group_size
                load_tail_group(
                    KCache,
                    PageTable,
                    k_shared,
                    bx,
                    group,
                    context_len,
                )
                compute_and_store(
                    k_shared,
                    k_local,
                    q_local,
                    scores,
                    reduced,
                    Logits,
                    Scale,
                    bx,
                    group_start,
                    context_len,
                    tx,
                    True,
                )

    return qsa_mqa_decode_kernel


import torch,math
from typing import Optional
from boltops.mqa_logits.tilelang.kernels.common.mqa import (
    _validate_decode_inputs, get_device_info, resolve_get_config,
    _get_decode_suffix_splits, _tilelang_qsa_mqa_decode_mask_kernel)
def packed_score(codes, palette,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    _validate_decode_inputs(q, k_cache, page_table, context_lens)
    if not q.is_cuda:
        raise ValueError("TileLang QSA decode requires device tensors")
    query_heads, head_dim = q.shape[1:]
    if query_heads not in (4, 8, 16, 32, 64):
        raise ValueError(
            "TileLang QSA decode requires query heads in 4/8/16/32/64, "
            f"got {query_heads}"
        )
    if head_dim != 128:
        raise ValueError(
            f"TileLang QSA decode requires head_dim=128, got {head_dim}"
        )
    page_size = int(k_cache.shape[1])
    if page_size < 8 or 64 % page_size != 0:
        raise ValueError(
            "TileLang QSA decode requires a compressed page size of "
            f"8/16/32/64 (64-row GEMM sub-page packing), got {page_size}"
        )
    logits = torch.empty(
        (q.shape[0], max_model_len), dtype=torch.float32, device=q.device
    )
    if not q.shape[0] or not max_model_len:
        return logits
    q_kernel = q.to(torch.bfloat16)
    device_info = get_device_info(q.device)
    config = resolve_get_config(device_info.arch)(
        q.shape[0],
        max_model_len,
        device_info.cu_count,
        num_heads=query_heads,
    )
    assert not config.use_persistent and config.group_size==128 and config.groups_per_cta==1
    kernel_factory = (
        _tilelang_qsa_mqa_decode_persistent_kernel
        if config.use_persistent
        else _tilelang_qsa_mqa_decode_kernel
    )
    kernel_kwargs = dict(
        heads=query_heads,
        head_dim=head_dim,
        page_size=page_size,
        group_size=config.group_size,
        num_stages=config.num_stages,
        use_async=False,
    )
    if config.use_persistent:
        kernel_kwargs["persistent_splits"] = config.persistent_splits
    else:
        kernel_kwargs["groups_per_cta"] = config.groups_per_cta
    context_lens_kernel = context_lens.to(
        device=q.device, dtype=torch.int32
    ).contiguous()
    kernel_factory(**kernel_kwargs)(
        q_kernel.unsqueeze(1).contiguous(),
        k_cache.to(torch.bfloat16).contiguous(),
        codes.view(torch.int32), palette,
        page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        context_lens_kernel,
        logits,
        float(score_scale or math.sqrt(head_dim)),
    )
    suffix_splits = _get_decode_suffix_splits(q.shape[0], max_model_len)
    _tilelang_qsa_mqa_decode_mask_kernel(
        steady_phases=(
            16 if suffix_splits == 1 and max_model_len >= 64 * 1024 else 1
        ),
        suffix_splits=suffix_splits,
        reverse_suffix=max_model_len > 8 * 1024,
    )(logits, context_lens_kernel)
    return logits

