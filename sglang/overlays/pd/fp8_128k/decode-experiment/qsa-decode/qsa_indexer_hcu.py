# Modified by Hygon Information Technology Co., Ltd., 2026.

"""QSA indexer for Qwen4-Exp checkpoints."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.srt.layers.attention.qsa.kernel import (
    average_pool_qsa_keys,
    expand_qsa_block_indices,
    qsa_fast_topk,
)
from sglang.srt.layers.attention.qsa.metadata import (
    build_group_ring_slots,
    build_pending_ring_slots,
    build_rope_position_matrix,
)
from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_decode, qsa_mqa_prefill
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.layers.utils import MultiPlatformOp
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.utils import is_hip


# Bound the dominant FP32 [query_rows, compressed_keys] prefill workspace.
# Top-k is row-independent, so large scheduler chunks can be scored in smaller
# row tiles without changing the selected blocks.
_QSA_PREFILL_LOGITS_BUDGET_BYTES = 128 * 1024 * 1024
def _qsa_prefill_row_chunk_size(rows: int, keys: int, heads: int) -> int:
    if rows <= 0 or keys <= 0:
        return max(rows, 1)
    block_q = max(1, 128 // heads)
    bytes_per_row = keys * torch.float32.itemsize
    max_padded_rows = max(
        block_q, _QSA_PREFILL_LOGITS_BUDGET_BYTES // bytes_per_row
    )
    max_padded_rows = max(block_q, max_padded_rows // block_q * block_q)
    return min(rows, max_padded_rows)


class QSAIndexer(MultiPlatformOp):
    """Config-driven fused-QK, weight-free sparse-attention indexer."""

    def __init__(
        self,
        config,
        layer_id: int,
        quant_config=None,
        prefix: str = "",
        rotary_emb=None,
    ) -> None:
        self._validate_config(config)
        super().__init__()
        self.layer_id = int(layer_id)
        self.index_n_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.block_topk = self.token_topk // self.compress_ratio
        if rotary_emb is None:
            raise ValueError("QSAIndexer must reuse its Qwen4-Exp attention RoPE")
        self.rotary_emb = rotary_emb
        if not 0 < self.rotary_emb.rotary_dim <= self.index_head_dim:
            raise ValueError(
                "Qwen4-Exp attention RoPE rotary_dim must fit the QSA index head: "
                f"{self.rotary_emb.rotary_dim=} {self.index_head_dim=}"
            )
        self.index_qk_proj = ReplicatedLinear(
            config.hidden_size,
            (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.index_qk_proj" if prefix else "index_qk_proj",
        )
        self.q_layernorm = GemmaRMSNorm(
            self.index_head_dim, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self.k_layernorm = GemmaRMSNorm(
            self.index_head_dim, eps=getattr(config, "rms_norm_eps", 1e-6)
        )
        self._rope_axis_map_cache = None

    @staticmethod
    def _validate_config(config) -> None:
        names = (
            "indexer_n_heads",
            "indexer_kv_heads",
            "indexer_head_dim",
            "indexer_budget",
            "indexer_compress_ratio",
        )
        missing = [name for name in names if getattr(config, name, None) is None]
        if missing:
            raise ValueError(f"QSA config is missing required fields: {missing}")
        values = {name: int(getattr(config, name)) for name in names}
        if any(value <= 0 for value in values.values()):
            raise ValueError(f"QSA config values must be positive: {values}")
        if values["indexer_compress_ratio"] < 2:
            # DP token-padding rows carry logical length 1, which must never
            # reach a compression boundary; ratio >= 2 guarantees that.
            raise ValueError(
                "QSA requires indexer_compress_ratio >= 2, got "
                f"{values['indexer_compress_ratio']}"
            )
        if values["indexer_kv_heads"] != 1:
            raise ValueError("the QSA MQA operators require indexer_kv_heads=1")
        if values["indexer_budget"] % values["indexer_compress_ratio"] != 0:
            raise ValueError(
                "indexer_budget must be divisible by indexer_compress_ratio"
            )
        block_topk = values["indexer_budget"] // values["indexer_compress_ratio"]
        if block_topk not in (512, 2048):
            raise ValueError(
                "fast_topk_v2 requires indexer_budget / indexer_compress_ratio "
                f"to be 512 or 2048, got {block_topk}"
            )

    def _use_fused_prep(self, tensor: torch.Tensor) -> bool:
        """Whether the fused indexer-prep kernels support this configuration.

        The fused path is a CUDA JIT (``.cuh``); ROCm reports ``is_cuda`` but
        cannot run those kernels. Keep HIP on the eager prep/compress path.
        """
        if is_hip():
            return False
        return (
            tensor.is_cuda
            and tensor.dtype in (torch.bfloat16, torch.float16)
            and self.index_head_dim in (64, 128, 256)
            and self.rotary_emb.rotary_dim % 2 == 0
            and not getattr(self.rotary_emb, "mrope_interleaved_glm", False)
            and len(getattr(self.rotary_emb, "mrope_section", None) or ()) in (0, 3)
            and getattr(self.rotary_emb, "cos_sin_cache", None) is not None
            and self.rotary_emb.cos_sin_cache.is_cuda
            and self.rotary_emb.cos_sin_cache.dtype == torch.float32
        )

    def _rope_axis_map(self, device) -> torch.Tensor:
        """Per-pair position-axis selector reproducing the MRoPE composition.

        Pair index i reads cos/sin of position axis ``axis_map[i]``: all zero
        for plain RoPE; Qwen interleaved MRoPE takes axes 1/2 at pair indices
        1/2 mod 3 within their sections; sectioned MRoPE maps section ranges.
        """
        cache = self._rope_axis_map_cache
        if cache is not None and cache.device == device:
            return cache
        half = self.rotary_emb.rotary_dim // 2
        section = getattr(self.rotary_emb, "mrope_section", None) or None
        axis_map = torch.zeros(half, dtype=torch.int32)
        if section is not None:
            s0, s1, s2 = (int(v) for v in section)
            if getattr(self.rotary_emb, "mrope_interleaved", False):
                pair = torch.arange(half, dtype=torch.int32)
                axis_map[((pair % 3) == 1) & (pair < s1 * 3)] = 1
                axis_map[((pair % 3) == 2) & (pair < s2 * 3)] = 2
            else:
                axis_map[s0 : s0 + s1] = 1
                axis_map[s0 + s1 :] = 2
        self._rope_axis_map_cache = axis_map.to(device)
        return self._rope_axis_map_cache

    def project_qk(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        pool=None,
        cache_loc: torch.Tensor | None = None,
        q_heads_padded: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool]:
        qk, _ = self.index_qk_proj(hidden_states)
        token_k = qk[:, self.index_n_heads * self.index_head_dim :].reshape(
            -1, self.index_kv_heads, self.index_head_dim
        )
        if (
            pool is not None
            and cache_loc is not None
            and qk.shape[0] > 0
            and self._use_fused_prep(qk)
        ):
            from sglang.kernels.ops.attention.qsa_indexer import (
                qsa_index_q_norm_rope_store,
            )

            if not get_is_capture_mode() and hasattr(
                self.rotary_emb, "_ensure_cos_sin_cache_length"
            ):
                self.rotary_emb._ensure_cos_sin_cache_length(
                    int(positions.max().item())
                )
            key_state_buffer = pool.get_qsa_key_state_buffer(self.layer_id)
            q = qsa_index_q_norm_rope_store(
                qk,
                positions.long(),
                self.rotary_emb.cos_sin_cache,
                self._rope_axis_map(qk.device),
                self.q_layernorm.weight.data,
                cache_loc[: qk.shape[0]].long(),
                key_state_buffer.view(key_state_buffer.shape[0], -1),
                pool.qsa_rope_position_buffer,
                self.index_n_heads,
                self.rotary_emb.rotary_dim,
                self.q_layernorm.variance_epsilon,
                self.rotary_emb.is_neox_style,
                q_heads_padded=q_heads_padded,
            )
            return q, token_k, True
        q_raw = qk[:, : self.index_n_heads * self.index_head_dim]
        q = self.q_layernorm(q_raw.reshape(-1, self.index_head_dim)).reshape(
            -1, self.index_n_heads, self.index_head_dim
        )
        q = self.apply_rope(positions, q)
        return q, token_k, False

    def normalize_compressed_keys(
        self, compressed_keys: torch.Tensor, block_positions: torch.Tensor
    ) -> torch.Tensor:
        normalized = self.k_layernorm(
            compressed_keys.reshape(-1, self.index_head_dim)
        ).reshape(-1, self.index_kv_heads, self.index_head_dim)
        return self.apply_rope(block_positions, normalized)

    def _use_fused_compress(self, pool) -> bool:
        return (
            getattr(pool, "qsa_rope_position_buffer", None) is not None
            and self._use_fused_prep(pool.get_qsa_key_state_buffer(self.layer_id))
        )

    def _fused_compress_store(
        self,
        pool,
        group_locs: torch.Tensor,
        write_locs: torch.Tensor,
        source_keys: torch.Tensor | None = None,
        source_rope: torch.Tensor | None = None,
    ) -> None:
        """Fused mean -> gemma norm -> MRoPE -> compressed-cache store.

        The member source defaults to the pending ring; extend forwards pass
        this forward's packed keys/rope instead (members are chunk-local).
        """
        from sglang.kernels.ops.attention.qsa_indexer import (
            qsa_index_k_compress_store,
        )

        if source_keys is None:
            source_keys = pool.get_qsa_key_state_buffer(self.layer_id)
        if source_rope is None:
            source_rope = pool.qsa_rope_position_buffer
        compressed_buffer = pool.get_qsa_compressed_k_buffer(self.layer_id)
        qsa_index_k_compress_store(
            source_keys.reshape(source_keys.shape[0], -1)
            .contiguous()
            .to(pool.index_state_dtype),
            group_locs.to(torch.int32),
            source_rope,
            self.rotary_emb.cos_sin_cache,
            self._rope_axis_map(source_keys.device),
            self.k_layernorm.weight.data,
            write_locs.to(torch.int32),
            compressed_buffer.view(compressed_buffer.shape[0], -1),
            self.compress_ratio,
            self.rotary_emb.rotary_dim,
            self.k_layernorm.variance_epsilon,
            self.rotary_emb.is_neox_style,
        )
        update_fp8 = getattr(
            pool, "update_qsa_compressed_fp8_k_buffer", None
        )
        if update_fp8 is not None:
            update_fp8(self.layer_id, write_locs)

    def _pending_ring_slots(
        self, metadata, logical_positions: torch.Tensor, is_extend: bool
    ) -> torch.Tensor:
        return build_pending_ring_slots(
            token_to_batch_idx=metadata.token_to_batch_idx,
            req_pool_indices=metadata.req_pool_indices,
            sequence_lengths=metadata.sequence_lengths,
            logical_positions=logical_positions,
            compress_ratio=self.compress_ratio,
            is_extend=is_extend,
        )

    def _group_ring_slots(
        self, metadata, group_end_positions: torch.Tensor, sequence_ids: torch.Tensor
    ) -> torch.Tensor:
        return build_group_ring_slots(
            req_pool_indices=metadata.req_pool_indices,
            group_end_positions=group_end_positions,
            sequence_ids=sequence_ids,
            compress_ratio=self.compress_ratio,
        )


    def update_key_state_and_compress(
        self,
        token_k: torch.Tensor,
        logical_positions: torch.Tensor,
        rope_positions: torch.Tensor,
        metadata,
        state_slots: torch.Tensor | None = None,
        state_stored: bool = False,
    ) -> None:
        """Store the pending-group ring and compress each completed group."""

        pool = metadata.token_to_kv_pool
        is_extend = metadata.compress_member_rows is not None
        if (not is_extend and not state_stored and metadata.is_cuda_graph and self.compress_ratio==4
                and token_k.shape[0]==1 and get_is_capture_mode() and _kv_r_os.getenv("QWEN_QSA_RING7")=="1"):
            _ring=pool.get_qsa_key_state_buffer(self.layer_id)
            _rope=pool.qsa_rope_position_buffer
            _cache=pool.get_qsa_compressed_k_buffer(self.layer_id)
            _args=(token_k,rope_positions,state_slots,metadata.graph_ring_group_locs,metadata.graph_write_locs,_ring,_rope,_cache)
            if _kv_ring7_ok(*_args):
                if _kv_r_os.getenv("QWEN_QSA_POOL8")=="1":
                    _pooled,_rpos,_loc=_kv_ring8_run(*_args)
                else:
                    _group,_rpos,_loc=_kv_ring7_run(*_args)
                    _pooled=average_pool_qsa_keys(_group)
                _axes=self._rope_from_matrix(_rpos)
                if (_kv_r_os.getenv("QWEN_QSA_STORE8")=="1" and self.index_head_dim==128 and self.index_kv_heads==1
                        and _cache.ndim==3 and tuple(_cache.shape[1:])==(1,128)
                        and _cache.dtype==torch.bfloat16 and _cache.is_contiguous()
                        and type(pool).__name__=="QSATokenToKVPool"
                        and type(pool).__module__=="sglang.srt.mem_cache.qsa_kv_pool"
                        and _kv_hcu_index_support(self.rotary_emb,_axes,_pooled)):
                    _norm=self.k_layernorm(_pooled.reshape(-1,128)).reshape(-1,1,128)
                    if _kv_hcu_index_support(self.rotary_emb,_axes,_norm):
                        _kv_index_store8(self.rotary_emb,_axes,_norm,_cache,_loc)
                        pool.update_qsa_compressed_fp8_k_buffer(self.layer_id,_loc)
                        return
                    _compressed=self.apply_rope(_axes,_norm)
                else:
                    _compressed=self.normalize_compressed_keys(_pooled,_axes)
                pool.set_qsa_compressed_k_buffer(self.layer_id,_loc,_compressed.contiguous())
                return
        if not state_stored:
            if state_slots is None:
                state_slots = self._pending_ring_slots(
                    metadata, logical_positions, is_extend
                )
            pool.set_qsa_key_state_buffer(
                self.layer_id, state_slots[: token_k.shape[0]], token_k
            )
            pool.set_qsa_rope_position_buffer(
                state_slots[: token_k.shape[0]], rope_positions
            )

        if metadata.is_cuda_graph:
            self._compress_decode_cuda_graph(metadata)
            return

        if metadata.write_locs is None:
            raise RuntimeError(
                "QSA metadata is missing the precomputed write plan; the "
                "sparse-attention backend derives it from the batch lengths"
            )
        if metadata.write_locs.numel() == 0:
            return
        group_end_positions = metadata.compress_group_positions.long()
        compressed_locs = metadata.write_locs
        if is_extend:
            # Extend chunks are group-aligned, so every member of every
            # planned group is a token of THIS forward: source the members
            # from the packed chunk tensors directly (no cache round trip).
            member_rows = metadata.compress_member_rows.long()
            group_locs = member_rows[:, None] + torch.arange(
                self.compress_ratio, device=member_rows.device, dtype=torch.long
            )
            if is_hip():
                # Device-side write plan pads with no-op entries targeting
                # reserved compressed slot 0. A short HIP extend can have
                # fewer source rows than compress_ratio; clamp those gathers.
                n_src = max(int(token_k.shape[0]) - 1, 0)
                group_locs = torch.where(
                    (compressed_locs != 0)[:, None],
                    group_locs.clamp(max=n_src),
                    torch.zeros_like(group_locs),
                )
            source_keys = token_k
            source_rope = metadata.extend_rope_matrix
            if source_rope is None:
                source_rope = build_rope_position_matrix(
                    rope_positions, token_k.shape[0]
                )
        else:
            # Paged eager rows (speculative fallback) complete at most one
            # group each; its members are exactly the pending ring window.
            group_locs = metadata.compress_group_ring_locs
            if group_locs is None:
                group_locs = self._group_ring_slots(
                    metadata,
                    group_end_positions,
                    metadata.compress_sequence_ids.long(),
                )
            source_keys = pool.get_qsa_key_state_buffer(self.layer_id)
            source_rope = pool.qsa_rope_position_buffer
        if self._use_fused_compress(pool):
            self._fused_compress_store(
                pool,
                group_locs,
                compressed_locs,
                source_keys=source_keys,
                source_rope=source_rope,
            )
            return
        key_groups = source_keys[group_locs]
        pooled = average_pool_qsa_keys(key_groups)
        compressed_rope_positions = self._rope_from_matrix(
            source_rope[group_locs[:, 0]]
        )
        normalized = self.normalize_compressed_keys(pooled, compressed_rope_positions)
        pool.set_qsa_compressed_k_buffer(self.layer_id, compressed_locs, normalized)

    def _compress_decode_cuda_graph(self, metadata) -> None:
        """Run a fixed-shape compression step; non-boundaries write slot zero.

        Member slots come from ``metadata.graph_ring_group_locs``, a static
        buffer refreshed before every replay alongside the other graph
        buffers (triton prologue, or the host fallback refresh).
        """

        if metadata.graph_write_locs is None or metadata.graph_ring_group_locs is None:
            raise RuntimeError("QSA CUDA graph compression metadata is incomplete")
        pool = metadata.token_to_kv_pool
        group_locs = metadata.graph_ring_group_locs
        write_locs = metadata.graph_write_locs
        if is_hip():
            # Mirror the eager HIP extend clamp: dump rows keep gathering
            # reserved ring slot 0; active rows stay inside the ring.
            ring = pool.get_qsa_key_state_buffer(self.layer_id)
            n_src = max(int(ring.shape[0]) - 1, 0)
            group_locs = torch.where(
                (write_locs != 0)[:, None],
                group_locs.clamp(max=n_src),
                torch.zeros_like(group_locs),
            )
            write_locs = write_locs.clamp(
                max=max(int(pool.get_qsa_compressed_k_buffer(self.layer_id).shape[0]) - 1, 0)
            )
        if self._use_fused_compress(pool):
            self._fused_compress_store(
                pool,
                group_locs,
                write_locs,
            )
            return
        key_groups = pool.get_qsa_key_state_buffer(self.layer_id)[group_locs]
        compressed = average_pool_qsa_keys(key_groups)
        compressed_rope_positions = self._rope_from_matrix(
            pool.qsa_rope_position_buffer[group_locs[:, 0]]
        )
        compressed = self.normalize_compressed_keys(
            compressed, compressed_rope_positions
        )
        pool.set_qsa_compressed_k_buffer(
            self.layer_id, write_locs, compressed.contiguous()
        )

    def _rope_from_matrix(self, positions: torch.Tensor) -> torch.Tensor:
        """[n, 3] slot coordinates -> the layout apply_rope expects."""
        positions = positions.transpose(0, 1)
        if not getattr(self.rotary_emb, "mrope_section", None):
            return positions[0]
        return positions

    def apply_rope(self, positions: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.numel() == 0:
            return tensor
        positions = positions.long()
        num_positions = positions.shape[-1] if positions.ndim == 2 else positions.numel()
        if num_positions != tensor.shape[0]:
            raise ValueError("QSA RoPE positions must match the token dimension")
        if not get_is_capture_mode() and hasattr(self.rotary_emb, "_ensure_cos_sin_cache_length"):
            max_pos = int(positions.max().item())
            if max_pos < 0:
                raise ValueError(f"QSA RoPE positions must be non-negative, got max={max_pos}")
            self.rotary_emb._ensure_cos_sin_cache_length(max_pos)
            # HIP advanced indexing VMFaults on out-of-range destinations;
            # clamp after the ensure so a stale write plan cannot walk off
            # the cos/sin cache.
            if is_hip():
                positions = positions.clamp(
                    0, max(int(self.rotary_emb.cos_sin_cache.shape[0]) - 1, 0)
                )

        # Let the exact Qwen4-Exp RoPE instance compose regular or three-axis
        # multimodal positions.  Its public cache view repeats cos/sin to the
        # full rotary width; apply_rotary_emb consumes one half.
        if (get_is_capture_mode() and _kv_i_os.getenv("QWEN_QSA_INDEX_ROTATE")=="1"
                and _kv_hcu_index_support(self.rotary_emb,positions,tensor)):
            return _kv_hcu_index_apply(self.rotary_emb,positions,tensor)
        self.rotary_emb.get_cos_sin_with_position(positions)
        rotary_dim = self.rotary_emb.rotary_dim
        half_rotary_dim = rotary_dim // 2
        cos = self.rotary_emb.position_cos.reshape(num_positions, -1)[
            :, :half_rotary_dim
        ]
        sin = self.rotary_emb.position_sin.reshape(num_positions, -1)[
            :, :half_rotary_dim
        ]
        rotated = apply_rotary_emb(
            tensor[..., :rotary_dim],
            cos,
            sin,
            self.rotary_emb.is_neox_style,
        )
        return torch.cat([rotated, tensor[..., rotary_dim:]], dim=-1)

    def select_prefill_tokens(
        self,
        q: torch.Tensor,
        compressed_keys: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
        query_positions: torch.Tensor,
        sequence_lengths_for_rows: torch.Tensor,
    ) -> torch.Tensor:
        rows = q.shape[0]
        output = torch.empty(
            (rows, self.token_topk + self.compress_ratio - 1),
            dtype=torch.int32,
            device=q.device,
        )
        if rows == 0:
            return output

        row_chunk_size = _qsa_prefill_row_chunk_size(
            rows, compressed_keys.shape[0], q.shape[1]
        )
        for row_start in range(0, rows, row_chunk_size):
            row_end = min(row_start + row_chunk_size, rows)
            chunk_slice = slice(row_start, row_end)
            if compressed_keys.shape[0] == 0:
                block_indices = torch.full(
                    (row_end - row_start, self.block_topk),
                    -1,
                    dtype=torch.int32,
                    device=q.device,
                )
                logits = None
            else:
                logits = qsa_mqa_prefill(
                    q[chunk_slice],
                    compressed_keys,
                    row_starts[chunk_slice],
                    row_ends[chunk_slice],
                )
                block_indices = qsa_fast_topk(
                    logits,
                    row_starts[chunk_slice],
                    row_ends[chunk_slice],
                    topk=self.block_topk,
                )
            selected = expand_qsa_block_indices(
                block_indices,
                query_positions[chunk_slice],
                sequence_lengths_for_rows[chunk_slice],
                compress_ratio=self.compress_ratio,
                token_topk=self.token_topk,
            )
            output[chunk_slice].copy_(selected)
            del logits, block_indices, selected
        return output

    def select_decode_tokens(
        self,
        q: torch.Tensor,
        compressed_cache: torch.Tensor,
        compressed_page_table: torch.Tensor,
        compressed_lengths: torch.Tensor,
        max_model_len: int,
        query_positions: torch.Tensor,
        sequence_lengths: torch.Tensor,
        k_cache_fp8: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        import bridge133
        logits = bridge133.logits(qsa_mqa_decode,
            q,
            compressed_cache,
            compressed_page_table,
            compressed_lengths,
            max_model_len,
            k_cache_fp8=k_cache_fp8,
        )
        if logits.is_cuda and self.block_topk == 512:
            # Decode rows start at zero, so lengths are the compressed lengths
            # themselves; calling the JIT kernel directly skips the zeros_like
            # fill + subtract of the generic path.
            from sglang.kernels.ops.elementwise.fast_topk import fast_topk

            block_indices = fast_topk(
                logits,
                compressed_lengths.to(torch.int32),
                topk=self.block_topk,
                row_starts=None,
            )
        else:
            row_starts = torch.zeros_like(compressed_lengths, dtype=torch.int32)
            block_indices = qsa_fast_topk(
                logits, row_starts, compressed_lengths, topk=self.block_topk
            )
        return expand_qsa_block_indices(
            block_indices,
            query_positions,
            sequence_lengths,
            compress_ratio=self.compress_ratio,
            token_topk=self.token_topk,
        )

    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        indexer_metadata,
    ) -> torch.Tensor:
        forward_mode = forward_batch.forward_mode
        is_target_verify = getattr(
            forward_mode, "is_target_verify", lambda: False
        )()
        is_draft_extend = getattr(
            forward_mode, "is_draft_extend_v2", lambda: False
        )()
        if forward_mode.is_decode() or is_target_verify or is_draft_extend:
            # EAGLE/MTP may advance the model's RoPE coordinate independently
            # from the physical paged-KV position.  Compression and sparse
            # selection must use the latter; otherwise a draft step can index
            # token_slot_table[:, seq_len] one past the valid range.
            logical_positions = indexer_metadata.decode_logical_positions
            if logical_positions is None:
                logical_positions = indexer_metadata.get_seqlens_expanded() - 1
        else:
            logical_positions = getattr(forward_batch, "positions", None)
            if logical_positions is None:
                logical_positions = (
                    positions[0] if positions.ndim == 2 else positions
                )
            logical_positions = logical_positions.flatten()
        # DP MAX_LEN padding adds token rows without assigning them to a
        # request. token_to_batch_idx is the source of truth for semantic rows.
        num_valid_tokens = indexer_metadata.get_token_to_batch_idx().numel()
        if logical_positions.numel() < num_valid_tokens:
            raise ValueError(
                "QSA logical positions are shorter than the request mapping: "
                f"positions={logical_positions.numel()}, mapping={num_valid_tokens}"
            )
        if hidden_states.shape[0] < num_valid_tokens:
            raise ValueError(
                "QSA hidden states are shorter than the request mapping: "
                f"hidden={hidden_states.shape[0]}, mapping={num_valid_tokens}"
            )
        position_tokens = (
            positions.shape[-1] if positions.ndim == 2 else positions.numel()
        )
        if position_tokens < num_valid_tokens:
            raise ValueError(
                "QSA RoPE positions are shorter than the request mapping: "
                f"positions={position_tokens}, mapping={num_valid_tokens}"
            )

        logical_positions = logical_positions[:num_valid_tokens]
        hidden_states = hidden_states[:num_valid_tokens]
        positions = (
            positions[:, :num_valid_tokens]
            if positions.ndim == 2
            else positions[:num_valid_tokens]
        )
        state_slots = indexer_metadata.pending_ring_slots
        if state_slots is None:
            state_slots = self._pending_ring_slots(
                indexer_metadata,
                logical_positions,
                indexer_metadata.compress_member_rows is not None,
            )
        q, token_k, state_stored = self.project_qk(
            hidden_states,
            positions,
            pool=indexer_metadata.token_to_kv_pool,
            cache_loc=state_slots,
            q_heads_padded=(
                # The tilelang decode MQA requires a query-head multiple of 8;
                # writing the zero padding from the fused prep kernel avoids a
                # separate fill + cat per layer.
                ((self.index_n_heads + 7) // 8) * 8
                if (forward_mode.is_decode() or is_target_verify or is_draft_extend)
                else None
            ),
        )
        self.update_key_state_and_compress(
            token_k,
            logical_positions,
            positions,
            indexer_metadata,
            state_slots=state_slots,
            state_stored=state_stored,
        )
        if forward_mode.is_decode() or is_target_verify or is_draft_extend:
            compressed_cache, page_table, compressed_lengths, max_model_len = (
                indexer_metadata.get_decode_mqa_inputs(self.layer_id)
            )
            pool = indexer_metadata.token_to_kv_pool
            get_fp8_cache = getattr(
                pool, "get_qsa_compressed_fp8_k_buffer", None
            )
            k_cache_fp8 = (
                get_fp8_cache(self.layer_id) if get_fp8_cache is not None else None
            )
            return self.select_decode_tokens(
                q,
                compressed_cache,
                page_table,
                compressed_lengths,
                max_model_len,
                logical_positions,
                indexer_metadata.get_seqlens_int32(),
                k_cache_fp8,
            )

        compressed_keys, row_starts, row_ends, sequence_lengths = (
            indexer_metadata.get_prefill_mqa_inputs(
                self.layer_id, logical_positions
            )
        )
        query_sequence_ids = indexer_metadata.get_token_to_batch_idx()
        row_sequence_lengths = sequence_lengths.index_select(
            0, query_sequence_ids.long()
        )
        return self.select_prefill_tokens(
            q,
            compressed_keys,
            row_starts,
            row_ends,
            logical_positions,
            row_sequence_lengths,
        )


__all__ = [
    "QSAIndexer",
]

"""Opt-in, one-token BF16 QSA indexer rotation on gfx936 Decode only."""
import torch
import os as _kv_i_os
import triton as _kv_i_triton
import triton.language as _kv_i_tl
@_kv_i_triton.jit
def _kv_hcu_index_rotate(x, positions, cache, out, dc, ds,
                         step:_kv_i_tl.constexpr, length:_kv_i_tl.constexpr,
                         ndim:_kv_i_tl.constexpr, neox:_kv_i_tl.constexpr):
    head=_kv_i_tl.program_id(0)
    pair=_kv_i_tl.arange(0,32)
    if ndim==2:
        # Qwen interleaved RoPE, sections 11/11/10. Pair 31 is H.
        axis=_kv_i_tl.where((pair%3==1)&(pair<33),1,_kv_i_tl.where((pair%3==2)&(pair<30),2,0))
        pos=_kv_i_tl.load(positions+axis*step).to(_kv_i_tl.int64)
        pos=_kv_i_tl.where(pos<0,pos+length,pos)
    else:
        pos=_kv_i_tl.load(positions).to(_kv_i_tl.int64)
    pos=_kv_i_tl.minimum(length-1,_kv_i_tl.maximum(0,pos))
    cos=_kv_i_tl.load(cache+pos*64+pair)
    sin=_kv_i_tl.load(cache+pos*64+32+pair)
    if head==0:
        # Same public buffers and shape as the original MRotaryEmbedding.
        _kv_i_tl.store(dc+pair,cos)
        _kv_i_tl.store(ds+pair,sin)
        _kv_i_tl.store(dc+32+pair,cos)
        _kv_i_tl.store(ds+32+pair,sin)
    if neox:
        left=128*head+pair
        right=left+32
    else:
        left=128*head+pair*2
        right=left+1
    a=_kv_i_tl.load(x+left).to(_kv_i_tl.float32)
    b=_kv_i_tl.load(x+right).to(_kv_i_tl.float32)
    c=cos.to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    s=sin.to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    # Each product was a separate tensor in eager mode. Preserve BF16 rounding.
    ac=(a*c).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    bs=(b*s).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    bc=(b*c).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    ass=(a*s).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    _kv_i_tl.store(out+left,ac-bs)
    _kv_i_tl.store(out+right,bc+ass)
    tail=128*head+64+_kv_i_tl.arange(0,64)
    _kv_i_tl.store(out+tail,_kv_i_tl.load(x+tail))

def _kv_hcu_index_support(rotary,positions,x):
    c=getattr(rotary,'cos_sin_cache',None)
    return (x.ndim==3 and x.shape[0]==1 and x.shape[1] in (1,4) and x.shape[2]==128
      and x.dtype==torch.bfloat16 and x.is_cuda and x.is_contiguous()
      and positions.ndim in (1,2) and positions.shape[-1]==1 and positions.dtype in (torch.int32, torch.int64)
      and (positions.ndim==1 or (tuple(positions.shape)==(3,1) and positions.stride(0)>=0))
      and rotary.rotary_dim==64 and tuple(getattr(rotary,'mrope_section',())or())==(11,11,10)
      and getattr(rotary,'mrope_interleaved',False) and not getattr(rotary,'mrope_interleaved_glm',False)
      and c is not None and c.ndim==2 and c.shape[1]==64 and c.shape[0]>0
      and c.dtype in (torch.float32,torch.bfloat16)and c.is_contiguous()
      and c.device==x.device==positions.device and torch.version.hip is not None)
def _kv_hcu_index_apply(rotary,positions,x):
    cache=rotary.cos_sin_cache
    y=torch.empty_like(x);c=cache.new_empty((1,1,1,64));s=cache.new_empty((1,1,1,64))
    _kv_hcu_index_rotate[(x.shape[1],)](x,positions,cache,y,c,s,positions.stride(0),cache.shape[0],
           positions.ndim,rotary.is_neox_style,num_warps=1,enable_fp_fusion=False)
    rotary.position_cos=c
    rotary.position_sin=s
    return y

"""Only the single decode lane. Use the original pool normalization and compressed cache writes."""
import torch
import os as _kv_r_os
import triton as _kv_rt
import triton.language as _kv_rl
@_kv_rt.jit
def _kv_hcu_ring7_store_gather(k, pos, slots, groups, writes, ring, posring, output, rope_out, write_out,
                             n:_kv_rl.constexpr, capacity:_kv_rl.constexpr, delta:_kv_rl.constexpr):
    col=_kv_rl.arange(0,128)
    pending=_kv_rl.maximum(0,_kv_rl.minimum(n-1,_kv_rl.load(slots).to(_kv_rl.int64)))
    target=_kv_rl.load(writes).to(_kv_rl.int64)
    _kv_rl.store(write_out,_kv_rl.minimum(target,capacity-1))
    cur=_kv_rl.load(k+col)
    # A ring slot can be written and gathered by the same CTA. Every gathered
    # occurrence of pending uses the incoming value, including slot 0. Mask
    # those loads, so no reader races the in-place stores.
    for j in _kv_rl.static_range(4):
        raw=_kv_rl.load(groups+j).to(_kv_rl.int64)
        raw=_kv_rl.where(target!=0,_kv_rl.minimum(raw,n-1),0)
        src=_kv_rl.where(raw<0,n+raw,raw)
        src=_kv_rl.maximum(0,src)
        prev=_kv_rl.load(ring+src*128+col,mask=src!=pending,other=0.)
        _kv_rl.store(output+j*128+col,_kv_rl.where(src==pending,cur,prev))
        if j==0:
            for a in _kv_rl.static_range(3):
                p=_kv_rl.load(pos+a*delta).to(_kv_rl.int64)
                old=_kv_rl.load(posring+src*3+a,mask=src!=pending,other=0)
                _kv_rl.store(rope_out+a,_kv_rl.where(src==pending,p,old))
                _kv_rl.store(posring+pending*3+a,p)
    _kv_rl.store(ring+pending*128+col,cur)

def _kv_ring7_ok(k,pos,slots,groups,writes,ring,posring,cache):
    ints=(torch.int32,torch.int64)
    return (k.is_cuda and torch.version.hip is not None and tuple(k.shape)==(1,1,128)
        and k.dtype==torch.bfloat16 and k.is_contiguous() and ring.ndim==3 and ring.shape[0]>=4
        and tuple(ring.shape[1:])==(1,128) and ring.dtype==k.dtype and ring.is_contiguous()
        and tuple(posring.shape)==(ring.shape[0],3) and posring.dtype==torch.int64 and posring.is_contiguous()
        and cache.shape[0]>0 and tuple(pos.shape) in ((1,),(3,1)) and pos.dtype in ints
        and slots is not None and slots.ndim==1 and slots.shape[0]>=1 and slots.dtype in ints
        and groups is not None and tuple(groups.shape)==(1,4) and groups.is_contiguous() and groups.dtype in ints
        and writes is not None and tuple(writes.shape)==(1,) and writes.dtype in ints
        and k.device==pos.device==slots.device==groups.device==writes.device==ring.device==posring.device==cache.device)
def _kv_ring7_run(k,pos,slots,groups,writes,ring,posring,cache):
    v=k.new_empty((1,4,1,128))
    p=posring.new_empty((1,3))
    w=torch.empty_like(writes)
    _kv_hcu_ring7_store_gather[(1,)](k,pos,slots,groups,writes,ring,posring,v,p,w,
        ring.shape[0],cache.shape[0],pos.stride(0) if pos.ndim==2 else 0,num_warps=1)
    return v,p,w

@_kv_rt.jit
def _kv_hcu_ring8_store_pool(k, pos, slots, groups, writes, ring, posring, output, rope_out, write_out,
                             n:_kv_rl.constexpr, capacity:_kv_rl.constexpr, delta:_kv_rl.constexpr):
    col=_kv_rl.arange(0,128)
    pending=_kv_rl.maximum(0,_kv_rl.minimum(n-1,_kv_rl.load(slots).to(_kv_rl.int64)))
    target=_kv_rl.load(writes).to(_kv_rl.int64)
    _kv_rl.store(write_out,_kv_rl.minimum(target,capacity-1))
    cur=_kv_rl.load(k+col)
    # A ring slot can be written and gathered by the same CTA. Every gathered
    # occurrence of pending uses the incoming value, including slot 0. Mask
    # those loads, so no reader races the in-place stores.
    total=_kv_rl.full([128],0.,_kv_rl.float32)
    for j in _kv_rl.static_range(4):
        raw=_kv_rl.load(groups+j).to(_kv_rl.int64)
        raw=_kv_rl.where(target!=0,_kv_rl.minimum(raw,n-1),0)
        src=_kv_rl.where(raw<0,n+raw,raw)
        src=_kv_rl.maximum(0,src)
        prev=_kv_rl.load(ring+src*128+col,mask=src!=pending,other=0.)
        total=total+_kv_rl.where(src==pending,cur,prev).to(_kv_rl.float32)
        if j==0:
            for a in _kv_rl.static_range(3):
                p=_kv_rl.load(pos+a*delta).to(_kv_rl.int64)
                old=_kv_rl.load(posring+src*3+a,mask=src!=pending,other=0)
                _kv_rl.store(rope_out+a,_kv_rl.where(src==pending,p,old))
                _kv_rl.store(posring+pending*3+a,p)
    _kv_rl.store(ring+pending*128+col,cur)
    # Match the observed HIP Float -> BF16 conversion, including
    # quiet NaNs and ties, without changing the stored ring value.
    bits=(total*0.25).to(_kv_rl.uint32,bitcast=True)
    finite=(bits+32767+((bits>>16)&1))>>16
    bf=_kv_rl.where((bits&0x7fffffff)>0x7f800000,0x7fc0,finite)
    _kv_rl.store(output+col,bf.to(_kv_rl.uint16).to(_kv_rl.bfloat16,bitcast=True))

def _kv_ring8_run(k,pos,slots,groups,writes,ring,posring,cache):
    v=k.new_empty((1,1,128))
    p=posring.new_empty((1,3))
    w=torch.empty_like(writes)
    _kv_hcu_ring8_store_pool[(1,)](k,pos,slots,groups,writes,ring,posring,v,p,w,
        ring.shape[0],cache.shape[0],pos.stride(0) if pos.ndim==2 else 0,num_warps=1,enable_fp_fusion=False)
    return v,p,w

@_kv_i_triton.jit
def _kv_hcu_index_store8(x, positions, cache, out, dc, ds, loc, height,
                         step:_kv_i_tl.constexpr, length:_kv_i_tl.constexpr,
                         ndim:_kv_i_tl.constexpr, neox:_kv_i_tl.constexpr):
    head=_kv_i_tl.program_id(0)
    ix=_kv_i_tl.load(loc).to(_kv_i_tl.int64)
    ix=_kv_i_tl.maximum(0,_kv_i_tl.minimum(height-1,ix))
    out=out+ix*128
    pair=_kv_i_tl.arange(0,32)
    if ndim==2:
        # Qwen interleaved RoPE, sections 11/11/10. Pair 31 is H.
        axis=_kv_i_tl.where((pair%3==1)&(pair<33),1,_kv_i_tl.where((pair%3==2)&(pair<30),2,0))
        pos=_kv_i_tl.load(positions+axis*step).to(_kv_i_tl.int64)
        pos=_kv_i_tl.where(pos<0,pos+length,pos)
    else:
        pos=_kv_i_tl.load(positions).to(_kv_i_tl.int64)
    pos=_kv_i_tl.minimum(length-1,_kv_i_tl.maximum(0,pos))
    cos=_kv_i_tl.load(cache+pos*64+pair)
    sin=_kv_i_tl.load(cache+pos*64+32+pair)
    if head==0:
        # Same public buffers and shape as the original MRotaryEmbedding.
        _kv_i_tl.store(dc+pair,cos)
        _kv_i_tl.store(ds+pair,sin)
        _kv_i_tl.store(dc+32+pair,cos)
        _kv_i_tl.store(ds+32+pair,sin)
    if neox:
        left=128*head+pair
        right=left+32
    else:
        left=128*head+pair*2
        right=left+1
    a=_kv_i_tl.load(x+left).to(_kv_i_tl.float32)
    b=_kv_i_tl.load(x+right).to(_kv_i_tl.float32)
    c=cos.to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    s=sin.to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    # Each product was a separate tensor in eager mode. Preserve BF16 rounding.
    ac=(a*c).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    bs=(b*s).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    bc=(b*c).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    ass=(a*s).to(_kv_i_tl.bfloat16).to(_kv_i_tl.float32)
    _kv_i_tl.store(out+left,ac-bs)
    _kv_i_tl.store(out+right,bc+ass)
    tail=128*head+64+_kv_i_tl.arange(0,64)
    _kv_i_tl.store(out+tail,_kv_i_tl.load(x+tail))


def _kv_index_store8(rotary,positions,x,cache_k,loc):
    cache=rotary.cos_sin_cache
    dc=cache.new_empty((1,1,1,64));ds=cache.new_empty((1,1,1,64))
    _kv_hcu_index_store8[(1,)](x,positions,cache,cache_k,dc,ds,loc,cache_k.shape[0],
            positions.stride(0),cache.shape[0],positions.ndim,rotary.is_neox_style,num_warps=1,enable_fp_fusion=False)
    rotary.position_cos=dc
    rotary.position_sin=ds
