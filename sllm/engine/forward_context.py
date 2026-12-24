"""每轮独立的输入和注意力元数据。上下文不拥有持久块表或物理缓存。"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch


@dataclass(slots=True)
class ModelInput:
    input_ids: torch.Tensor
    positions: torch.Tensor


@dataclass(slots=True)
class AttentionMetadata:
    query_start_loc: torch.Tensor  # [B+1]，最后一项为本轮输入总数
    query_lens: torch.Tensor
    seq_lens: torch.Tensor  # [B]，历史加本轮，不含尚未采样的 Token
    max_query_len: int
    max_seq_len: int


@dataclass(slots=True)
class KVCacheMetadata:
    block_size: int
    block_tables: torch.Tensor  # Batch 行顺序，尾部无效列为 -1
    slot_mapping: torch.Tensor  # 与 input_ids 一一对应


@dataclass(slots=True)
class LinearStateMetadata:
    state_slot_ids: torch.Tensor
    state_init_mask: torch.Tensor  # 由后续执行方初始化，B2 不修改实际状态


@dataclass(slots=True)
class ForwardContext:
    request_ids: list[str]
    kinds: list[str]
    attention: AttentionMetadata
    kv: dict[str, KVCacheMetadata]
    linear: dict[str, LinearStateMetadata]
    logits_indices: torch.Tensor
    sampling_request_ids: list[str]


_current = ContextVar[ForwardContext]("sllm_forward_context")


def get_forward_context() -> ForwardContext:
    return _current.get()  # 没有活动上下文时抛出 LookupError。


@contextmanager
def set_forward_context(context: ForwardContext) -> Iterator[None]:
    token = _current.set(context)
    try:
        yield
    finally:
        _current.reset(token)
