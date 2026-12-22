"""单层、单个 TP rank 的逻辑规格。这里只计算字节数，不分配 Tensor。"""

from dataclasses import dataclass
from math import prod
from typing import ClassVar

import torch

from sllm.config._validation import integer, name_string


def check_alignment(value: int) -> None:
    integer("alignment_bytes", value)
    if value & (value - 1):
        raise ValueError("字节对齐必须是 2 的幂")


def align_up(size: int, alignment: int) -> int:
    return (size + alignment - 1) // alignment * alignment


@dataclass(frozen=True, kw_only=True)
class CacheSpec:
    # 组件区域起点的最小字节对齐，不给每个块或槽单独插入空隙。
    alignment_bytes: int = 1
    kind: ClassVar[str]

    def __post_init__(self) -> None:
        check_alignment(self.alignment_bytes)

    @property
    def unit_bytes(self) -> int:
        """一层的一个逻辑单位，KV 是一页，递归状态是一槽。"""
        raise NotImplementedError


@dataclass(frozen=True)
class FullAttentionSpec(CacheSpec):
    kind: ClassVar[str] = "kv"
    block_size: int
    num_kv_heads: int  # 当前 rank 实际持有的头数，已包含可能的副本。
    head_size: int
    dtype: torch.dtype
    head_size_v: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        integer("block_size", self.block_size)
        integer("num_kv_heads", self.num_kv_heads)
        integer("head_size", self.head_size)
        if self.head_size_v is None:
            object.__setattr__(self, "head_size_v", self.head_size)
        integer("head_size_v", self.head_size_v)
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError("KV dtype 需要 torch.dtype")

    @property
    def unit_bytes(self) -> int:
        # 每个 Token、每个本地头分别保存 K 和 V，二者宽度可以不同。
        width = self.head_size + self.head_size_v
        return self.block_size * self.num_kv_heads * width * self.dtype.itemsize


@dataclass(frozen=True)
class StateTensorSpec:
    name: str
    shape: tuple[int, ...]  # 单槽的形状，不含槽数。
    dtype: torch.dtype

    def __post_init__(self) -> None:
        name_string("state name", self.name)
        if not isinstance(self.shape, tuple):
            raise TypeError("shape 需要不可变元组")
        for dim in self.shape:
            integer("state dimension", dim)
        if not isinstance(self.dtype, torch.dtype):
            raise TypeError("状态 dtype 需要 torch.dtype")

    @property
    def unit_bytes(self) -> int:
        return prod(self.shape) * self.dtype.itemsize


@dataclass(frozen=True)
class LinearStateSpec(CacheSpec):
    kind: ClassVar[str] = "state"
    states: tuple[StateTensorSpec, ...]

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.states, tuple) or not self.states:
            raise ValueError("至少需要一个状态组件，使用元组保存")
        if len({s.name for s in self.states}) != len(self.states):
            raise ValueError("同一层的状态组件不能重名")

    @property
    def unit_bytes(self) -> int:
        return sum(s.unit_bytes for s in self.states)

    def storage_bytes(self, slots: int, alignment_bytes: int = 1) -> int:
        """单层独立存放时，每种状态的所有槽紧密排列，仅在组件尾部补齐。"""
        integer("slots", slots)
        check_alignment(alignment_bytes)
        alignment = max(alignment_bytes, self.alignment_bytes, *(s.dtype.itemsize for s in self.states))
        return sum(align_up(slots * s.unit_bytes, alignment) for s in self.states)
