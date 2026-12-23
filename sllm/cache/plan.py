"""静态规划。组容量按块或槽计，存储大小及偏移以字节表示。"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import prod
from sys import maxsize

import torch

from sllm.config import CacheConfig
from sllm.config._validation import choice, integer

from .group import CacheGroup
from .spec import CacheSpec, FullAttentionSpec, LinearStateSpec, align_up, check_alignment


def _components(spec: CacheSpec, kv_layout: str):
    """物理轴顺序只在这里决定。未来硬件布局可替换此步骤。"""
    if isinstance(spec, FullAttentionSpec):
        axes = (spec.block_size, spec.num_kv_heads)
        if kv_layout == "HND":
            axes = axes[::-1]
        yield "key", (*axes, spec.head_size), spec.dtype
        yield "value", (*axes, spec.head_size_v), spec.dtype
    elif isinstance(spec, LinearStateSpec):
        for state in spec.states:
            yield state.name, state.shape, state.dtype
    else:
        raise TypeError(f"未支持的缓存规格 {spec!r}")


@dataclass(frozen=True)
class CacheTensor:
    pool_id: int
    group_id: str
    layer: str
    component: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset_bytes: int
    allocated_bytes: int  # 包含这个区域的尾部对齐空间。

    @property
    def data_bytes(self) -> int:
        return prod(self.shape) * self.dtype.itemsize

    @property
    def padding_bytes(self) -> int:
        return self.allocated_bytes - self.data_bytes

    @property
    def stride(self) -> tuple[int, ...]:
        """连续布局的元素步长，与 Tensor.stride() 单位一致。"""
        strides = [1]
        for dim in reversed(self.shape[1:]):
            strides.append(strides[-1] * dim)
        return tuple(reversed(strides))


@dataclass(frozen=True)
class CachePlan:
    groups: tuple[CacheGroup, ...]
    capacities: dict[str, int]
    tensors: tuple[CacheTensor, ...]
    pool_sizes: tuple[int, ...]  # 每池字节数，不含设备分配器自身的额外开销。
    alignment_bytes: int
    kv_layout: str

    @property
    def total_bytes(self) -> int:
        return sum(self.pool_sizes)

    @classmethod
    def build(
        cls,
        groups: tuple[CacheGroup, ...],
        capacities: Mapping[str, int],
        *,
        alignment_bytes: int = 1,
        max_pool_bytes: int | None = None,
        kv_layout: str = "NHD",
        cache_config: CacheConfig | None = None,
    ) -> "CachePlan":
        """每组容量由调用方明确指定，按声明顺序为每层每个组件安排连续区域。"""
        check_alignment(alignment_bytes)
        choice("kv_layout", kv_layout, "NHD", "HND")
        if max_pool_bytes is not None:
            integer("max_pool_bytes", max_pool_bytes)
        cfg = cache_config or CacheConfig()
        if len(groups) != len(capacities) or set(capacities) != {g.group_id for g in groups}:
            raise ValueError("capacities 必须逐组提供块数或槽数")

        # 统一对齐使前一区域的末尾正好是下一区域的起点，避免遗漏混合 dtype 的空隙。
        alignment = alignment_bytes
        layouts = {}
        layer_names = set()
        for group in groups:
            integer(group.group_id, capacities[group.group_id])
            if not group.layers or layer_names.intersection(group.layers):
                raise ValueError("每个缓存组需要独立的模型层")
            layer_names.update(group.layers)
            spec = group.spec
            if isinstance(spec, FullAttentionSpec):
                if cfg.block_size is not None and cfg.block_size != spec.block_size:
                    raise ValueError("KV 页大小与 CacheConfig 冲突")
                dtype = str(spec.dtype).removeprefix("torch.")
                if cfg.kv_cache_dtype not in ("auto", dtype):
                    raise ValueError("KV dtype 与 CacheConfig 冲突或需要专用量化布局")
            parts = tuple(_components(spec, kv_layout))
            layouts[group.group_id] = parts
            alignment = max(alignment, spec.alignment_bytes, *(dt.itemsize for _, _, dt in parts))

        sizes = []
        tensors = []
        for group in groups:
            count = capacities[group.group_id]
            for layer in group.layers:
                for name, unit_shape, dtype in layouts[group.group_id]:
                    shape = (count, *unit_shape)
                    size = align_up(prod(shape) * dtype.itemsize, alignment)
                    # 只在完整组件之间换池，同一视图不能跨越两份 storage。
                    if max_pool_bytes is not None and size > max_pool_bytes:
                        raise ValueError(f"{layer}.{name} 单个组件超过 max_pool_bytes")
                    if not sizes or (max_pool_bytes and sizes[-1] + size > max_pool_bytes):
                        sizes.append(0)
                    tensors.append(CacheTensor(len(sizes) - 1, group.group_id, layer,
                                               name, dtype, shape, sizes[-1], size))
                    sizes[-1] += size

        if cfg.cache_memory_bytes is not None and sum(sizes) > cfg.cache_memory_bytes:
            raise ValueError(f"缓存需要 {sum(sizes)} 字节，超过 cache_memory_bytes")
        return cls(tuple(groups), dict(capacities), tuple(tensors), tuple(sizes), alignment, kv_layout)

    def __post_init__(self) -> None:
        # 规划按池内地址递增排列，线性检查即可拦住重叠、越界和重复映射。
        check_alignment(self.alignment_bytes)
        ends = [0] * len(self.pool_sizes)
        seen = set()
        for t in self.tensors:
            key = (t.layer, t.component)
            if key in seen:
                raise ValueError(f"重复缓存映射 {key}")
            seen.add(key)
            if not t.shape or any(dim <= 0 for dim in t.shape):
                raise ValueError(f"非法缓存形状 {key}")
            if not 0 <= t.pool_id < len(ends) or t.offset_bytes != ends[t.pool_id]:
                raise ValueError(f"池编号无效或区域重叠、缺口 {key}")
            if t.offset_bytes % t.dtype.itemsize or t.offset_bytes % self.alignment_bytes:
                raise ValueError(f"起点未对齐 {key}")
            if t.allocated_bytes != align_up(t.data_bytes, self.alignment_bytes):
                raise ValueError(f"区域大小不正确 {key}")
            ends[t.pool_id] += t.allocated_bytes
            if ends[t.pool_id] > self.pool_sizes[t.pool_id]:
                raise ValueError(f"缓存越界 {key}")
        if tuple(ends) != self.pool_sizes or any(not 0 < n <= maxsize for n in ends):
            raise ValueError("内存池容量不匹配或超过可寻址范围")
