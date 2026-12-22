"""分组仅决定哪些层能共用编号，不分配编号，也不复用物理字节。"""

from collections.abc import Mapping
from dataclasses import dataclass

from sllm.config._validation import name_string

from .spec import CacheSpec, FullAttentionSpec, LinearStateSpec


@dataclass(frozen=True)
class CacheGroup:
    group_id: str
    spec: CacheSpec
    layers: tuple[str, ...]
    domain: str  # 由调用方标记相同的生命周期和复用策略。


def group_layers(
    layers: Mapping[str, CacheSpec],
    *,
    domains: Mapping[str, str] | None = None,
) -> tuple[CacheGroup, ...]:
    """保守分组：相同规格且同一分配域。顺序由模型层的声明顺序决定。"""
    domains = domains or {}
    if domains.keys() - layers.keys():
        raise ValueError("分配域中存在未知层")
    buckets: dict[tuple[CacheSpec, str], list[str]] = {}
    for layer, spec in layers.items():
        name_string("layer", layer)
        if not isinstance(spec, (FullAttentionSpec, LinearStateSpec)):
            raise TypeError(f"{layer} 的缓存类型尚未支持")
        domain = domains.get(layer, "default")
        name_string("domain", domain)
        buckets.setdefault((spec, domain), []).append(layer)

    groups = []
    counters = {"kv": 0, "state": 0}
    for (spec, domain), names in buckets.items():
        group_id = f"{spec.kind}.{counters[spec.kind]}"
        groups.append(CacheGroup(group_id, spec, tuple(names), domain))
        counters[spec.kind] += 1
    return tuple(groups)
