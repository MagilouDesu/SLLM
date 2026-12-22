"""缓存规格、物理布局、设备存储与组内编号管理。"""

from .block_allocator import BlockAllocator, FreeBlockQueue, KVCacheBlock
from .group import CacheGroup, group_layers
from .plan import CachePlan, CacheTensor
from .pool import CachePool
from .spec import CacheSpec, FullAttentionSpec, LinearStateSpec, StateTensorSpec
from .state_allocator import StateAllocator

__all__ = [
    "CacheSpec", "FullAttentionSpec", "StateTensorSpec", "LinearStateSpec",
    "CacheGroup", "group_layers", "CacheTensor", "CachePlan", "CachePool",
    "KVCacheBlock", "FreeBlockQueue", "BlockAllocator", "StateAllocator",
]
