"""缓存规格、物理布局、设备存储、组内编号与请求资源管理。"""

from .block_allocator import BlockAllocator, FreeBlockQueue, KVCacheBlock
from .coordinator import CacheAllocation, CacheCoordinator, PrefixCacheHit
from .prefix_hash import PrefixIdentity
from .full_attention_manager import FullAttentionManager
from .linear_state_manager import LinearStateManager
from .manager import CacheManager
from .group import CacheGroup, group_layers
from .plan import CachePlan, CacheTensor
from .pool import CachePool
from .spec import CacheSpec, FullAttentionSpec, LinearStateSpec, StateTensorSpec
from .state_allocator import StateAllocator

__all__ = [
    "CacheSpec", "FullAttentionSpec", "StateTensorSpec", "LinearStateSpec",
    "CacheGroup", "group_layers", "CacheTensor", "CachePlan", "CachePool",
    "KVCacheBlock", "FreeBlockQueue", "BlockAllocator", "StateAllocator",
    "PrefixCacheHit", "PrefixIdentity",
    "CacheAllocation", "CacheCoordinator", "CacheManager",
    "FullAttentionManager", "LinearStateManager",
]
