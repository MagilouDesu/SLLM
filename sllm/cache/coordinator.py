"""单线程跨组预检与增量预留。此处不参与设备计算或请求调度。"""

from dataclasses import dataclass, field
from math import gcd, lcm

from sllm.engine.sequence import Sequence

from .full_attention_manager import FullAttentionManager
from .linear_state_manager import LinearStateManager
from .plan import CachePlan
from .pool import CachePool
from .prefix_hash import cached_hash_steps
from .spec import FullAttentionSpec, LinearStateSpec


@dataclass(slots=True)
class PrefixCacheHit:
    """只读查询的快照，不持有引用。采用时重新查找，不能凭过期编号恢复。"""
    cached_tokens: int = 0
    key: bytes | None = None
    block_ids: dict[str, list[int]] = field(default_factory=dict)


@dataclass(slots=True)
class CacheAllocation:
    request_id: str
    start: int
    end: int  # 本轮区间 [start, end)，不是执行成功的进度。
    new_block_ids: dict[str, list[int]] = field(default_factory=dict)  # 只含扩容的组。
    state_slots: dict[str, int] = field(default_factory=dict)  # 全部状态组。
    slots_to_initialize: dict[str, int] = field(default_factory=dict)  # 只含新槽。
    # 仅首次命中时返回共享 KV 块，续算只传增量。
    prefix: PrefixCacheHit | None = None


class CacheCoordinator:
    def __init__(self, plan: CachePlan, pool: CachePool | None = None) -> None:
        self.pool = pool
        self.kv_groups: dict[str, FullAttentionManager] = {}
        self.state_groups: dict[str, LinearStateManager] = {}
        for group in plan.groups:
            gid = group.group_id
            count = plan.capacities[gid]
            if isinstance(group.spec, FullAttentionSpec):
                self.kv_groups[gid] = FullAttentionManager(gid, group.spec.block_size, count)
            elif isinstance(group.spec, LinearStateSpec):
                self.state_groups[gid] = LinearStateManager(gid, count)
            else:
                raise TypeError(f"不支持的缓存组 {gid}")

        sizes = [g.block_size for g in self.kv_groups.values()]
        self.stride = gcd(*sizes) or 1
        self.boundary = lcm(*sizes)

    def is_bound(self, request_id: str) -> bool:
        """新请求不能以同一 ID 重新取得活动请求的可写资源。"""
        return (any(request_id in g.req_to_blocks for g in self.kv_groups.values())
                or any(request_id in g.req_to_slot for g in self.state_groups.values()))

    def lookup(self, seq: Sequence, root: bytes | list[bytes] | None) -> PrefixCacheHit:
        """只复用所有 KV 组连续命中的整页，至少留下一个输入获得 logits。"""
        if root is None or self.state_groups:
            return PrefixCacheHit()
        # 直接传身份根时只做一次性查询。CacheManager 传入可增量扩展的摘要链。
        hashes = [root] if isinstance(root, bytes) else root
        tables = {gid: [] for gid in self.kv_groups}
        limit = (len(seq) - 1) // self.boundary * self.boundary
        best, digest = 0, None
        for pos, key in cached_hash_steps(seq, hashes, 0, limit, self.stride):
            for gid, kv in self.kv_groups.items():
                if pos % kv.block_size:
                    continue
                block = kv.find(key)
                if block is None:
                    break
                tables[gid].append(block)
            else:
                if pos % self.boundary == 0:
                    best, digest = pos, key
                continue
            break  # 任一组出现缺口，回退到最近的公共完整页边界。

        if not best:
            return PrefixCacheHit()
        for gid, kv in self.kv_groups.items():
            del tables[gid][best // kv.block_size:]
        return PrefixCacheHit(best, digest, tables)

    def admission(self, seq: Sequence, root: bytes | list[bytes] | None,
                  limit: int) -> tuple[PrefixCacheHit, int]:
        hit = self.lookup(seq, root)
        count = min(limit, len(seq) - hit.cached_tokens)
        if not hit.cached_tokens:
            return hit, self.capacity(seq.request_id, 0, count)
        # 已占用的共享块不消耗空闲容量，重新激活的缓存块会消耗。
        for gid, kv in self.kv_groups.items():
            alloc = kv.allocator
            reactivated = sum(alloc.blocks[i].ref_count == 0 for i in hit.block_ids[gid])
            count = min(count, (alloc.num_free_blocks - reactivated) * kv.block_size)
        return hit, count

    def capacity(self, request_id: str, computed: int, limit: int) -> int:
        """各组独立持有资源，最大可写入量取交集。查询不创建请求映射。"""
        for group in self.state_groups.values():
            if not group.can_allocate(request_id, computed):
                return 0
        for group in self.kv_groups.values():
            limit = min(limit, group.available_tokens(request_id, computed))
        return limit

    def allocate(self, request_id: str, start: int, count: int,
                 prefix: PrefixCacheHit | None = None) -> CacheAllocation | None:
        # 首轮由紧邻的 admission 完成预检，续算按已有块表检查容量。
        if prefix is None:
            if self.capacity(request_id, start, count) < count:
                return None
        elif not prefix.cached_tokens:
            prefix = None
        elif self.state_groups:
            raise ValueError("含线性状态的请求必须从零计算")

        # 复用的 KV 块或状态槽可能仍被上一条流读取。
        if self.pool is not None:
            self.pool.use_current_stream()
        result = CacheAllocation(request_id, start, start + count, prefix=prefix)
        # 只记录本轮可能变化的表长和新槽所属组，避免备份完整历史。
        old_lengths: dict[str, int] = {}
        new_states: list[LinearStateManager] = []
        try:
            for gid, kv in self.kv_groups.items():
                if prefix is not None:
                    old_lengths[gid] = 0
                    kv.attach(request_id, prefix.block_ids[gid])
                old = len(kv.req_to_blocks.get(request_id, ()))
                needed = kv.required_blocks(result.end) - old
                if needed > 0:
                    if prefix is None:
                        old_lengths[gid] = old
                    result.new_block_ids[gid] = kv.extend(request_id, needed)

            for gid, state in self.state_groups.items():
                slot = state.req_to_slot.get(request_id)
                if slot is None:
                    new_states.append(state)
                    slot = state.allocate(request_id)
                    result.slots_to_initialize[gid] = slot
                result.state_slots[gid] = slot
        except Exception:
            # A4 单次操作失败不部分提交。已完成的组只撤销本次增量。
            for state in reversed(new_states):
                state.free(request_id)
            for gid in reversed(old_lengths):
                self.kv_groups[gid].truncate(request_id, old_lengths[gid])
            raise
        return result

    def clear_cache(self) -> None:
        for kv in self.kv_groups.values():
            kv.allocator.clear_cache()

    def free(self, request_id: str) -> None:
        for kv in self.kv_groups.values():
            kv.free(request_id)
        for state in self.state_groups.values():
            state.free(request_id)
