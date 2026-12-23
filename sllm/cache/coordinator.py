"""单线程跨组预检与增量预留。此处不参与设备计算或请求调度。"""

from dataclasses import dataclass, field

from .full_attention_manager import FullAttentionManager
from .linear_state_manager import LinearStateManager
from .plan import CachePlan
from .spec import FullAttentionSpec, LinearStateSpec


@dataclass(slots=True)
class CacheAllocation:
    request_id: str
    start: int
    end: int  # 本轮区间 [start, end)，不是执行成功的进度。
    new_block_ids: dict[str, list[int]] = field(default_factory=dict)  # 只含扩容的组。
    state_slots: dict[str, int] = field(default_factory=dict)  # 全部状态组。
    slots_to_initialize: dict[str, int] = field(default_factory=dict)  # 只含新槽。


class CacheCoordinator:
    def __init__(self, plan: CachePlan) -> None:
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

    def capacity(self, request_id: str, computed: int, limit: int) -> int:
        """各组独立持有资源，最大可写入量取交集。查询不创建请求映射。"""
        for group in self.state_groups.values():
            if not group.can_allocate(request_id, computed):
                return 0
        for group in self.kv_groups.values():
            limit = min(limit, group.available_tokens(request_id, computed))
        return limit

    def allocate(self, request_id: str, start: int, count: int) -> CacheAllocation | None:
        if self.capacity(request_id, start, count) < count:
            return None

        result = CacheAllocation(request_id, start, start + count)
        # 只记录本轮可能变化的表长和新槽所属组，避免备份完整历史。
        old_lengths: dict[str, int] = {}
        new_states: list[LinearStateManager] = []
        try:
            for gid, kv in self.kv_groups.items():
                old = len(kv.req_to_blocks.get(request_id, ()))
                needed = kv.required_blocks(result.end) - old
                if needed > 0:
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

    def free(self, request_id: str) -> None:
        for kv in self.kv_groups.values():
            kv.free(request_id)
        for state in self.state_groups.values():
            state.free(request_id)
