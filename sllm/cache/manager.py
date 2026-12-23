"""请求级缓存入口。调用方保证活动 request_id 唯一，并在执行成功后提交进度。"""

from sllm.config._validation import integer
from sllm.engine.sequence import Sequence

from .coordinator import CacheAllocation, CacheCoordinator
from .plan import CachePlan


class CacheManager:
    def __init__(self, plan: CachePlan) -> None:
        self.coordinator = CacheCoordinator(plan)

    def get_max_schedulable_tokens(self, seq: Sequence, limit: int) -> int:
        integer("limit", limit, 0)
        if seq.is_finished:
            return 0
        return self.coordinator.capacity(
            seq.request_id, seq.num_computed_tokens, min(limit, seq.num_uncomputed_tokens)
        )

    def can_allocate(self, seq: Sequence, num_scheduled_tokens: int) -> bool:
        integer("num_scheduled_tokens", num_scheduled_tokens)
        if seq.is_finished or num_scheduled_tokens > seq.num_uncomputed_tokens:
            return False
        return self.coordinator.capacity(
            seq.request_id, seq.num_computed_tokens, num_scheduled_tokens
        ) == num_scheduled_tokens

    def allocate_slots(self, seq: Sequence, num_scheduled_tokens: int) -> CacheAllocation | None:
        """只预留本轮的输入位置。容量不足返回 None，非法调度或内部错误抛异常。"""
        integer("num_scheduled_tokens", num_scheduled_tokens)
        if seq.is_finished or num_scheduled_tokens > seq.num_uncomputed_tokens:
            raise ValueError("请求已结束或计划数量超过待计算 Token 数")
        return self.coordinator.allocate(seq.request_id, seq.num_computed_tokens, num_scheduled_tokens)

    def get_block_ids(self, request_id: str) -> dict[str, list[int]]:
        """显式查询才复制完整块表；未持有资源时返回空字典。"""
        return {gid: kv.req_to_blocks[request_id].copy()
                for gid, kv in self.coordinator.kv_groups.items()
                if request_id in kv.req_to_blocks}

    def get_state_slots(self, request_id: str) -> dict[str, int]:
        return {gid: state.req_to_slot[request_id]
                for gid, state in self.coordinator.state_groups.items()
                if request_id in state.req_to_slot}

    def map_position(self, request_id: str, group_id: str, position: int) -> tuple[int, int, int]:
        return self.coordinator.kv_groups[group_id].map_position(request_id, position)

    def free(self, request_id: str) -> None:
        """结束、取消、抢占共用。未分配或已释放的请求无需处理。"""
        self.coordinator.free(request_id)
