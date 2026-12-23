"""一组线性层的所有组件共享槽号。状态内容由执行层负责初始化。"""

from .state_allocator import StateAllocator


class LinearStateManager:
    def __init__(self, group_id: str, num_slots: int) -> None:
        self.group_id = group_id
        self.allocator = StateAllocator(num_slots)
        self.req_to_slot: dict[str, int] = {}

    def can_allocate(self, request_id: str, computed: int) -> bool:
        if request_id in self.req_to_slot:
            return True
        if computed:
            raise RuntimeError(f"{request_id} 在 {self.group_id} 缺少已计算前缀的状态")
        return self.allocator.can_allocate()

    def allocate(self, request_id: str) -> int:
        """仅在请求首次进入该组时调用。刚回收的槽也需要重新初始化。"""
        if request_id in self.req_to_slot:
            raise RuntimeError("请求已持有状态槽")
        slot = self.allocator.allocate()
        self.req_to_slot[request_id] = slot
        return slot

    def free(self, request_id: str) -> None:
        slot = self.req_to_slot.get(request_id)
        if slot is not None:  # 0 也是合法槽号。
            self.allocator.free(slot)
            del self.req_to_slot[request_id]
