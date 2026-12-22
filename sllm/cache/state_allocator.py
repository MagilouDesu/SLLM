"""每个活动请求在一个线性状态组中独占一个槽，直至显式释放。"""

from collections import deque

from sllm.config._validation import integer


class StateAllocator:
    def __init__(self, num_slots: int) -> None:
        integer("num_slots", num_slots)
        self.num_slots = num_slots
        self._free = deque(range(num_slots))
        self._used = bytearray(num_slots)  # 每槽一字节，O(1) 识别重复释放。

    @property
    def num_free_slots(self) -> int:
        return len(self._free)

    @property
    def num_used_slots(self) -> int:
        return self.num_slots - self.num_free_slots

    def can_allocate(self) -> bool:
        return bool(self._free)

    def allocate(self) -> int:
        if not self._free:
            raise ValueError("没有空闲状态槽")
        slot_id = self._free.popleft()
        self._used[slot_id] = 1
        return slot_id

    def free(self, slot_id: int) -> None:
        if type(slot_id) is not int or not 0 <= slot_id < self.num_slots:
            raise ValueError(f"非法状态槽编号 {slot_id!r}")
        if not self._used[slot_id]:
            raise ValueError(f"状态槽 {slot_id} 已空闲")
        self._used[slot_id] = 0
        self._free.append(slot_id)
