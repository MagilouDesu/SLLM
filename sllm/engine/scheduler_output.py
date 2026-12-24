"""一次同步调度的 CPU 数据。只传本轮输入和缓存增量。"""

from dataclasses import dataclass, field
from typing import Literal

from sllm.cache import CacheAllocation


@dataclass(slots=True)
class ScheduledRequest:
    kind: Literal["new", "resumed", "prefill", "decode"]
    token_ids: list[int]  # [start, end)，已命中部分不传，Decode 只传一个 ID。
    needs_sampling: bool
    cache_allocation: CacheAllocation

    @property
    def request_id(self) -> str:
        return self.cache_allocation.request_id

    @property
    def start_pos(self) -> int:
        return self.cache_allocation.start

    @property
    def num_scheduled_tokens(self) -> int:
        return self.cache_allocation.end - self.start_pos


@dataclass(slots=True)
class SchedulerOutput:
    scheduled_requests: list[ScheduledRequest] = field(default_factory=list)
    total_num_scheduled_tokens: int = 0
    # 上轮提交后退出的 ID 先清理，再处理同名的新请求。
    finished_request_ids: list[str] = field(default_factory=list)
    preempted_request_ids: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
