"""并发、计算预算和排队策略。配置不记录正在运行的请求。"""

from dataclasses import dataclass

from ._validation import choice, flags, integer


@dataclass(frozen=True)
class SchedulerConfig:
    # Scheduler 每轮最多处理的请求数。默认 16，便于单机验证连续合批。
    max_num_seqs: int = 16
    # 每轮所有请求共享的新增计算 Token 数。默认 4096，独立于单请求总上下文。
    max_num_batched_tokens: int = 4096
    # 允许长输入分多轮计算，默认开启，避免长请求必须整段放进一轮。
    enable_chunked_prefill: bool = True
    # 允许同一轮混合 Prefill 与 Decode。默认开启，关闭后仍可同阶段多请求合批。
    enable_mixed_batch: bool = True
    # 每请求每轮 Prefill 的 Token 上限。None 只受本轮剩余预算限制。
    max_prefill_tokens_per_request: int | None = None
    # 调度顺序。默认先来先服务，priority 需要请求侧携带优先级。
    policy: str = "fcfs"
    # 等待队列容量，单位请求。None 不设额外限制，0 表示只接受可立即运行的请求。
    max_waiting_requests: int | None = None
    # 是否重叠调度和执行。默认同步便于调试，与连续合批无关。
    async_scheduling: bool = False
    # 跨轮保留的部分 Prefill 上限。实际还受 max_num_seqs 限制。
    max_num_partial_prefills: int = 4

    def __post_init__(self) -> None:
        integer("max_num_seqs", self.max_num_seqs)
        integer("max_num_batched_tokens", self.max_num_batched_tokens)
        integer("max_num_partial_prefills", self.max_num_partial_prefills)
        flags(enable_chunked_prefill=self.enable_chunked_prefill,
              enable_mixed_batch=self.enable_mixed_batch, async_scheduling=self.async_scheduling)
        choice("policy", self.policy, "fcfs", "priority")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens 至少应容纳每个并发请求的一个 Token")
        if self.max_waiting_requests is not None:
            integer("max_waiting_requests", self.max_waiting_requests, 0)
        cap = self.max_prefill_tokens_per_request
        if cap is not None:
            integer("max_prefill_tokens_per_request", cap)
            if not self.enable_chunked_prefill or cap > self.max_num_batched_tokens:
                raise ValueError("单请求分块上限需要启用分块且不能超过整批预算")

    def check_context(self, length: int) -> None:
        if not self.enable_chunked_prefill and length > self.max_num_batched_tokens:
            raise ValueError("关闭分块时 max_num_batched_tokens 必须覆盖 max_model_len")
        if self.max_prefill_tokens_per_request and self.max_prefill_tokens_per_request > length:
            raise ValueError("单请求分块上限不能超过 max_model_len")
