"""B1 同步调度。单一调用方串行驱动 add / schedule / complete_step / cancel。"""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice
from typing import Literal

from sllm.cache import CacheAllocation, CacheManager, PrefixIdentity
from sllm.config import SchedulerConfig
from sllm.config._validation import integer, name_string

from .budget import fair_budget
from .scheduler_output import ScheduledRequest, SchedulerOutput
from .sequence import Sequence, SequenceStatus


@dataclass(slots=True)
class _Candidate:
    seq: Sequence
    remaining: int  # 扣除已计算或预计命中的前缀后，完成历史所需的输入数。
    demand: int     # 本轮受预算、分块上限和当前可用缓存约束的需求。


class Scheduler:
    def __init__(self, config: SchedulerConfig, cache: CacheManager, max_model_len: int):
        if config.async_scheduling or config.policy != "fcfs":
            raise NotImplementedError("B1 只支持同步 FCFS 调度")
        integer("max_model_len", max_model_len)
        self.config = config
        self.cache = cache
        self.max_model_len = max_model_len
        self._max_running = min(config.max_num_seqs, cache.max_state_requests or config.max_num_seqs)
        self.requests: dict[str, Sequence] = {}
        self._identities: dict[str, PrefixIdentity] = {}
        # 只存 ID 和调度阶段。OrderedDict 允许移除窗口中间项或把被抢占者放回队首。
        self.waiting: OrderedDict[str, Literal["new", "resumed"]] = OrderedDict()
        self.running: dict[str, Literal["prefill", "decode"]] = {}
        self._batch: SchedulerOutput | None = None
        self._reserved: set[str] = set()
        self._cancelled: set[str] = set()
        self._finished: list[str] = []
        self._prefer_prefill = False
        self._bypassed: str | None = None
        self._skips = 0

    def add(self, seq: Sequence, identity: PrefixIdentity = PrefixIdentity()) -> None:
        rid = seq.request_id
        name_string("request_id", rid)
        if rid in self.requests or seq.status != SequenceStatus.WAITING:
            raise ValueError("只能提交 ID 唯一的等待请求")
        if len(seq) + seq.max_new_tokens - seq.num_output_tokens > self.max_model_len:
            raise ValueError("输入与请求的输出预算超过上下文上限")
        if self.cache.max_history_tokens is not None and len(seq) > self.cache.max_history_tokens:
            raise ValueError("输入超过单请求 KV 容量")
        cfg = self.config
        cap = cfg.max_waiting_requests
        if cap == 0:
            # 零排队只接受下一轮确定能直接接纳的一项，不提前占用物理资源。
            if self.waiting or self.running or self._batch:
                raise OverflowError("零等待模式下当前无法保证立即接纳")
        elif cap is not None and len(self.waiting) >= cap:
            raise OverflowError("等待队列已满")
        if not cfg.enable_chunked_prefill and len(seq) > cfg.max_num_batched_tokens:
            if len(seq) - self.cache.lookup(seq, identity).cached_tokens > cfg.max_num_batched_tokens:
                raise ValueError("关闭分块时未命中部分必须能在一轮内完成")
        self.requests[rid] = seq
        self._identities[rid] = identity
        self.waiting[rid] = "new"

    def _finish(self, rid: str) -> None:
        if rid in self.running:
            self.cache.free(rid)
            del self.running[rid]
        else:
            del self.waiting[rid]
        del self.requests[rid], self._identities[rid]
        self._finished.append(rid)

    def cancel(self, request_id: str) -> bool:
        seq = self.requests.get(request_id)
        if seq is None:
            return False
        if request_id in self._reserved:
            # 已交付的槽要等当前执行者退出才可复用。
            self._cancelled.add(request_id)
        else:
            seq.cancel()
            self._finish(request_id)
        return True

    def schedule(self) -> SchedulerOutput:
        if self._batch is not None:
            raise RuntimeError("请先提交或中止上一批")
        out = SchedulerOutput(finished_request_ids=self._finished)
        self._finished = []
        cfg = self.config
        try:
            # 关闭混批时两个阶段轮流先选；首选阶段无法执行则让另一阶段推进。
            if not cfg.enable_mixed_batch and self._prefer_prefill:
                self._schedule_prefill(out)
            if not out.scheduled_requests:
                self._schedule_decode(out)
                if cfg.enable_mixed_batch or (not out.scheduled_requests and not self._prefer_prefill):
                    self._schedule_prefill(out)
            if out.scheduled_requests:
                self._batch = out
                self._prefer_prefill = out.scheduled_requests[0].kind == "decode"
            elif self.requests and not out.errors:
                raise RuntimeError("缓存不足，当前无请求可推进，请取消请求或检查抢占配置")
        except Exception:
            # 计划未交付，释放已预留部分。缓存层负责单次跨组申请的回滚。
            self._finished[:0] = out.finished_request_ids
            for rid in list(self._reserved):
                self.requests[rid].cancel()
                self._finish(rid)
            self._reserved.clear()
            raise
        return out

    def _record(self, out: SchedulerOutput, seq: Sequence, alloc: CacheAllocation) -> None:
        rid = seq.request_id
        if rid in self.waiting:
            kind = self.waiting.pop(rid)
            seq.start(alloc.start)
            self.running[rid] = "prefill"
        else:
            kind = self.running[rid]
        self._reserved.add(rid)
        item = ScheduledRequest(kind, seq[alloc.start:alloc.end], alloc.end == len(seq), alloc)
        out.scheduled_requests.append(item)
        out.total_num_scheduled_tokens += item.num_scheduled_tokens

    def _make_room(self, seq: Sequence, out: SchedulerOutput) -> bool:
        """只为已运行请求扩容。每次至少移除一个未排入本轮的受阻组占用者。"""
        if self.cache.config.preemption_mode == "disabled":
            return False
        for victim in reversed(list(self.running)):
            if victim == seq.request_id or victim in self._reserved:
                continue
            if not self.cache.can_relieve(seq, victim):
                continue
            self.cache.free(victim)
            self.requests[victim].preempt()
            del self.running[victim]
            self.waiting[victim] = "resumed"
            self.waiting.move_to_end(victim, last=False)
            out.preempted_request_ids.append(victim)
            if self.cache.can_allocate(seq, 1):
                return True
        return False

    def _schedule_decode(self, out: SchedulerOutput) -> None:
        # 只有上一轮成功采样的请求进入 Decode。恢复历史的最后一个 Token 仍属 Prefill。
        for rid in list(self.running):
            if self.running.get(rid) != "decode":
                continue
            seq = self.requests[rid]
            if self.cache.max_history_tokens is not None and len(seq) > self.cache.max_history_tokens:
                out.errors[rid] = "生成后的历史超过单请求 KV 容量"
                self.cancel(rid)
                continue
            alloc = self.cache.allocate_slots(seq, 1)
            if alloc is None and self._make_room(seq, out):
                alloc = self.cache.allocate_slots(seq, 1)
            if alloc is not None:
                self._record(out, seq, alloc)

    def _waiting_candidate(self, rid: str, limit: int, out: SchedulerOutput) -> _Candidate | None:
        seq = self.requests[rid]
        hit, demand = self.cache.plan_admission(seq, limit, self._identities[rid])
        remaining = len(seq) - hit.cached_tokens
        if not self.config.enable_chunked_prefill and remaining > self.config.max_num_batched_tokens:
            # 例如等待时原有效前缀已被淘汰，或被抢占后的历史已长于一轮。
            out.errors[rid] = "关闭分块时无法在一轮内重放历史"
            self.cancel(rid)
            return None
        return _Candidate(seq, remaining, demand) if demand else None

    def _select_prefills(self, out: SchedulerOutput, budget: int) -> list[_Candidate]:
        cfg = self.config
        limit = min(budget, cfg.max_prefill_tokens_per_request or budget)
        candidates = []
        active = 0
        for rid in list(self.running):
            if self.running.get(rid) != "prefill":
                continue
            seq = self.requests[rid]
            n = self.cache.get_max_schedulable_tokens(seq, limit)
            if not n and not (candidates or out.scheduled_requests or "decode" in self.running.values()):
                if self._make_room(seq, out):
                    n = self.cache.get_max_schedulable_tokens(seq, limit)
            if n:
                candidates.append(_Candidate(seq, seq.num_uncomputed_tokens, n))
            active += 1

        slots = self._max_running - len(self.running)
        if not slots or not self.waiting or out.preempted_request_ids:
            return candidates

        # 有界窗口，队首先后被绕过三轮后暂停补位，让已有请求排空。
        head = next(iter(self.waiting))
        window = 1 if head == self._bypassed and self._skips >= 3 else max(16, 2 * cfg.max_num_seqs)
        # 以所有名额都用满时的均分值估算能收尾的老请求。最终以实际分配为准。
        share = budget // (len(candidates) + slots)
        partial = cfg.max_num_partial_prefills - active + sum(
            c.remaining <= min(c.demand, share) for c in candidates
        )
        left = budget
        for rid in list(islice(self.waiting, window)):
            c = self._waiting_candidate(rid, limit, out)
            if c is None:
                continue
            if not cfg.enable_chunked_prefill:
                if c.demand < c.remaining or c.remaining > left:
                    continue
                left -= c.remaining
            elif c.remaining > min(c.demand, budget // (len(candidates) + 2)):
                # 可与下一项一起完成的短输入不预占分块名额。
                if partial:
                    partial -= 1
                elif c.remaining > min(c.demand, budget // (len(candidates) + 1)):
                    continue
            candidates.append(c)
            slots -= 1
            if not slots or not left:
                break
        return candidates

    def _schedule_prefill(self, out: SchedulerOutput) -> None:
        cfg = self.config
        budget = cfg.max_num_batched_tokens - out.total_num_scheduled_tokens
        if not budget:
            return
        head = next(iter(self.waiting), None)
        candidates = self._select_prefills(out, budget)
        if not candidates:
            return

        partial = sum(phase == "prefill" for phase in self.running.values())
        free = cfg.max_num_partial_prefills - partial
        if cfg.enable_chunked_prefill:
            grants = fair_budget([c.demand for c in candidates], budget)
            # 新的长请求最多使用空余名额。后来加入的短项可能降低水位，剔除
            # 无法完成且没有名额的候选后只需再分一次，剩余请求的水位只会上升。
            kept = []
            slots = free
            for c, n in zip(candidates, grants):
                if c.seq.request_id in self.running:
                    slots += int(n == c.remaining)
                elif n < c.remaining:
                    if not slots:
                        continue
                    slots -= 1
                kept.append(c)
            if len(kept) < len(candidates):
                candidates = kept
                grants = fair_budget([c.demand for c in candidates], budget)
        else:
            grants = [c.remaining for c in candidates]

        carry = 0
        admitted = False
        for c, grant in zip(candidates, grants):
            seq = c.seq
            rid = seq.request_id
            carry += grant
            if not carry:
                continue
            if rid in self.waiting:
                # 其他请求可能已占用了同一批空闲块，甚至换出了原来命中的前缀。
                alloc = self.cache.admit(seq, min(carry, c.demand), self._identities[rid],
                                         allow_partial=cfg.enable_chunked_prefill and free > 0)
                if alloc is None:
                    continue
                admitted = True
                free -= int(alloc.end < len(seq))
            else:
                n = self.cache.get_max_schedulable_tokens(seq, min(carry, c.demand))
                if not n:
                    continue
                alloc = self.cache.allocate_slots(seq, n)
                if alloc is None:
                    continue
                free += int(alloc.end == len(seq))
            self._record(out, seq, alloc)
            carry -= alloc.end - alloc.start

        if admitted and head in self.waiting:
            self._skips = self._skips + 1 if self._bypassed == head else 1
            self._bypassed = head
        elif head != self._bypassed or head not in self.waiting:
            self._bypassed = None
            self._skips = 0

    def complete_step(self, output: SchedulerOutput, sampled: dict[str, int]) -> None:
        """执行结束后按 ID 提交。整批先校验，错误的采样映射可以更正或 fail_step。"""
        if output is not self._batch or self._batch is None:
            raise RuntimeError("没有对应的在途批次")
        expected = {r.request_id for r in output.scheduled_requests if r.needs_sampling}
        if not expected - self._cancelled <= sampled.keys() <= expected:
            raise ValueError("采样结果与本轮请求不匹配")
        if any(type(t) is not int or t < 0 for t in sampled.values()):
            raise ValueError("无效的采样 Token")

        for item in output.scheduled_requests:
            rid = item.request_id
            seq = self.requests[rid]
            if rid in self._cancelled:
                seq.cancel()
            else:
                seq.complete_step(item.num_scheduled_tokens, sampled.get(rid))
                self.cache.commit(seq, item.cache_allocation)
            if seq.is_finished:
                self._finish(rid)
            elif item.needs_sampling:
                self.running[rid] = "decode"
        self._reserved.clear()
        self._cancelled.clear()
        self._batch = None

    def fail_step(self, output: SchedulerOutput) -> None:
        """执行者已停止访问本批缓存。丢弃整批受影响的活动状态，不发布本轮 KV。"""
        if output is not self._batch or self._batch is None:
            raise RuntimeError("没有对应的在途批次")
        for item in output.scheduled_requests:
            rid = item.request_id
            self.requests[rid].cancel()
            self._finish(rid)
        self._reserved.clear()
        self._cancelled.clear()
        self._batch = None
