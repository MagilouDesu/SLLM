"""单条请求的逻辑状态。由执行循环串行更新，设备缓存由外部管理。"""

from collections.abc import Iterable, Sequence as TokenSequence
from enum import Enum
from typing import Literal


class SequenceStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"


FinishReason = Literal["stop", "length", "cancelled"]


def _check_token(token_id: int) -> None:
    if type(token_id) is not int or token_id < 0:
        raise ValueError("Token IDs must be non-negative integers")


class Sequence:
    """保存按顺序排列的输入和输出。request_id 由调用方分配并检查唯一性。"""

    def __init__(
        self,
        request_id: str,
        prompt_token_ids: TokenSequence[int],
        max_new_tokens: int,
        eos_token_ids: Iterable[int] = (),
    ) -> None:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("A non-empty request ID is required")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(prompt_token_ids, TokenSequence) or not prompt_token_ids:
            raise ValueError("An ordered, non-empty prompt is required")

        self._prompt = tuple(prompt_token_ids)
        for token in self._prompt:
            _check_token(token)
        eos = tuple(eos_token_ids)
        for token in eos:
            _check_token(token)

        self._request_id = request_id
        self._max_new_tokens = max_new_tokens
        self._eos_token_ids = frozenset(eos)
        self._output: list[int] = []
        self._computed = 0
        self._status = SequenceStatus.WAITING
        self._finish_reason: FinishReason | None = None

    @property
    def request_id(self) -> str:
        return self._request_id

    @property
    def max_new_tokens(self) -> int:
        return self._max_new_tokens

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self._eos_token_ids

    @property
    def prompt_token_ids(self) -> tuple[int, ...]:
        return self._prompt

    @property
    def output_token_ids(self) -> tuple[int, ...]:
        """返回只读快照，避免调用方绕过结束条件追加 Token。"""
        return tuple(self._output)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self._prompt)

    @property
    def num_output_tokens(self) -> int:
        return len(self._output)

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def num_computed_tokens(self) -> int:
        """当前可复用的连续前缀长度，包含已恢复的缓存命中部分。"""
        return self._computed

    @property
    def num_uncomputed_tokens(self) -> int:
        # 最后一个输出即使触发结束，也尚未作为输入参加下一轮计算。
        return self.num_tokens - self._computed

    @property
    def uncomputed_token_ids(self) -> tuple[int, ...]:
        """按逻辑顺序取得未计算后缀。正常 Decode 只取最后一个输出。"""
        if self._computed < self.num_prompt_tokens:
            return self._prompt[self._computed:] + tuple(self._output)
        return tuple(self._output[self._computed - self.num_prompt_tokens:])

    @property
    def status(self) -> SequenceStatus:
        return self._status

    @property
    def finish_reason(self) -> FinishReason | None:
        return self._finish_reason

    @property
    def is_finished(self) -> bool:
        return self._finish_reason is not None

    def start(self, cached_tokens: int = 0) -> None:
        """首次运行或抢占后恢复。只接收外部确认全部缓存状态可用的前缀。"""
        if self._status != SequenceStatus.WAITING:
            raise RuntimeError("Only a waiting sequence can start")
        # 仅恢复缓存时，至少需要重算最后一个 Token 才能得到下一步 logits。
        if type(cached_tokens) is not int or not 0 <= cached_tokens < self.num_tokens:
            raise ValueError("A cached prefix must leave at least one input token")
        self._computed = cached_tokens
        self._status = SequenceStatus.RUNNING

    def complete_step(self, num_computed: int, next_token_id: int | None = None) -> None:
        """提交本轮实际算完的输入数。仅在算到序列末尾时提交一个新输出。"""
        if self._status != SequenceStatus.RUNNING:
            raise RuntimeError("Only a running sequence can complete a step")
        if type(num_computed) is not int or not 1 <= num_computed <= self.num_uncomputed_tokens:
            raise ValueError("Invalid number of newly computed tokens")
        at_end = num_computed == self.num_uncomputed_tokens
        if at_end != (next_token_id is not None):
            raise ValueError("Provide a next token exactly when the input is fully computed")
        if next_token_id is not None:
            _check_token(next_token_id)

        # 先校验整轮结果，再推进游标。新采样的 Token 留给下一轮计算。
        self._computed += num_computed
        if next_token_id is None:
            return
        self._output.append(next_token_id)
        if next_token_id in self._eos_token_ids:
            self._finish_reason = "stop"
        elif self.num_output_tokens == self._max_new_tokens:
            self._finish_reason = "length"
        if self.is_finished:
            self._status = SequenceStatus.FINISHED

    def preempt(self) -> None:
        """丢弃计算进度，保留输入和已有输出，供下次按相同历史重算。"""
        if self._status != SequenceStatus.RUNNING:
            raise RuntimeError("Only a running sequence can be preempted")
        self._computed = 0
        self._status = SequenceStatus.WAITING

    def cancel(self) -> None:
        """取消排队中或运行中的请求。重复通知不覆盖原始结束原因。"""
        if not self.is_finished:
            self._status = SequenceStatus.CANCELLED
            self._finish_reason = "cancelled"
