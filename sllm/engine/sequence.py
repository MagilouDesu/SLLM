"""一条请求的 Token 历史和计算进度，由执行循环串行更新。"""

from collections.abc import Iterable, Sequence as TokenSequence
from enum import Enum
from typing import Literal


class SequenceStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"


FinishReason = Literal["stop", "length", "cancelled"]


class Sequence:
    """输入和输出共用一份历史，num_prompt_tokens 是两者的固定分界。"""

    def __init__(
        self,
        request_id: str,
        prompt_token_ids: TokenSequence[int],
        max_new_tokens: int,
        eos_token_ids: Iterable[int] = (),
    ) -> None:
        if not prompt_token_ids:
            raise ValueError("Empty prompt")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")

        self.request_id = request_id
        self.max_new_tokens = max_new_tokens
        self.eos_token_ids = frozenset(eos_token_ids)

        self._token_ids: list[int] = list(prompt_token_ids)
        self.num_prompt_tokens = len(self._token_ids)
        self.last_token_id = self._token_ids[-1]
        self.num_computed_tokens = 0
        self.status = SequenceStatus.WAITING
        self.finish_reason: FinishReason | None = None

    def __len__(self) -> int:
        return len(self._token_ids)

    def __getitem__(self, index: int | slice) -> int | list[int]:
        return self._token_ids[index]

    @property
    def num_tokens(self) -> int:
        return len(self._token_ids)

    @property
    def num_output_tokens(self) -> int:
        return self.num_tokens - self.num_prompt_tokens

    @property
    def num_uncomputed_tokens(self) -> int:
        return self.num_tokens - self.num_computed_tokens

    # 以下三个切片只复制所需区间。Decode 只读末尾时直接用 last_token_id。
    @property
    def prompt_token_ids(self) -> list[int]:
        return self._token_ids[:self.num_prompt_tokens]

    @property
    def output_token_ids(self) -> list[int]:
        return self._token_ids[self.num_prompt_tokens:]

    @property
    def uncomputed_token_ids(self) -> list[int]:
        return self._token_ids[self.num_computed_tokens:]

    @property
    def is_finished(self) -> bool:
        return self.finish_reason is not None

    def start(self, cached_tokens: int = 0) -> None:
        """启动或恢复请求。缓存前缀由外部确认，至少留一个输入用于得到 logits。"""
        if self.status != SequenceStatus.WAITING:
            raise RuntimeError("Only a waiting sequence can start")
        if type(cached_tokens) is not int or not 0 <= cached_tokens < self.num_tokens:
            raise ValueError("Invalid cached prefix length")
        self.num_computed_tokens = cached_tokens
        self.status = SequenceStatus.RUNNING

    def complete_step(self, num_computed: int, next_token_id: int | None = None) -> None:
        """提交本轮算完的输入数量，只有算完当前后缀才能追加一个采样结果。"""
        if self.status != SequenceStatus.RUNNING:
            raise RuntimeError("Only a running sequence can complete a step")
        remaining = self.num_uncomputed_tokens
        if type(num_computed) is not int or not 1 <= num_computed <= remaining:
            raise ValueError("Invalid number of computed tokens")

        if num_computed < remaining:
            if next_token_id is not None:
                raise ValueError("A partial step cannot produce a token")
            self.num_computed_tokens += num_computed
            return

        if type(next_token_id) is not int or next_token_id < 0:
            raise ValueError("A complete step requires a valid next token ID")

        # 新采样的 Token 尚未参与计算，即使它恰好触发结束。
        self._token_ids.append(next_token_id)
        self.last_token_id = next_token_id
        self.num_computed_tokens += num_computed
        if next_token_id in self.eos_token_ids:
            self.finish_reason = "stop"
        elif self.num_output_tokens == self.max_new_tokens:
            self.finish_reason = "length"
        if self.is_finished:
            self.status = SequenceStatus.FINISHED

    def preempt(self) -> None:
        """保留完整历史，重新排队后按可恢复的前缀重算。"""
        if self.status != SequenceStatus.RUNNING:
            raise RuntimeError("Only a running sequence can be preempted")
        self.num_computed_tokens = 0
        self.status = SequenceStatus.WAITING

    def cancel(self) -> None:
        if not self.is_finished:
            self.status = SequenceStatus.CANCELLED
            self.finish_reason = "cancelled"
