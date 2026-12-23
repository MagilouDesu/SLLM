"""按完整基础段递增计算身份。一个管理器的生命周期只对应一份模型和权重。"""

from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from struct import pack

from sllm.engine.sequence import Sequence


@dataclass(frozen=True, slots=True)
class PrefixIdentity:
    # 文本请求使用空 media。多模态按出现次序提供包含位置和预处理语义的可靠标识。
    extra_keys: tuple[str, ...] = ()
    media: tuple[str | None, ...] = ()

    def root(self) -> bytes | None:
        if any(not key for key in self.media):
            return None  # 无可靠媒体身份，整条请求不读写前缀。
        payload = dumps([self.extra_keys, self.media], separators=(",", ":")).encode()
        return sha256(b"sllm-prefix-v1" + payload).digest()


def hash_steps(tokens: Sequence | list[int], parent: bytes, start: int,
               end: int, stride: int) -> Iterator[tuple[int, bytes]]:
    """parent 对应 start 之前最近的完整段。只处理新跨过的边界。"""
    for pos in range((start // stride + 1) * stride, end + 1, stride):
        chunk = tokens[pos - stride:pos]
        parent = sha256(parent + pack(f">{stride}q", *chunk)).digest()
        yield pos, parent
