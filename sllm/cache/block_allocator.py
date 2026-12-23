"""单个 KV 组的 CPU 编号管理，由引擎循环串行调用。"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

from sllm.config._validation import integer


@dataclass(slots=True, eq=False)
class KVCacheBlock:
    """按对象身份比较。相同编号在不同缓存组中代表不同的块。"""

    block_id: int
    ref_count: int = 0
    block_hash: bytes | None = None  # 最后一个引用释放后，内容仍可命中。
    prev_free_block: KVCacheBlock | None = field(default=None, init=False, repr=False)
    next_free_block: KVCacheBlock | None = field(default=None, init=False, repr=False)
    # 所属队列使 remove 能在 O(1) 内拒绝其他组的节点。
    _queue: FreeBlockQueue | None = field(default=None, init=False, repr=False)


class FreeBlockQueue:
    """侵入式 FIFO。两个哨兵只用于连接，不占用真实编号。"""

    def __init__(self, blocks: Sequence[KVCacheBlock] = ()) -> None:
        self._head = KVCacheBlock(-1)
        self._tail = KVCacheBlock(-1)
        self._head.next_free_block = self._tail
        self._tail.prev_free_block = self._head
        self._size = 0
        self.append_n(blocks)

    def __len__(self) -> int:
        return self._size

    def __iter__(self) -> Iterator[KVCacheBlock]:
        """供调试和测试使用，分配时不遍历整条链表。"""
        block = self._head.next_free_block
        while block is not self._tail:
            yield block
            block = block.next_free_block

    def remove(self, block: KVCacheBlock) -> None:
        if block._queue is not self:
            raise ValueError("指定块不在本空闲队列中")
        prev, nxt = block.prev_free_block, block.next_free_block
        prev.next_free_block = nxt
        nxt.prev_free_block = prev
        block.prev_free_block = block.next_free_block = block._queue = None
        self._size -= 1

    def popleft(self) -> KVCacheBlock:
        if not self._size:
            raise IndexError("空闲块队列为空")
        first = self._head.next_free_block
        self.remove(first)
        return first

    def popleft_n(self, n: int) -> list[KVCacheBlock]:
        integer("count", n, 0)
        if n > self._size:
            raise ValueError(f"需要 {n} 个块，仅剩 {self._size} 个")

        # 一次摘下前 n 个块，逐个断开旧引用，最后只重接一次队首。
        result = []
        current = self._head.next_free_block
        for _ in range(n):
            result.append(current)
            nxt = current.next_free_block
            current.prev_free_block = current.next_free_block = current._queue = None
            current = nxt
        self._head.next_free_block = current
        current.prev_free_block = self._head
        self._size -= n
        return result

    def append(self, block: KVCacheBlock) -> None:
        if block._queue is not None or block.ref_count or block.block_id < 0:
            raise ValueError("只能归还未入队的空闲块")
        last = self._tail.prev_free_block
        last.next_free_block = block
        block.prev_free_block = last
        block.next_free_block = self._tail
        block._queue = self
        self._tail.prev_free_block = block
        self._size += 1

    def append_n(self, blocks: Sequence[KVCacheBlock]) -> None:
        # 调用方直接传入的批次可能重复，先检查整批再修改链表。
        if len(set(blocks)) != len(blocks):
            raise ValueError("重复的块对象")
        for block in blocks:
            if block._queue is not None or block.ref_count or block.block_id < 0:
                raise ValueError("只能归还未入队的空闲块")
        self._link_tail(blocks)

    def _link_tail(self, blocks: Sequence[KVCacheBlock]) -> None:
        """按输入顺序接入已经确认互异且空闲的块。"""
        last = self._tail.prev_free_block
        for block in blocks:
            last.next_free_block = block
            block.prev_free_block = last
            block._queue = self
            last = block
        last.next_free_block = self._tail
        self._tail.prev_free_block = last
        self._size += len(blocks)


class BlockAllocator:
    """一个实例对应一个 KV 组。blocks[id] 在整个生命周期中保持对象身份。"""

    def __init__(self, num_blocks: int) -> None:
        integer("num_blocks", num_blocks)
        self.num_blocks = num_blocks
        self.blocks = [KVCacheBlock(i) for i in range(num_blocks)]
        self.free_block_queue = FreeBlockQueue(self.blocks)
        self.cached: dict[bytes, dict[int, None]] = {}  # 同一前缀可有多份完整副本。

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_queue)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - self.num_free_blocks

    def can_allocate(self, count: int) -> bool:
        integer("count", count, 0)
        return count <= self.num_free_blocks

    def allocate(self, count: int) -> list[int]:
        blocks = self.free_block_queue.popleft_n(count)
        for block in blocks:
            self._evict(block)
            block.ref_count = 1
        return [block.block_id for block in blocks]

    def publish(self, block_id: int, key: bytes) -> None:
        block = self.blocks[block_id]
        if not block.ref_count or block.block_hash is not None:
            raise RuntimeError("只允许发布已持有且尚未发布的整块")
        block.block_hash = key
        self.cached.setdefault(key, {})[block_id] = None

    def _evict(self, block: KVCacheBlock) -> None:
        key = block.block_hash
        if key is not None:
            copies = self.cached[key]
            del copies[block.block_id]
            if not copies:
                del self.cached[key]
            block.block_hash = None

    def clear_cache(self) -> None:
        for block in self.free_block_queue:
            self._evict(block)

    def touch(self, block_ids: Sequence[int]) -> None:
        """重新持有已命中的整块。与 retain 不同，允许从空闲队列重新激活。"""
        if len(set(block_ids)) != len(block_ids):
            raise ValueError("重复的缓存块")
        for i in block_ids:
            if not 0 <= i < self.num_blocks or self.blocks[i].block_hash is None:
                raise ValueError("无效缓存块")
        for i in block_ids:
            block = self.blocks[i]
            if block.ref_count == 0:
                self.free_block_queue.remove(block)
            block.ref_count += 1

    def _occupied(self, block_ids: Iterable[int]) -> list[KVCacheBlock]:
        """一个批次对每块只操作一次。先完成整批校验，避免后半段失败时部分提交。"""
        blocks = []
        seen = set()
        for i in block_ids:
            if type(i) is not int or not 0 <= i < self.num_blocks:
                raise ValueError(f"非法物理块编号 {i!r}")
            if i in seen or self.blocks[i].ref_count == 0:
                raise ValueError(f"物理块 {i} 重复或已空闲")
            seen.add(i)
            blocks.append(self.blocks[i])
        return blocks

    def retain(self, block_ids: Iterable[int]) -> None:
        for block in self._occupied(block_ids):
            block.ref_count += 1

    def free(self, block_ids: Iterable[int]) -> None:
        # 同一块的最后一个引用释放时才归队，保持调用方指定的顺序。
        released = []
        for block in self._occupied(block_ids):
            block.ref_count -= 1
            if block.ref_count == 0:
                released.append(block)
        if released:
            self.free_block_queue._link_tail(released)
