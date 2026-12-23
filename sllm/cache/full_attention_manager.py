"""一组 Full Attention 层共用请求块表，实际 K/V 数据仍分层存储。"""

from .block_allocator import BlockAllocator


class FullAttentionManager:
    def __init__(self, group_id: str, block_size: int, num_blocks: int) -> None:
        self.group_id = group_id
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self.req_to_blocks: dict[str, list[int]] = {}

    def available_tokens(self, request_id: str, computed: int) -> int:
        # 已预留但尚未计算的尾部也可以写入。不能把丢失的历史当作新页补齐。
        reserved = len(self.req_to_blocks.get(request_id, ())) * self.block_size
        if computed > reserved:
            raise RuntimeError(f"{request_id} 在 {self.group_id} 缺少已计算前缀的物理块")
        return reserved - computed + self.allocator.num_free_blocks * self.block_size

    def required_blocks(self, end: int) -> int:
        """end 是本轮不含末端的位置，Prefill 和 Decode 共用同一公式。"""
        return (end + self.block_size - 1) // self.block_size

    def find(self, key: bytes) -> int | None:
        copies = self.allocator.cached.get(key)
        if not copies:
            return None
        # 优先共享仍在使用的副本，避免为重复 Hash 多占一个空闲块。
        first = next(iter(copies))
        if len(copies) == 1:
            return first
        return next((i for i in copies if self.allocator.blocks[i].ref_count), first)

    def attach(self, request_id: str, ids: list[int]) -> None:
        self.allocator.touch(ids)
        self.req_to_blocks[request_id] = ids.copy()

    def publish(self, request_id: str, end: int, key: bytes) -> None:
        if end % self.block_size == 0:
            block_id = self.req_to_blocks[request_id][end // self.block_size - 1]
            self.allocator.publish(block_id, key)

    def extend(self, request_id: str, count: int) -> list[int]:
        """只追加缺少的块。增量与完整表使用不同列表，调用方可独立持有增量。"""
        ids = self.allocator.allocate(count)
        self.req_to_blocks.setdefault(request_id, []).extend(ids)
        return ids

    def truncate(self, request_id: str, keep: int) -> None:
        """只撤销尾部新增块。keep 为 0 时与普通释放相同。"""
        table = self.req_to_blocks.get(request_id)
        if table is None or len(table) == keep:
            return
        released = table[keep:] if keep else table
        self.allocator.free(reversed(released))
        if keep:
            del table[keep:]
        else:
            del self.req_to_blocks[request_id]

    def free(self, request_id: str) -> None:
        self.truncate(request_id, 0)

    def map_position(self, request_id: str, position: int) -> tuple[int, int, int]:
        """返回块号、块内 Token 偏移、逻辑展平槽号。映射只表示已预留，不表示已写入。"""
        if type(position) is not int or position < 0:
            raise ValueError("position 必须是非负整数")
        index, offset = divmod(position, self.block_size)
        block_id = self.req_to_blocks[request_id][index]
        return block_id, offset, block_id * self.block_size + offset
