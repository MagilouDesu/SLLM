"""执行端的物理块编号副本。分配与引用计数仍然只由 CacheManager 负责。"""

from itertools import chain

import torch

from sllm.cache import CachePlan, FullAttentionSpec, StateAllocator

from .scheduler_output import SchedulerOutput


class BlockTables:
    def __init__(self, plan: CachePlan, max_num_seqs: int, max_model_len: int,
                 device: torch.device):
        self.device = device
        self.max_model_len = max_model_len
        self.capacity = plan.capacities
        self.rows = StateAllocator(max_num_seqs)
        self.request_to_row: dict[str, int] = {}
        # 所有组共享逻辑末端位置。每组有效列数由 ceil(end / block_size) 得到。
        self.ends = [0] * max_num_seqs
        self.sizes = {g.group_id: g.spec.block_size for g in plan.groups
                      if isinstance(g.spec, FullAttentionSpec)}
        self.state_groups = self.capacity.keys() - self.sizes.keys()
        self.tables: dict[str, torch.Tensor] = {}
        for gid, size in self.sizes.items():
            width = min(self.capacity[gid], (max_model_len + size - 1) // size)
            if max_num_seqs * width > 2**31 - 1 or self.capacity[gid] > 2**31:
                raise ValueError("块编号或展平写入索引超出 int32 范围")
            self.tables[gid] = torch.full((max_num_seqs, width), -1,
                                          dtype=torch.int32, device=device)
        max_width = max((t.size(1) for t in self.tables.values()), default=0)
        self.columns = torch.arange(max_width, device=device, dtype=torch.int32)

    def remove_request(self, rid: str) -> None:
        # 等待期取消可能没有行。旧列由 gather 按有效长度屏蔽，不逐行清设备。
        row = self.request_to_row.pop(rid, None)
        if row is not None:
            self.ends[row] = 0
            self.rows.free(row)

    def _validate(self, output: SchedulerOutput) -> None:
        """先查 CPU 增量，防止缺页、越界或重复绑定后写坏持久表。"""
        seen = set()
        new_count = 0
        for item in output.scheduled_requests:
            a = item.cache_allocation
            rid = a.request_id
            fresh = item.kind in ("new", "resumed")
            row = self.request_to_row.get(rid)
            if rid in seen or fresh != (row is None):
                raise ValueError(f"{rid} 请求行生命周期不匹配")
            seen.add(rid)
            new_count += fresh
            prefix = a.prefix
            if prefix is not None and (not fresh or self.state_groups or prefix.block_ids.keys() != self.sizes.keys()):
                raise ValueError(f"{rid} 非法共享前缀")
            start = (prefix.cached_tokens if prefix else 0) if fresh else self.ends[row]
            if not (0 <= start == a.start < a.end <= self.max_model_len) or len(item.token_ids) != a.end - start:
                raise ValueError(f"{rid} 输入区间不连续或超限")
            if not a.new_block_ids.keys() <= self.sizes.keys():
                raise ValueError("未知 KV 组")
            for gid, size in self.sizes.items():
                history = prefix.block_ids[gid] if prefix else ()
                delta = a.new_block_ids.get(gid, ())
                old = (start + size - 1) // size
                count = (a.end + size - 1) // size
                if prefix and (start % size or len(history) != old):
                    raise ValueError(f"{rid} 前缀整页数量错误")
                if old + len(delta) != count or count > self.tables[gid].size(1):
                    raise ValueError(f"{rid} 块表增量错误")
                for ids in (history, delta):
                    if ids and (min(ids) < 0 or max(ids) >= self.capacity[gid]):
                        raise ValueError(f"{gid} 物理块越界")
            if a.state_slots.keys() != self.state_groups or a.slots_to_initialize != (a.state_slots if fresh else {}):
                raise ValueError(f"{rid} 状态组或初始化信息不匹配")
            for gid, slot in a.state_slots.items():
                if not 0 <= slot < self.capacity[gid]:
                    raise ValueError(f"{gid} 状态槽越界")
        if new_count > self.rows.num_free_slots:
            raise ValueError("执行端请求行不足")

    def update(self, output: SchedulerOutput) -> list[int]:
        for rid in chain(output.finished_request_ids, output.preempted_request_ids):
            self.remove_request(rid)
        self._validate(output)
        rows = []
        for item in output.scheduled_requests:
            rid = item.request_id
            if rid not in self.request_to_row:
                self.request_to_row[rid] = self.rows.allocate()
            rows.append(self.request_to_row[rid])

        for gid, table in self.tables.items():
            updates = self.prepare_updates(gid, rows, output)
            if updates is not None:
                self.apply_updates(table, updates.to(self.device, non_blocking=True))
        for row, item in zip(rows, output.scheduled_requests):
            self.ends[row] = item.cache_allocation.end
        return rows

    def prepare_updates(self, gid: str, rows: list[int], output: SchedulerOutput) -> torch.Tensor | None:
        """CPU 收集展平地址和块号，整个组只需传输一个 [2, 新增块数] Tensor。"""
        indices, values = [], []
        width = self.tables[gid].size(1)
        size = self.sizes[gid]
        for row, item in zip(rows, output.scheduled_requests):
            a = item.cache_allocation
            delta = a.new_block_ids.get(gid)
            if not delta and not a.prefix:
                continue
            begin = row * width + (self.ends[row] + size - 1) // size
            if a.prefix:
                values.extend(a.prefix.block_ids[gid])
            if delta:
                values.extend(delta)
            end = row * width + (a.end + size - 1) // size
            indices.extend(range(begin, end))
        if not values:
            return None
        return torch.tensor([indices, values], dtype=torch.int32, device="cpu")

    @staticmethod
    def apply_updates(table: torch.Tensor, updates: torch.Tensor) -> None:
        table.view(-1).index_copy_(0, updates[0].long(), updates[1])

    def gather(self, gid: str, rows: torch.Tensor, seq_lens: torch.Tensor,
               min_len: int, max_len: int) -> torch.Tensor:
        """按 Batch 顺序取行，仅展开到本轮最长请求的有效列。"""
        size = self.sizes[gid]
        width = (max_len + size - 1) // size
        result = self.tables[gid][:, :width].index_select(0, rows)
        if min_len <= (width - 1) * size:
            result.masked_fill_(self.columns[:width] * size >= seq_lens[:, None], -1)
        return result


def compute_slot_mapping(table: torch.Tensor, size: int, batch_ids: torch.Tensor,
                         positions: torch.Tensor) -> torch.Tensor:
    """每个输入 Token 对应一个写槽。先转 int64，避免块号乘页长溢出。"""
    blocks = table[batch_ids, positions // size]
    return blocks.long() * size + positions % size
