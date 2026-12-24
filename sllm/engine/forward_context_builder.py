"""将一次同步 SchedulerOutput 打包成变长输入。每个执行实例长期持有一个 Builder。"""

from itertools import accumulate

import torch

from sllm.cache import CachePlan
from sllm.config import SchedulerConfig
from sllm.config._validation import integer

from .block_tables import BlockTables, compute_slot_mapping
from .forward_context import (
    AttentionMetadata, ForwardContext, KVCacheMetadata, LinearStateMetadata, ModelInput,
)
from .scheduler_output import SchedulerOutput


class ForwardContextBuilder:
    def __init__(self, config: SchedulerConfig, plan: CachePlan, max_model_len: int,
                 device: str | torch.device):
        integer("max_model_len", max_model_len)
        self.device = torch.device(device)
        self.config = config
        self.block_tables = BlockTables(plan, config.max_num_seqs, max_model_len, self.device)
        self._indices = torch.arange(config.max_num_batched_tokens, device=self.device)

    def _tensor(self, values: list, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device="cpu").to(self.device, non_blocking=True)

    def build(self, output: SchedulerOutput) -> tuple[ModelInput, ForwardContext]:
        items = output.scheduled_requests
        lengths = [r.num_scheduled_tokens for r in items]
        offsets = list(accumulate(lengths, initial=0))
        total = offsets[-1]
        if total != output.total_num_scheduled_tokens or total > self.config.max_num_batched_tokens:
            raise ValueError("批次 Token 总数不匹配或超出预算")

        # 即使本轮没有输入，结束和抢占通知仍须处理。
        tables = self.block_tables
        rows = tables.update(output)
        ends = [r.cache_allocation.end for r in items]
        tokens, samples, logits = [], [], []
        for r, end in zip(items, offsets[1:]):
            tokens.extend(r.token_ids)
            if r.needs_sampling:
                samples.append(r.request_id)
                logits.append(end - 1)

        # 公共小向量合并传输，最大长度保留 CPU 标量，避免回读设备。
        packed = self._tensor(offsets + lengths + ends, torch.int32)
        starts, query_lens, seq_lens = packed.split([len(items) + 1, len(items), len(items)])
        attention = AttentionMetadata(starts, query_lens, seq_lens,
                                      max(lengths, default=0), max(ends, default=0))

        # Batch 下标区分请求，positions 保留各自逻辑位置。单 Token 批也可以是 Prefill。
        batch_ids = self._indices[:len(items)]
        if total == len(items):
            positions = seq_lens.long() - 1
        else:
            batch_ids = torch.repeat_interleave(batch_ids, query_lens.long(), output_size=total)
            shift = (seq_lens - starts[1:]).long()
            positions = self._indices[:total] + shift[batch_ids]
        inputs = ModelInput(self._tensor(tokens, torch.long), positions)

        kv = {}
        row_ids = self._tensor(rows, torch.long)
        for gid, size in tables.sizes.items():
            table = tables.gather(gid, row_ids, seq_lens, min(ends, default=0), attention.max_seq_len)
            slots = compute_slot_mapping(table, size, batch_ids, positions)
            kv[gid] = KVCacheMetadata(size, table, slots)

        linear = {}
        for gid in tables.state_groups:
            slots = [r.cache_allocation.state_slots[gid] for r in items]
            init = [gid in r.cache_allocation.slots_to_initialize for r in items]
            linear[gid] = LinearStateMetadata(self._tensor(slots, torch.int32),
                                              self._tensor(init, torch.bool))

        context = ForwardContext([r.request_id for r in items], [r.kind for r in items],
                                 attention, kv, linear, self._tensor(logits, torch.long), samples)
        return inputs, context
