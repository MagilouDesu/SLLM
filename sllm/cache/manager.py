"""请求级缓存入口。调用方保证活动 request_id 唯一，并在执行成功后提交进度。"""

from dataclasses import dataclass
from weakref import WeakKeyDictionary

from sllm.config import CacheConfig
from sllm.config._validation import integer
from sllm.engine.sequence import Sequence, SequenceStatus

from .coordinator import CacheAllocation, CacheCoordinator, PrefixCacheHit
from .plan import CachePlan
from .pool import CachePool
from .prefix_hash import PrefixIdentity, cached_hash_steps


@dataclass(slots=True)
class _KVProgress:
    """持有准入时的摘要链和在途预留。计算进度只读 Sequence。"""
    seq: Sequence
    hashes: list[bytes] | None
    pending: CacheAllocation | None


class CacheManager:
    def __init__(self, plan: CachePlan, config: CacheConfig | None = None,
                 pool: CachePool | None = None) -> None:
        self.config = config or CacheConfig()
        self.coordinator = CacheCoordinator(plan, pool)
        if pool is not None and pool.plan != plan:
            raise ValueError("CachePool 与 CachePlan 不匹配")
        # 混合模型不能只恢复 KV。保留用户配置，按实际计划决定本实例是否启用。
        self.prefix_enabled = (
            self.config.enable_prefix_caching
            and bool(self.coordinator.kv_groups)
            and not self.coordinator.state_groups
        )
        # 单请求可保留的完整历史上限。只有线性状态时不受 KV 容量限制。
        self.max_history_tokens = min(
            (kv.block_size * plan.capacities[gid]
             for gid, kv in self.coordinator.kv_groups.items()), default=None
        )
        self.max_state_requests = min(
            (plan.capacities[gid] for gid in self.coordinator.state_groups), default=None
        )
        # 等待请求取消时可能不会调用 free。以对象为弱键，值不能反向引用请求。
        self._hashes: WeakKeyDictionary[Sequence, tuple[PrefixIdentity, list[bytes] | None]] = WeakKeyDictionary()
        self._progress: dict[str, _KVProgress] = {}
        self.admissions = self.hits = self.reused_tokens = 0

    def _prefix_hashes(self, seq: Sequence, identity: PrefixIdentity) -> list[bytes] | None:
        if not self.prefix_enabled:
            return None
        cached = self._hashes.get(seq)
        if cached is not None and cached[0] == identity:
            return cached[1]

        root = identity.root()
        hashes = [root] if root is not None else None
        # 只保留一个身份。运行期间的其他身份查询不能替换正在提交的链。
        if seq.status == SequenceStatus.WAITING:
            self._hashes[seq] = (identity, hashes)
        return hashes

    def lookup(self, seq: Sequence, identity: PrefixIdentity) -> PrefixCacheHit:
        """查询数据命中，不占用资源。显式传 PrefixIdentity() 表示纯文本。"""
        return self.coordinator.lookup(seq, self._prefix_hashes(seq, identity))

    def plan_admission(self, seq: Sequence, limit: int,
                       identity: PrefixIdentity) -> tuple[PrefixCacheHit, int]:
        integer("limit", limit, 0)
        return self.coordinator.admission(seq, self._prefix_hashes(seq, identity), limit)

    def admit(self, seq: Sequence, limit: int, identity: PrefixIdentity, *,
              allow_partial: bool = True) -> CacheAllocation | None:
        """重新查询后再准入。无分块名额时，必须能一次处理整个未命中后缀。"""
        integer("limit", limit)
        rid = seq.request_id
        if seq.status != SequenceStatus.WAITING or self.coordinator.is_bound(rid):
            raise RuntimeError("需要尚未绑定缓存的等待请求")
        hashes = self._prefix_hashes(seq, identity)
        hit, count = self.coordinator.admission(seq, hashes, limit)
        if not count or (not allow_partial and hit.cached_tokens + count < len(seq)):
            return None
        start = hit.cached_tokens
        result = self.coordinator.allocate(rid, start, count, hit)
        if self.prefix_enabled:
            self._progress[rid] = _KVProgress(seq, hashes, result)
        self.admissions += 1
        self.hits += int(start > 0)
        self.reused_tokens += start
        return result

    def commit(self, seq: Sequence, allocation: CacheAllocation) -> None:
        """只接受执行成功、已 complete_step 的当前轮次。失败时调用 free 丢弃活动状态。"""
        if not self.prefix_enabled:
            return
        rid = seq.request_id
        progress = self._progress.get(rid)
        if (progress is None or progress.seq is not seq or progress.pending is None
                or progress.pending is not allocation or allocation.end != seq.num_computed_tokens
                or seq.status == SequenceStatus.CANCELLED):
            raise RuntimeError("缓存提交与已执行区间不匹配")
        c = self.coordinator
        if progress.hashes is not None:
            # 查询过的摘要不代表 KV 已写入。只发布本次成功计算跨过的整页。
            for pos, key in cached_hash_steps(seq, progress.hashes, allocation.start, allocation.end, c.stride):
                for kv in c.kv_groups.values():
                    kv.publish(rid, pos, key)
        progress.pending = None

    def stats(self) -> dict:
        c = self.coordinator
        return dict(
            prefix_enabled=self.prefix_enabled, admissions=self.admissions,
            hits=self.hits, reused_tokens=self.reused_tokens,
            states={gid: dict(total=g.allocator.num_slots, active=len(g.req_to_slot),
                              free=g.allocator.num_free_slots) for gid, g in c.state_groups.items()},
            kv={gid: dict(free=g.allocator.num_free_blocks, total=g.allocator.num_blocks,
                          keys=len(g.allocator.cached)) for gid, g in c.kv_groups.items()},
        )

    def clear_cache(self) -> None:
        if self.prefix_enabled:
            self.coordinator.clear_cache()

    def can_relieve(self, blocked: Sequence, victim_id: str) -> bool:
        """仅抢占时检查。释放候选请求能否给受阻组归还至少一个独占块？"""
        for kv in self.coordinator.kv_groups.values():
            if kv.available_tokens(blocked.request_id, blocked.num_computed_tokens):
                continue
            blocks = kv.allocator.blocks
            if any(blocks[i].ref_count == 1 for i in reversed(kv.req_to_blocks[victim_id])):
                return True
        return False

    def get_max_schedulable_tokens(self, seq: Sequence, limit: int) -> int:
        integer("limit", limit, 0)
        if seq.is_finished:
            return 0
        return self.coordinator.capacity(
            seq.request_id, seq.num_computed_tokens, min(limit, seq.num_uncomputed_tokens)
        )

    def can_allocate(self, seq: Sequence, num_scheduled_tokens: int) -> bool:
        integer("num_scheduled_tokens", num_scheduled_tokens)
        if seq.is_finished or num_scheduled_tokens > seq.num_uncomputed_tokens:
            return False
        return self.coordinator.capacity(
            seq.request_id, seq.num_computed_tokens, num_scheduled_tokens
        ) == num_scheduled_tokens

    def allocate_slots(self, seq: Sequence, num_scheduled_tokens: int) -> CacheAllocation | None:
        """只预留本轮的输入位置。容量不足返回 None，非法调度或内部错误抛异常。"""
        integer("num_scheduled_tokens", num_scheduled_tokens)
        if seq.is_finished or num_scheduled_tokens > seq.num_uncomputed_tokens:
            raise ValueError("请求已结束或计划数量超过待计算 Token 数")
        if not self.prefix_enabled:
            return self.coordinator.allocate(seq.request_id, seq.num_computed_tokens, num_scheduled_tokens)

        p = self._progress.get(seq.request_id)
        if (p is None or p.seq is not seq or p.pending is not None
                or seq.status != SequenceStatus.RUNNING):
            raise RuntimeError("开启前缀缓存时先 admit，每轮成功后须 commit")
        p.pending = self.coordinator.allocate(seq.request_id, seq.num_computed_tokens, num_scheduled_tokens)
        return p.pending

    def get_block_ids(self, request_id: str) -> dict[str, list[int]]:
        """显式查询才复制完整块表；未持有资源时返回空字典。"""
        return {gid: kv.req_to_blocks[request_id].copy()
                for gid, kv in self.coordinator.kv_groups.items()
                if request_id in kv.req_to_blocks}

    def get_state_slots(self, request_id: str) -> dict[str, int]:
        return {gid: state.req_to_slot[request_id]
                for gid, state in self.coordinator.state_groups.items()
                if request_id in state.req_to_slot}

    def map_position(self, request_id: str, group_id: str, position: int) -> tuple[int, int, int]:
        return self.coordinator.kv_groups[group_id].map_position(request_id, position)

    def free(self, request_id: str) -> None:
        """结束、取消、失败和抢占统一归还资源，仅已发布的完整 KV 块仍可命中。"""
        self.coordinator.free(request_id)
        progress = self._progress.pop(request_id, None)
        # 抢占时仍是 RUNNING，保留与完整 Token 历史对应的摘要，恢复时重新查块。
        if progress is not None and progress.seq.is_finished:
            self._hashes.pop(progress.seq, None)
