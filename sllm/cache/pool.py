"""CachePool 持有底层字节存储。构建视图时不转换数值、不复制、不清零。"""

import torch

from .plan import CachePlan, CacheTensor


def _view(buffer: torch.Tensor, region: CacheTensor) -> torch.Tensor:
    # 先按字节截掉尾部 Padding；view(dtype) 重新解释位模式，最后才恢复张量形状。
    raw = buffer.narrow(0, region.offset_bytes, region.data_bytes)
    tensor = raw.view(region.dtype).view(region.shape)
    if (tensor.data_ptr() != buffer.data_ptr() + region.offset_bytes
            or tensor.storage_offset() * tensor.element_size() != region.offset_bytes
            or not tensor.is_contiguous()):
        raise RuntimeError(f"{buffer.device} 无法构造共享连续视图 {region.layer}.{region.component}")
    return tensor


class CachePool:
    def __init__(self, plan: CachePlan, device: str | torch.device):
        self.plan = plan
        self.buffers = tuple(torch.empty(n, dtype=torch.uint8, device=device)
                             for n in plan.pool_sizes)
        self.device = self.buffers[0].device if self.buffers else torch.device(device)
        # 以实际分配设备为准。CPU 及无显式流的后端沿用自身的执行顺序。
        backend = getattr(torch, self.device.type, None)
        self._current_stream = (None if self.device.type == "cpu"
                                else getattr(backend, "current_stream", None))
        self._last_stream = self._current_stream(self.device) if self._current_stream else None
        self.views: dict[tuple[str, str], torch.Tensor] = {}
        for buffer in self.buffers:
            if buffer.device.type == "meta" or buffer.data_ptr() % plan.alignment_bytes:
                raise RuntimeError(f"{device} 没有满足 {plan.alignment_bytes} 字节对齐的实际存储")
        for region in plan.tensors:
            self.views[region.layer, region.component] = _view(self.buffers[region.pool_id], region)

    def __getitem__(self, key: tuple[str, str]) -> torch.Tensor:
        return self.views[key]

    def use_current_stream(self) -> None:
        """串行交接整个池。执行层若在分配后另切流，须在读写已有视图前调用一次。"""
        if self._current_stream is None:
            return
        stream = self._current_stream(self.device)
        if stream == self._last_stream:
            return
        # 新流上的读写（包括复用旧槽）排在上一次访问之后。CPU 无需等待设备。
        stream.wait_stream(self._last_stream)
        for buffer in self.buffers:
            buffer.record_stream(stream)  # 防止销毁池时底层存储被过早回收。
        self._last_stream = stream
