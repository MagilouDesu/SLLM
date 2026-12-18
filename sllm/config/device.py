"""设备编号遵循进程可见顺序，不改环境变量，不在导入配置时加载 PyTorch。"""

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec

from ._validation import choice, integer


_DEVICE_TYPES = {"mlu": "mlu", "nvidia": "cuda", "metax": "cuda",
                 "ascend": "npu", "cpu": "cpu"}


@dataclass(frozen=True)
class ResolvedDevice:
    backend: str  # 实际厂商后端，供算子选择。
    device_type: str  # PyTorch 设备类型，供张量分配。
    device_ids: tuple[int, ...]  # 每个 TP rank 使用的逻辑卡号，按用户顺序排列。


def _probe(device_type: str, ids: tuple[int, ...], backend: str) -> str | None:
    """只在显式解析时探测。插件已安装但损坏时保留原始错误。"""
    if find_spec("torch") is None:
        return None
    torch = import_module("torch")
    if not hasattr(torch, device_type) and device_type in ("mlu", "npu"):
        plugin = f"torch_{device_type}"
        if find_spec(plugin) is not None:
            import_module(plugin)
    api = getattr(torch, device_type, None)
    if api is None or not api.is_available():
        return None
    count = api.device_count()
    if max(ids) >= count:
        raise ValueError(f"{device_type} 可见设备数为 {count}，无法使用 {ids}")
    if device_type != "cuda":
        return {"mlu": "mlu", "npu": "ascend"}[device_type]

    # CUDA 接口不等于 NVIDIA。只信明确标识，未知的兼容接口要求用户指定厂商。
    vendors = set()
    for index in ids:
        name = api.get_device_name(index).lower()
        if "metax" in name or "c500" in name:
            vendors.add("metax")
        elif "nvidia" in name or "tesla" in name:
            vendors.add("nvidia")
        elif backend == "auto":
            raise ValueError(f"无法从 {name!r} 判断厂商，请显式指定 backend")
        else:
            vendors.add(backend)
    if len(vendors) != 1:
        raise ValueError("同一 TP 组不能混用不同厂商")
    return vendors.pop()


@dataclass(frozen=True)
class DeviceConfig:
    # 算子厂商。auto 在 resolve 时按 MLU、NPU、CUDA 接口探测，均不可用才选 CPU。
    backend: str = "auto"
    # PyTorch 类型。auto 跟随厂商，nvidia 和 metax 都可使用 cuda 接口。
    device_type: str = "auto"
    # 进程可见的逻辑卡号。None 按 TP 数从 0 连续选择，显式顺序决定 rank。
    device_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        choice("backend", self.backend, "auto", *_DEVICE_TYPES)
        choice("device_type", self.device_type, "auto", "mlu", "cuda", "npu", "cpu")
        if self.backend != "auto" and self.device_type not in ("auto", _DEVICE_TYPES[self.backend]):
            raise ValueError("backend 与 device_type 不匹配")
        if self.device_ids is not None:
            if not isinstance(self.device_ids, tuple) or not self.device_ids:
                raise ValueError("device_ids 需要非空元组")
            for index in self.device_ids:
                integer("device_ids", index, 0)
            if len(set(self.device_ids)) != len(self.device_ids):
                raise ValueError("device_ids 不能重复")

    def resolve(self, tp: int) -> ResolvedDevice:
        ids = self.device_ids or tuple(range(tp))
        kind = _DEVICE_TYPES.get(self.backend, self.device_type)
        candidates = ("mlu", "npu", "cuda", "cpu") if kind == "auto" else (kind,)
        for device_type in candidates:
            if device_type == "cpu":
                if ids != (0,) or (self.device_ids is not None and kind == "auto"):
                    raise ValueError("CPU 只支持单进程 0，显式选卡时不自动回退到 CPU")
                return ResolvedDevice("cpu", "cpu", ids)
            vendor = _probe(device_type, ids, self.backend)
            if vendor is None:
                continue
            if self.backend not in ("auto", vendor):
                raise ValueError(f"请求 {self.backend}，实际探测到 {vendor}")
            return ResolvedDevice(vendor, device_type, ids)
        raise RuntimeError(f"无可用的 {kind} 设备或缺少对应运行库")
