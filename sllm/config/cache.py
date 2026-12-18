"""只定义每卡缓存预算和策略。具体层结构、物理页及空闲量不属于配置。"""

from dataclasses import dataclass

from ._validation import choice, flags, integer


@dataclass(frozen=True)
class CacheConfig:
    # 每个 KV 块的 Token 数。None 留给硬件后端按算子声明选择，不假设固定倍数。
    block_size: int | None = None
    # 每卡引擎总显存占比，含权重和工作区。None 且未指定字节预算时解析为 0.9。
    gpu_memory_utilization: float | None = None
    # 每卡缓存池硬上限，单位字节，覆盖 KV 和线性状态。None 由显存分析推导。
    cache_memory_bytes: int | None = None
    # KV 存储精度。auto 跟随最终计算精度，低精度格式须由后端确认。
    kv_cache_dtype: str = "auto"
    # 卷积状态存储精度。auto 遵守模型状态规范，避免套用 KV 量化策略。
    conv_state_dtype: str = "auto"
    # 递推状态存储精度。auto 由模型和算子决定，允许独立保留 FP32。
    recurrent_state_dtype: str = "auto"
    # 是否跨请求复用前缀。默认关闭，混合模型需同时恢复 KV 和线性状态。
    enable_prefix_caching: bool = False
    # 资源紧张时的策略。默认抢占后重算，disabled 要求调度器禁止抢占。
    preemption_mode: str = "recompute"

    def __post_init__(self) -> None:
        if self.block_size is not None:
            integer("block_size", self.block_size)
        ratio = self.gpu_memory_utilization
        if ratio is not None and (type(ratio) not in (int, float) or not 0 < ratio <= 1):
            raise ValueError("gpu_memory_utilization 必须在 (0, 1] 内")
        if self.cache_memory_bytes is not None:
            integer("cache_memory_bytes", self.cache_memory_bytes)
            if ratio is not None:
                raise ValueError("显存比例和手动缓存字节预算只能指定一种")
        dtypes = ("auto", "float16", "bfloat16", "float32")
        choice("kv_cache_dtype", self.kv_cache_dtype, *dtypes, "fp8", "int8")
        choice("conv_state_dtype", self.conv_state_dtype, *dtypes)
        choice("recurrent_state_dtype", self.recurrent_state_dtype, *dtypes)
        flags(enable_prefix_caching=self.enable_prefix_caching)
        choice("preemption_mode", self.preemption_mode, "recompute", "disabled")
