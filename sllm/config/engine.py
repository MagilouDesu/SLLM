"""组合启动参数，分两步检查静态约束和依赖模型、设备的约束。"""

from dataclasses import dataclass, field, fields
from pathlib import Path

from .attention import AttentionConfig
from .cache import CacheConfig
from .compilation import CompilationConfig
from .device import DeviceConfig, ResolvedDevice
from .load import LoadConfig
from .model import ModelConfig, ModelInfo
from .multimodal import MultiModalConfig
from .parallel import ParallelConfig
from .scheduler import SchedulerConfig


@dataclass(frozen=True)
class SpeculativeConfig:
    """仅保留类型入口。第一版没有推测解码参数。"""


@dataclass(frozen=True)
class ResolvedConfig:
    """解析结果只列出需要推导的值。其余策略直接读取原配置，不保存运行时状态。"""

    model_info: ModelInfo  # 从本地检查点读取的原始信息。
    tokenizer: Path  # Tokenizer 来源目录，未加载词表。
    max_model_len: int  # 生效的单请求总上下文上限，单位 Token。
    dtype: str | None  # 计算精度，None 等待权重加载器确认。
    quantization: str | None  # 量化方法，None 表示未声明。
    device: ResolvedDevice  # 厂商、PyTorch 类型和按 TP rank 排列的设备编号。
    executor: str  # single 或 mp。
    start_method: str | None  # 单进程时为 None。
    load_format: str | None  # 格式选择结果，仅有配置且自动识别时为 None。
    gpu_memory_utilization: float | None  # 手动指定缓存容量时不使用比例。
    kv_cache_dtype: str | None  # KV 存储精度，未确定计算精度时可暂缺。
    encoder_token_budget: int  # 每轮最多编码的视觉 Token，独立于结果缓存容量。


@dataclass(frozen=True)
class EngineConfig:
    # 模型与分词器来源，默认空模板，允许在读文件之前检查其他配置。
    model_config: ModelConfig = field(default_factory=ModelConfig)
    # 调度器每轮预算，默认允许分块及混合批。
    scheduler_config: SchedulerConfig = field(default_factory=SchedulerConfig)
    # 每卡缓存策略，默认按引擎显存比例规划。
    cache_config: CacheConfig = field(default_factory=CacheConfig)
    # 执行器拓扑，默认单卡。
    parallel_config: ParallelConfig = field(default_factory=ParallelConfig)
    # 厂商与设备选择，默认在 resolve 时探测。
    device_config: DeviceConfig = field(default_factory=DeviceConfig)
    # 加载器策略，默认自动识别本地格式。
    load_config: LoadConfig = field(default_factory=LoadConfig)
    # 分阶段算子选择，默认由硬件后端决定。
    attention_config: AttentionConfig = field(default_factory=AttentionConfig)
    # 编译与图捕获，默认 Eager。
    compilation_config: CompilationConfig = field(default_factory=CompilationConfig)
    # 多模态资源约束，默认遵循 Processor 规则。
    multimodal_config: MultiModalConfig = field(default_factory=MultiModalConfig)
    # 推测解码入口，默认不启用，禁止将占位类型当成可执行功能。
    speculative_config: SpeculativeConfig | None = None

    def __post_init__(self) -> None:
        for item in fields(self):
            if not isinstance(getattr(self, item.name), item.type):
                raise TypeError(f"{item.name} 需要 {item.type}")
        if self.speculative_config is not None:
            raise NotImplementedError("第一版尚不支持推测解码")
        sched = self.scheduler_config
        length = self.model_config.max_model_len
        if length is not None:
            sched.check_context(length)

        tp = self.parallel_config.tensor_parallel_size
        ids = self.device_config.device_ids
        if ids is not None and len(ids) != tp:
            raise ValueError("device_ids 数量必须等于 tensor_parallel_size")
        if tp > 1 and "cpu" in (self.device_config.backend, self.device_config.device_type):
            raise ValueError("当前 CPU 配置仅用于单进程检查")

        sizes = self.compilation_config.graph_batch_sizes
        if sizes and sizes[-1] > sched.max_num_seqs:
            raise ValueError("图捕获规模不能超过 max_num_seqs")
        attn = self.attention_config
        if not sched.enable_mixed_batch and (
            attn.mixed_backend != "auto" or attn.linear_mixed_backend != "auto"
        ):
            raise ValueError("关闭混合批时不能指定混合算子")
        if self.multimodal_config.allow_media_split and not sched.enable_chunked_prefill:
            raise ValueError("切分媒体区间需要开启 Chunked Prefill")

    def resolve(self) -> ResolvedConfig:
        """显式离线解析。只读取配置、检查文件名与可见设备，不加载权重或分配缓存。"""
        model = self.model_config
        info = model.read_info()
        length = model.max_model_len or info.context_limit
        if length is None:
            raise ValueError("模型未声明上下文上限，请指定 max_model_len")
        if info.context_limit is not None and length > info.context_limit:
            raise ValueError(f"max_model_len 超过模型声明的 {info.context_limit}")
        if model.max_model_len is None:
            self.scheduler_config.check_context(length)

        dtype = info.dtype if model.dtype == "auto" else model.dtype
        quant = info.quantization if model.quantization == "auto" else model.quantization
        if info.quantization and quant != info.quantization:
            raise ValueError(f"量化方法与检查点声明的 {info.quantization} 冲突")

        cache = self.cache_config
        ratio = cache.gpu_memory_utilization
        if ratio is None and cache.cache_memory_bytes is None:
            ratio = 0.9
        parallel = self.parallel_config
        executor = parallel.resolved_executor
        root = info.model_dir
        return ResolvedConfig(
            model_info=info,
            tokenizer=Path(model.tokenizer) if model.tokenizer else root,
            max_model_len=length,
            dtype=dtype,
            quantization=quant,
            device=self.device_config.resolve(parallel.tensor_parallel_size),
            executor=executor,
            start_method=(parallel.start_method or "spawn") if executor == "mp" else None,
            load_format=self.load_config.detect_format(root),
            gpu_memory_utilization=ratio,
            kv_cache_dtype=dtype if cache.kv_cache_dtype == "auto" else cache.kv_cache_dtype,
            encoder_token_budget=(self.multimodal_config.encoder_token_budget
                                  or self.scheduler_config.max_num_batched_tokens),
        )
