"""离线解析 Hugging Face 配置。保留原始结构，模型层自行解释层类型和缓存需求。"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from ._validation import choice, flags, integer, name_string


@dataclass(frozen=True)
class ModelInfo:
    """来自磁盘的事实。用户指定的上下文和精度不会改写这里的值。"""

    model_dir: Path  # 本次读取的检查点目录，供分词器和加载器使用。
    hf_config: dict = field(repr=False)  # 原始 config.json，供模型实现查询专用字段。
    text_config: dict = field(repr=False)  # 文本子配置，纯文本模型可直接引用根对象。
    generation_config: dict = field(repr=False)  # 模型生成元数据，缺文件时为空字典。
    architectures: tuple[str, ...]  # 入口架构候选，缺失时由注册表检查 model_type。
    context_limit: int | None  # 模型声明的上下文上限，单位 Token，未知时必须显式指定。
    eos_token_ids: tuple[int, ...]  # 模型默认结束 ID，可为空，供未来请求层合并。
    dtype: str | None  # 文本模型声明的精度，未声明时不猜测权重类型。
    quantization: str | None  # 模型声明的量化方法，未声明为 None。


def _read(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象")
    return data


def _text_config(raw: dict) -> dict:
    # 有些检查点还在 config 下包了一层，优先使用明确的语言子配置。
    current = raw
    while True:
        for key in ("text_config", "llm_config", "language_config", "config"):
            child = current.get(key)
            if child is not None:
                if not isinstance(child, dict):
                    raise ValueError(f"{key} 必须是 JSON 对象")
                current = child
                break
        else:
            return current


def _context_limit(text: dict, raw: dict) -> int | None:
    # max_length 是生成默认值，sliding_window 是局部窗口，都不能当成总上下文。
    for cfg in (text, raw):
        limits = []
        for key in ("max_position_embeddings", "n_positions", "max_seq_len",
                    "max_sequence_length", "seq_length", "model_max_length", "n_ctx"):
            value = cfg.get(key)
            if value is not None:
                integer(key, value)
                limits.append(value)
        if limits:
            return min(limits)
    return None


@dataclass(frozen=True)
class ModelConfig:
    # 本地权重目录。默认留空方便构造模板，resolve 时必须指定，绝不自动下载。
    model: str | Path | None = None
    # Tokenizer 目录。None 在解析时跟随模型目录，供后续 Tokenizer 加载。
    tokenizer: str | Path | None = None
    # 模型计算精度。auto 优先取文本配置，缺失时由加载器检查权重精度。
    dtype: str = "auto"
    # 单请求总上下文，单位 Token，含图文展开和输出。None 沿用模型声明。
    max_model_len: int | None = None
    # 权重量化方法。auto 读取 quantization_config，显式方法交给加载器验支持。
    quantization: str = "auto"
    # Tokenizer/Processor 是否信任自定义代码。默认禁用，读取 JSON 始终不执行代码。
    trust_remote_code: bool = False

    def __post_init__(self) -> None:
        for name, path in (("model", self.model), ("tokenizer", self.tokenizer)):
            if path is not None and not isinstance(path, Path):
                name_string(name, path)
        if self.max_model_len is not None:
            integer("max_model_len", self.max_model_len)
        choice("dtype", self.dtype, "auto", "float16", "bfloat16", "float32")
        name_string("quantization", self.quantization)
        flags(trust_remote_code=self.trust_remote_code)

    def read_info(self) -> ModelInfo:
        if self.model is None:
            raise ValueError("请指定本地 model 目录")
        root = Path(self.model).expanduser().absolute()
        raw = _read(root / "config.json")
        text = _text_config(raw)
        path = root / "generation_config.json"
        generation = _read(path) if path.is_file() else {}

        arch = raw.get("architectures")
        if arch is None or arch == []:
            arch = text.get("architectures") if text is not raw else None
        if arch is None:
            arch = []
        if not isinstance(arch, list):
            raise ValueError("architectures 必须是列表")
        for name in arch:
            name_string("architectures", name)

        eos = next((cfg["eos_token_id"] for cfg in (generation, raw, text)
                    if cfg.get("eos_token_id") is not None), [])
        if not isinstance(eos, list):
            eos = [eos]
        for token in eos:
            integer("eos_token_id", token, 0)

        dtype = (text.get("dtype") or text.get("torch_dtype")
                 or raw.get("dtype") or raw.get("torch_dtype"))
        if dtype is not None:
            name_string("dtype", dtype)
            dtype = dtype.removeprefix("torch.")

        quant = raw.get("quantization_config") or text.get("quantization_config") or {}
        if not isinstance(quant, dict):
            raise ValueError("quantization_config 必须是 JSON 对象")
        method = quant.get("quant_method")
        if method is not None:
            name_string("quant_method", method)
        return ModelInfo(
            model_dir=root, hf_config=raw, text_config=text, generation_config=generation,
            architectures=tuple(arch), context_limit=_context_limit(text, raw),
            eos_token_ids=tuple(dict.fromkeys(eos)), dtype=dtype, quantization=method,
        )
