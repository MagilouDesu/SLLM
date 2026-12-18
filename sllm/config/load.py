"""仅识别检查点布局，不读取任何权重内容。"""

from dataclasses import dataclass
from pathlib import Path

from ._validation import choice, flags, integer


@dataclass(frozen=True)
class LoadConfig:
    # 文件格式。auto 在 resolve 时优先 safetensors，再找 PyTorch 的 bin/pt/pth。
    load_format: str = "auto"
    # 最大并发加载线程数。默认 1，限制 CPU 临时内存和共享盘并发读取。
    max_workers: int = 1
    # 是否严格检查映射后的缺失和多余参数。默认严格，避免漏载模型层。
    strict: bool = True

    def detect_format(self, root: Path) -> str | None:
        # 分片由 HF 索引或文件后缀识别。分片清单、完整性和映射由 WeightLoader 负责。
        names = [p.name for p in root.iterdir() if p.is_file()]
        formats = []
        if any(n.endswith((".safetensors", ".safetensors.index.json")) for n in names):
            formats.append("safetensors")
        if any(n.endswith((".bin", ".bin.index.json", ".pt", ".pth"))
               and n not in ("optimizer.pt", "scheduler.pt", "training_args.bin")
               for n in names):
            formats.append("pt")
        if self.load_format != "auto":
            if formats and self.load_format not in formats:
                raise ValueError(f"目录中未发现 {self.load_format} 权重")
            return self.load_format
        return formats[0] if formats else None  # 允许仅含配置的离线审查目录。

    def __post_init__(self) -> None:
        choice("load_format", self.load_format, "auto", "safetensors", "pt")
        integer("max_workers", self.max_workers)
        flags(strict=self.strict)
