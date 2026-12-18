"""按注意力类型和执行阶段选择实现。名称由未来的硬件后端验证，禁止静默回退。"""

from dataclasses import dataclass, fields

from ._validation import name_string


@dataclass(frozen=True)
class AttentionConfig:
    # Full Prefill。auto 由后端根据长度布局、因果语义和 GQA 选择，例如变长 Flash。
    prefill_backend: str = "auto"
    # Full Decode。auto 由后端结合页大小、缓存精度和 KV 布局选择，例如 PagedAttention。
    decode_backend: str = "auto"
    # Full 混合批。auto 要求后端选择可处理不同查询长度和历史的实现。
    mixed_backend: str = "auto"
    # Linear Prefill。auto 由后端选择支持序列边界和最终状态输出的实现。
    linear_prefill_backend: str = "auto"
    # Linear Decode。auto 按卷积与递推状态布局选择单步实现。
    linear_decode_backend: str = "auto"
    # Linear 混合批。auto 由后端判断是否支持同轮更新不同长度的状态。
    linear_mixed_backend: str = "auto"

    def __post_init__(self) -> None:
        for item in fields(self):
            name_string(item.name, getattr(self, item.name))
