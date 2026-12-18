"""媒体数量限制不等于实际图文 Token 数，后者必须在 Processor 展开后核对。"""

from copy import deepcopy
from dataclasses import dataclass, field

from ._validation import flags, integer


@dataclass(frozen=True)
class MultiModalConfig:
    # 每请求原图上限，单位张。None 沿用模型能力，0 禁用；切片不重复计张数。
    max_images: int | None = None
    # 每请求视频上限，单位段。None 沿用模型能力，0 禁用。
    max_videos: int | None = None
    # 每段视频最多采样帧数。None 由 Processor 按模型规则取帧。
    max_frames_per_video: int | None = None
    # Processor 选项，如动态切图参数。默认空字典，保留模型原始预处理规则。
    processor_kwargs: dict[str, object] = field(default_factory=dict)
    # 每轮视觉编码预算，单位展开后的视觉 Token。None 默认跟随整批计算预算。
    encoder_token_budget: int | None = None
    # 编码结果缓存容量，单位视觉 Token。默认 0 禁用额外复用，避免隐性显存开销。
    encoder_cache_tokens: int = 0
    # 允许切分图像或视频 Token 区间。默认保持完整，开启仍需模型声明可切边界。
    allow_media_split: bool = False

    def __post_init__(self) -> None:
        if self.max_images is not None:
            integer("max_images", self.max_images, 0)
        if self.max_videos is not None:
            integer("max_videos", self.max_videos, 0)
        if self.max_frames_per_video is not None:
            integer("max_frames_per_video", self.max_frames_per_video)
            if self.max_videos == 0:
                raise ValueError("视频已禁用，不能设置帧数")
        if self.encoder_token_budget is not None:
            integer("encoder_token_budget", self.encoder_token_budget)
        integer("encoder_cache_tokens", self.encoder_cache_tokens, 0)
        flags(allow_media_split=self.allow_media_split)
        if not isinstance(self.processor_kwargs, dict) or not all(
            isinstance(key, str) for key in self.processor_kwargs
        ):
            raise ValueError("processor_kwargs 需要字符串键字典")
        object.__setattr__(self, "processor_kwargs", deepcopy(self.processor_kwargs))
