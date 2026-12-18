"""单机张量并行。每个 rank 对应一个进程可见设备。"""

from dataclasses import dataclass

from ._validation import choice, integer


@dataclass(frozen=True)
class ParallelConfig:
    # TP 分片数，也是执行器所需的设备数。默认 1，模型无需拆分。
    tensor_parallel_size: int = 1
    # 执行器。auto 在初始化时为单卡选 single，多卡选 mp。
    executor: str = "auto"
    # 多进程启动方式。None 在 mp 下解析为 spawn，避免继承设备上下文。
    start_method: str | None = None

    def __post_init__(self) -> None:
        integer("tensor_parallel_size", self.tensor_parallel_size)
        choice("executor", self.executor, "auto", "single", "mp")
        if self.executor == "single" and self.tensor_parallel_size > 1:
            raise ValueError("single 执行器只支持 TP=1")
        if self.start_method is not None:
            choice("start_method", self.start_method, "spawn", "forkserver")
            if self.resolved_executor == "single":
                raise ValueError("单进程执行器不能指定 start_method")

    @property
    def resolved_executor(self) -> str:
        if self.executor != "auto":
            return self.executor
        return "single" if self.tensor_parallel_size == 1 else "mp"
