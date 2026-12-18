"""编译和设备图独立配置，两者均关闭时采用普通 Eager 执行。"""

from dataclasses import dataclass

from ._validation import flags, integer


@dataclass(frozen=True)
class CompilationConfig:
    # 是否使用 torch.compile。默认关闭，方便逐层对照。
    enable_compile: bool = False
    # 是否捕获设备执行图。默认关闭，由未来执行器适配具体厂商。
    enable_graph: bool = False
    # 捕获的 Batch 大小，单位请求。None 在启图时交给后端按并发上限选档。
    graph_batch_sizes: tuple[int, ...] | None = None
    # 编译器是否使用动态形状。None 沿用编译器自动策略，与设备图无关。
    dynamic_shapes: bool | None = None

    def __post_init__(self) -> None:
        flags(enable_compile=self.enable_compile, enable_graph=self.enable_graph)
        if self.dynamic_shapes is not None:
            flags(dynamic_shapes=self.dynamic_shapes)
            if not self.enable_compile:
                raise ValueError("dynamic_shapes 需要启用编译")
        sizes = self.graph_batch_sizes
        if sizes is not None:
            if not self.enable_graph or not isinstance(sizes, tuple) or not sizes:
                raise ValueError("graph_batch_sizes 需要启图并指定非空元组")
            for size in sizes:
                integer("graph_batch_sizes", size)
            if tuple(sorted(set(sizes))) != sizes:
                raise ValueError("graph_batch_sizes 必须严格递增")
