"""只在配置入口检查用户值和外部元数据，不在推理循环重复校验。"""


def integer(name: str, value: int, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 必须是 >= {minimum} 的整数")


def flags(**values: bool) -> None:
    for name, value in values.items():
        if type(value) is not bool:
            raise ValueError(f"{name} 必须是布尔值")


def choice(name: str, value: str, *options: str) -> None:
    if value not in options:
        raise ValueError(f"{name} 必须是 {options} 之一，实际为 {value!r}")


def name_string(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 需要非空字符串")
