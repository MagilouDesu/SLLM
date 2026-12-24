"""不接触请求和缓存的整数 Max-Min 分配。"""


def fair_budget(demands: list[int], budget: int) -> list[int]:
    """非负需求和预算。满足小需求后，剩余请求均分，余数按原顺序分配。"""
    if sum(demands) <= budget:
        return demands.copy()

    left = len(demands)
    for demand in sorted(demands):
        level, extra = divmod(budget, left)
        if demand > level:
            break
        budget -= demand
        left -= 1

    grants = []
    for demand in demands:
        if demand <= level:
            grants.append(demand)
        elif extra:
            grants.append(level + 1)
            extra -= 1
        else:
            grants.append(level)
    return grants
