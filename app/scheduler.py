"""两段流水线的最短拍数调度器。

约束（与试跑页一致）：
  * 一拍内每段最多执行一次运算（一次前向 F 或一次反传 B），也可以空等；
  * 一格槽位存放一个微批在本段的激活，槽位到本段反传结束才归还；
  * 跨段结果下一拍才能用（F1 依赖的 h、B0 依赖的 dh 均隔拍生效）；
  * 同一段上的同类型运算按微批序号 FIFO 推进（流水线保序假设）。

用 BFS 在离散拍状态空间上搜索，第一次到达“全部完成”状态的深度即最少拍数。
状态用每微批进度 0..4 表示：
    0=未开始, 1=F0 完成, 2=F1 完成, 3=B1 完成, 4=B0 完成
F0/B1 的完成拍沿父链回放得到，以实现“跨段结果下一拍才能用”。
"""

from collections import deque
from typing import Optional


def _stage0_slots_used(stage: list[int]) -> int:
    """段 0 槽位：已做 F0 但未做 B0 的微批数。"""
    return sum(1 for p in stage if 1 <= p < 4)


def _stage1_slots_used(stage: list[int]) -> int:
    """段 1 槽位：已做 F1 但未做 B1 的微批数。"""
    return sum(1 for p in stage if 2 <= p < 3)


def plan_schedule(
    n_micro: int, limit0: int, limit1: int, in_order: bool = True
) -> list[tuple[Optional[str], Optional[str]]]:
    """返回每拍 (段0运算, 段1运算) 的最短计划，运算为 'F:k'/'B:k' 或 None（空等）。

    in_order=False 时解除 FIFO 限制，仅用于测试中验证 FIFO 不影响最优拍数。
    """
    if n_micro < 1:
        raise ValueError("至少需要 1 个微批")
    if limit0 < 1 or limit1 < 1:
        raise ValueError("每段激活槽位上限至少为 1")

    start = tuple([0] * n_micro)
    target = tuple([4] * n_micro)
    # state -> (prev_state, 本拍动作)
    parents: dict[tuple, tuple[tuple, tuple]] = {start: (None, None)}
    queue: deque[tuple] = deque([start])

    def candidates(state: list[int], done_f0_tick: dict[int, int],
                   done_b1_tick: dict[int, int], tick: int):
        f0 = f1 = b1 = b0 = None

        # 段 0 前向：取第一个未做 F0 的微批，且段 0 还有空槽
        if _stage0_slots_used(state) < limit0:
            for k in range(n_micro):
                if state[k] == 0:
                    f0 = f"F:{k}"
                    break

        # 段 1 前向：F0 已完成且结果已隔一拍可用，段 1 有空槽
        if _stage1_slots_used(state) < limit1:
            for k in range(n_micro):
                if state[k] == 1 and tick - done_f0_tick[k] >= 1:
                    f1 = f"F:{k}"
                    break

        # 段 1 反传：F1 已完成
        for k in range(n_micro):
            if state[k] == 2:
                b1 = f"B:{k}"
                break

        # 段 0 反传：B1 已完成且 dh 已隔一拍可用
        for k in range(n_micro):
            if state[k] == 3 and tick - done_b1_tick[k] >= 1:
                b0 = f"B:{k}"
                break

        if not in_order:
            # 解除保序：同类型运算允许任意微批先做（仍受依赖与槽位约束）
            f0_list = [f"F:{k}" for k in range(n_micro) if state[k] == 0] \
                if _stage0_slots_used(state) < limit0 else []
            f1_list = [
                f"F:{k}" for k in range(n_micro)
                if state[k] == 1 and tick - done_f0_tick[k] >= 1
            ] if _stage1_slots_used(state) < limit1 else []
            b1_list = [f"B:{k}" for k in range(n_micro) if state[k] == 2]
            b0_list = [
                f"B:{k}" for k in range(n_micro)
                if state[k] == 3 and tick - done_b1_tick[k] >= 1
            ]
            return f0_list, f1_list, b1_list, b0_list

        return (
            [f0] if f0 is not None else [],
            [f1] if f1 is not None else [],
            [b1] if b1 is not None else [],
            [b0] if b0 is not None else [],
        )

    while queue:
        state = queue.popleft()
        if state == target:
            break
        state_list = list(state)
        depth = _depth_of(state, parents, start)

        # 记录各关键运算的完成拍（沿父链统计），用于隔拍判断
        done_f0_tick, done_b1_tick = _completion_ticks(state, parents, start)

        f0_list, f1_list, b1_list, b0_list = candidates(
            state_list, done_f0_tick, done_b1_tick, depth
        )
        stage0_choices = f0_list + b0_list + [None]
        stage1_choices = f1_list + b1_list + [None]

        for a0 in stage0_choices:
            for a1 in stage1_choices:
                if a0 is None and a1 is None:
                    continue
                nxt = list(state)
                for action in (a0, a1):
                    if action is None:
                        continue
                    kind, k_str = action.split(":")
                    k = int(k_str)
                    if kind == "F":
                        nxt[k] += 1  # 0->1 或 1->2
                    else:
                        nxt[k] += 1  # 2->3 或 3->4
                nxt_t = tuple(nxt)
                if nxt_t not in parents:
                    parents[nxt_t] = (state, (a0, a1))
                    queue.append(nxt_t)

    if target not in parents:
        raise RuntimeError("在给定槽位限额下无法完成整步（理论上不应发生）")

    # 回溯重建计划
    plan: list[tuple[Optional[str], Optional[str]]] = []
    cur = target
    while cur != start:
        prev, action = parents[cur]
        plan.append(action)
        cur = prev
    plan.reverse()
    return plan


def _depth_of(state, parents, start) -> int:
    depth = 0
    cur = state
    while cur != start:
        cur, _ = parents[cur]
        depth += 1
    return depth


def _completion_ticks(state, parents, start):
    """沿父链回放，得到当前状态下每个微批 F0/B1 的完成拍（从 0 开始计拍）。"""
    chain = []
    cur = state
    while cur != start:
        prev, action = parents[cur]
        chain.append((prev, action))
        cur = prev
    chain.reverse()
    f0_tick: dict[int, int] = {}
    b1_tick: dict[int, int] = {}
    progress = [0] * len(state)
    for tick, (_, action) in enumerate(chain):
        for act in action:
            if act is None:
                continue
            kind, k_str = act.split(":")
            k = int(k_str)
            before = progress[k]
            progress[k] += 1
            if kind == "F" and before == 0:
                f0_tick[k] = tick
            if kind == "B" and before == 2:
                b1_tick[k] = tick
    return f0_tick, b1_tick
