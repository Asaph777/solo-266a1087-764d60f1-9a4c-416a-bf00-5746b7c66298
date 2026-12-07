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


def plan_recovery(
    n_micro: int,
    limit0: int,
    limit1: int,
    fault_stage: int,
    progress: list[int],
    h_send_tick: dict[int, int],
    dh_send_tick: dict[int, int],
    start_tick: int,
    in_order: bool = False,
) -> list[tuple[Optional[str], Optional[str]]]:
    """设备重启后的最短恢复计划，动作形如 'F0:k'/'F1:k'/'B0:k'/'B1:k'。

    故障在某拍结束后清空 fault_stage 段槽位里待反传的中间结果：
    该段已前向但未反传的微批要重做前向（不重复计损失），已完成的反传不重做；
    故障前已发出的跨段消息（h_send_tick / dh_send_tick 记录的写入拍）仍然有效。
    恢复从 start_tick（0 起）开始，沿用原槽位上限，每段每拍最多一次运算，
    跨段结果仍下一拍才可用。

    状态 = (各微批进度 0..4, 段0前向有效标记, 段1前向有效标记)。
    进度只前进不回滚（已完成的运算不重做）；有效标记表示该段槽位里
    当前持有可用于本段反传的前向中间结果。

    in_order=True 时同段同类运算按微批序号 FIFO 推进；默认 False（不限制
    顺序），因为恢复状态下各微批进度参差不齐，FIFO 可能多等一拍
    （实测见 tests/test_recovery.py），放开顺序才能保证恢复拍数最短。
    """
    if fault_stage not in (0, 1):
        raise ValueError("fault_stage 必须是 0 或 1")
    if limit0 < 1 or limit1 < 1:
        raise ValueError("每段激活槽位上限至少为 1")
    if len(progress) != n_micro:
        raise ValueError("progress 长度必须等于微批数")

    progress0 = tuple(int(p) for p in progress)
    if fault_stage == 0:
        # 段 0 重启：其槽位里待反传的中间结果（进度 1~3 的微批）全部失效
        valid0_0 = tuple(False for _ in range(n_micro))
        valid1_0 = tuple(p == 2 for p in progress0)
    else:
        # 段 1 重启：其槽位里待反传的中间结果（进度 2 的微批）全部失效
        valid0_0 = tuple(1 <= p <= 3 for p in progress0)
        valid1_0 = tuple(False for _ in range(n_micro))

    start = (progress0, valid0_0, valid1_0)
    target = (tuple([4] * n_micro), tuple([False] * n_micro), tuple([False] * n_micro))
    parents: dict[tuple, tuple] = {start: (None, None)}
    queue: deque[tuple] = deque([start])

    while queue:
        state = queue.popleft()
        if state == target:
            break
        depth = _depth_of(state, parents, start)
        tick = start_tick + depth
        h_sent, dh_sent = _recovery_send_ticks(
            state, parents, start, h_send_tick, dh_send_tick, start_tick
        )
        prog, v0, v1 = state
        slot0_used = sum(v0)
        slot1_used = sum(v1)

        # 段 0 前向：未开始的微批，或前向结果已丢失（进度 1~3 且标记失效）需重算
        f0_list = [
            k for k in range(n_micro)
            if slot0_used < limit0
            and (prog[k] == 0 or (prog[k] in (1, 2, 3) and not v0[k]))
        ]
        # 段 0 反传：B1 已完成、本段前向有效、dh 已隔拍可用；已完成的反传不重做
        b0_list = [
            k for k in range(n_micro)
            if prog[k] == 3 and v0[k] and k in dh_sent and dh_sent[k] < tick
        ]
        # 段 1 前向：待首做（h 已隔拍可用），或已做但结果丢失需重算（损失不重计）
        f1_list = [
            k for k in range(n_micro)
            if slot1_used < limit1
            and k in h_sent and h_sent[k] < tick
            and (prog[k] == 1 or (prog[k] == 2 and not v1[k]))
        ]
        # 段 1 反传：F1 已完成且本段前向有效
        b1_list = [k for k in range(n_micro) if prog[k] == 2 and v1[k]]

        if in_order:
            f0_list = f0_list[:1]
            b0_list = b0_list[:1]
            f1_list = f1_list[:1]
            b1_list = b1_list[:1]

        stage0_choices = [f"F0:{k}" for k in f0_list] + [f"B0:{k}" for k in b0_list] + [None]
        stage1_choices = [f"F1:{k}" for k in f1_list] + [f"B1:{k}" for k in b1_list] + [None]

        for a0 in stage0_choices:
            for a1 in stage1_choices:
                if a0 is None and a1 is None:
                    continue
                nprog, nv0, nv1 = list(prog), list(v0), list(v1)
                for action in (a0, a1):
                    if action is None:
                        continue
                    kind, k_str = action.split(":")
                    k = int(k_str)
                    if kind == "F0":
                        nv0[k] = True
                        if nprog[k] == 0:
                            nprog[k] = 1
                    elif kind == "F1":
                        nv1[k] = True
                        if nprog[k] == 1:
                            nprog[k] = 2
                    elif kind == "B1":
                        nprog[k] = 3
                        nv1[k] = False
                    else:  # B0
                        nprog[k] = 4
                        nv0[k] = False
                nxt = (tuple(nprog), tuple(nv0), tuple(nv1))
                if nxt not in parents:
                    parents[nxt] = (state, (a0, a1))
                    queue.append(nxt)

    if target not in parents:
        raise RuntimeError("恢复调度失败：在给定槽位限额下无法完成整步（理论上不应发生）")

    plan: list[tuple[Optional[str], Optional[str]]] = []
    cur = target
    while cur != start:
        prev, action = parents[cur]
        plan.append(action)
        cur = prev
    plan.reverse()
    return plan


def _recovery_send_ticks(state, parents, start, h_send_tick, dh_send_tick, start_tick):
    """沿父链回放恢复动作，得到当前状态下 h/dh 的写入拍（含故障前已发出的）。

    重算 F0 会重写 h，但首次写入拍不变（邮箱里故障前的消息仍然有效）。
    """
    chain = []
    cur = state
    while cur != start:
        prev, action = parents[cur]
        chain.append(action)
        cur = prev
    chain.reverse()
    h_sent = dict(h_send_tick)
    dh_sent = dict(dh_send_tick)
    for i, action in enumerate(chain):
        tick = start_tick + i
        for act in action:
            if act is None:
                continue
            kind, k_str = act.split(":")
            k = int(k_str)
            if kind == "F0":
                h_sent.setdefault(k, tick)
            elif kind == "B1":
                dh_sent[k] = tick
    return h_sent, dh_sent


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
