"""按调度计划实际执行两段流水线，并统计空等拍与槽位峰值。

执行规则：
  * 每拍每段最多一次运算；段间通过“邮箱”传递 h / dh，
    发送当拍写入、下一拍才可读取（跨段结果下一拍才能用）；
  * 微批激活占用的槽位到本段反传结束才归还；
  * 全部微批都使用步初权重；梯度按样本数加权汇总，
    所有反传完成后才做一次 SGD 更新。

故障恢复（可选）：指定 fault_stage（0/1）与 fault_tick（1 起）后，模拟该拍
结束后对应设备重启——清空该段槽位里待反传的中间结果（本段缓存与槽位占用）；
另一段的中间结果、已发出的跨段消息、已累计的损失与梯度仍然有效。随后按
恢复调度接着跑完整步：已完成的反传不重做，恢复重算的前向不重复计损失，
恢复时沿用原槽位上限，跑完后的权重与无故障试跑一致。
"""

import numpy as np

from . import network
from .data import X, y, split_micro_batches
from .scheduler import plan_recovery, plan_schedule

BYTES_PER_FLOAT = 8  # 所有张量均为 float64


def _to_explicit_plan(plan: list, n_micro: int) -> list:
    """把基础计划的 'F:k'/'B:k' 按进度展开成 'F0:k'/'F1:k'/'B0:k'/'B1:k'。"""
    progress = [0] * n_micro
    explicit = []
    for a0, a1 in plan:
        row = []
        for act in (a0, a1):
            if act is None:
                row.append(None)
                continue
            kind, k_str = act.split(":")
            k = int(k_str)
            if kind == "F":
                row.append(f"F{0 if progress[k] == 0 else 1}:{k}")
            else:
                row.append(f"B{1 if progress[k] == 2 else 0}:{k}")
            progress[k] += 1
        explicit.append(tuple(row))
    return explicit


def run_pipeline(
    micro_batch_size: int,
    limit0: int,
    limit1: int,
    lr: float = 0.05,
    seed: int = network.INIT_SEED,
    fault_stage: int | None = None,
    fault_tick: int | None = None,
) -> dict:
    """执行一整步流水线训练并返回计划、逐拍实况、槽位指标与权重结果。

    fault_stage/fault_tick 给定（拍号 1 起）时，在该拍结束后模拟对应段
    设备重启并接着恢复跑完整步，结果附带 fault 恢复统计。
    """
    batches = split_micro_batches(micro_batch_size)
    n_micro = len(batches)
    plan = plan_schedule(n_micro, limit0, limit1)
    base_ticks = len(plan)

    if fault_stage is not None:
        if fault_stage not in (0, 1):
            raise ValueError("故障段必须是 0 或 1")
        if fault_tick is None or not 1 <= fault_tick <= base_ticks:
            raise ValueError(f"故障拍号必须在 1～{base_ticks} 之间")

    init_weights = network.init_weights(seed)
    weights = network.clone_weights(init_weights)  # 全程只读，直到最后一次更新
    grads = network.zero_grads()

    # 每个微批的前向中间结果（本段缓存，设备重启时丢失的就是这些）
    cache_x: dict[int, np.ndarray] = {}
    cache_z: dict[int, np.ndarray] = {}
    cache_h: dict[int, np.ndarray] = {}
    cache_y: dict[int, np.ndarray] = {}
    cache_dy: dict[int, np.ndarray] = {}

    # 段间邮箱：记录 (数据, 写入拍)，写入的下一拍起才对另一段可见。
    # 邮箱独立于设备，已发出的跨段消息在设备重启后仍然有效；
    # 已被消费但恢复仍可能用到的消息继续留存（见 retained_bytes）。
    h_mailbox: dict[int, tuple[np.ndarray, int]] = {}
    dh_mailbox: dict[int, tuple[np.ndarray, int]] = {}

    f0_valid: set[int] = set()  # 段 0 槽位里持有待反传中间结果的微批
    f1_valid: set[int] = set()  # 段 1 同理
    progress = [0] * n_micro    # 0=未开始 1=F0 2=F1 3=B1 4=B0（只前进）
    h_send_tick: dict[int, int] = {}   # h 首次写入拍（重发不改变首写拍）
    dh_send_tick: dict[int, int] = {}  # dh 写入拍
    h_consumed: set[int] = set()  # 已被 F1 消费过的 h（为恢复仍留存到 B1 完成）
    b1_done: set[int] = set()
    b0_done: set[int] = set()

    slot0_peak = 0
    slot1_peak = 0
    idle0 = 0
    idle1 = 0
    total_loss = 0.0
    extra_fwd0 = 0  # 段 0 恢复多做的前向次数
    extra_fwd1 = 0  # 段 1 恢复多做的前向次数
    redone_f0: set[int] = set()
    redone_f1: set[int] = set()
    inflight_used: list[dict] = []  # 重启后接着用到的故障前在途消息
    tick_records: list[dict] = []

    n_pre = fault_tick if fault_stage is not None else base_ticks  # 故障前执行的拍数

    def retained_bytes(tick: int) -> tuple[int, int]:
        """拍末邮箱为恢复留存的跨段消息字节数：(总量, 其中已消费仍留存)。

        h 留存到对应 B1 完成（段 1 若重启需用它重算 F1），dh 留存到 B0 完成；
        已被 F1 消费但仍留存的 h 是纯为恢复多留的部分。
        """
        total = 0
        consumed = 0
        for k, ts in h_send_tick.items():
            if ts <= tick and k not in b1_done:
                size = len(batches[k]) * network.HIDDEN_DIM * BYTES_PER_FLOAT
                total += size
                if k in h_consumed:
                    consumed += size
        for k, ts in dh_send_tick.items():
            if ts <= tick and k not in b0_done:
                total += len(batches[k]) * network.HIDDEN_DIM * BYTES_PER_FLOAT
        return total, consumed

    def execute_tick(tick: int, act0: str | None, act1: str | None, phase: str) -> None:
        nonlocal total_loss, slot0_peak, slot1_peak, idle0, idle1, extra_fwd0, extra_fwd1

        # 仅“写入拍 < 当前拍”的消息可见（跨段结果下一拍才能用）；
        # 快照在拍初取，同拍写入的消息本拍不可读
        h_visible = {k: v for k, (v, t) in h_mailbox.items() if t < tick}
        dh_visible = {k: v for k, (v, t) in dh_mailbox.items() if t < tick}

        detail0 = "空等"
        detail1 = "空等"
        note0 = ""
        note1 = ""

        # ---- 段 0 ----
        if act0 is not None:
            kind, k_str = act0.split(":")
            k = int(k_str)
            idx = batches[k]
            if kind == "F0":
                redo = progress[k] >= 1  # 前向结果丢失后的恢复重算
                h_mb, z_mb = network.stage0_forward(X[idx], weights)
                cache_x[k] = X[idx]
                cache_z[k] = z_mb
                h_send_tick.setdefault(k, tick)  # 重发不改变首写拍
                h_mailbox[k] = (h_mb, tick)
                f0_valid.add(k)
                if redo:
                    extra_fwd0 += 1
                    redone_f0.add(k)
                    detail0 = f"F0 微批{k + 1}（恢复重算，{len(idx)} 样本）→ 重写 h"
                    note0 = "恢复动作：重算前向以重建段0反传所需中间结果"
                else:
                    progress[k] = 1
                    detail0 = f"F0 微批{k + 1}（{len(idx)} 样本）→ 写入 h"
            else:  # B0
                dh = dh_visible[k]
                g0 = network.stage0_backward(cache_x.pop(k), cache_z.pop(k), dh)
                m = len(idx)
                # 微批梯度带 1/m 归一化，按样本数 m 加权累加
                grads["W1"] += m * g0["W1"]
                grads["b1"] += m * g0["b1"]
                f0_valid.discard(k)  # 本段反传结束，归还槽位
                progress[k] = 4
                b0_done.add(k)
                detail0 = f"B0 微批{k + 1} → 归还段0槽位"
                if phase == "恢复" and dh_send_tick[k] < n_pre:
                    note0 = f"接着用故障前在途 dh（拍{dh_send_tick[k] + 1}写入）"
                    inflight_used.append(
                        {"kind": "dh", "micro": k, "send_tick": dh_send_tick[k], "use_tick": tick}
                    )
        else:
            idle0 += 1

        # ---- 段 1 ----
        if act1 is not None:
            kind, k_str = act1.split(":")
            k = int(k_str)
            idx = batches[k]
            if kind == "F1":
                redo = progress[k] >= 2  # 前向结果丢失后的恢复重算
                h_mb = h_visible[k]
                send_tick = h_send_tick[k]
                pred = network.stage1_forward(h_mb, weights)
                cache_h[k] = h_mb
                cache_y[k] = y[idx]
                loss, dy = network.mse_and_dy(pred, cache_y[k])
                cache_dy[k] = dy
                f1_valid.add(k)
                if redo:
                    # 恢复用的前向不重复计损失
                    extra_fwd1 += 1
                    redone_f1.add(k)
                    detail1 = f"F1 微批{k + 1}（恢复重算，损失不重计）→ 重存激活"
                    note1 = "恢复动作：重算前向以重建段1反传所需中间结果"
                else:
                    progress[k] = 2
                    total_loss += len(idx) * loss
                    h_consumed.add(k)
                    detail1 = f"F1 微批{k + 1}（损失 {loss:.4f}）→ 存激活"
                if phase == "恢复" and send_tick < n_pre:
                    mark = f"接着用故障前在途 h（拍{send_tick + 1}写入）"
                    note1 = f"{note1}；{mark}" if note1 else mark
                    inflight_used.append(
                        {"kind": "h", "micro": k, "send_tick": send_tick, "use_tick": tick}
                    )
            else:  # B1
                g1, dh = network.stage1_backward(cache_h.pop(k), cache_dy.pop(k), weights)
                cache_y.pop(k, None)
                m = len(idx)
                grads["W2"] += m * g1["W2"]
                grads["b2"] += m * g1["b2"]
                dh_mailbox[k] = (dh, tick)  # 下一拍段 0 才能取
                dh_send_tick[k] = tick
                f1_valid.discard(k)  # 本段反传结束，归还槽位
                progress[k] = 3
                b1_done.add(k)
                detail1 = f"B1 微批{k + 1} → 归还段1槽位，送出 dh"
        else:
            idle1 += 1

        slot0_used = len(f0_valid)
        slot1_used = len(f1_valid)
        slot0_peak = max(slot0_peak, slot0_used)
        slot1_peak = max(slot1_peak, slot1_used)
        rb_total, rb_consumed = retained_bytes(tick)

        tick_records.append(
            {
                "tick": tick + 1,
                "phase": phase,
                "stage0": detail0,
                "stage1": detail1,
                "act0": act0,
                "act1": act1,
                "note0": note0,
                "note1": note1,
                "slot0_after": slot0_used,
                "slot1_after": slot1_used,
                "retained_bytes": rb_total,
                "retained_consumed_bytes": rb_consumed,
                "fault_after": False,
            }
        )

    # ---- 故障前：按无故障最短计划执行前 n_pre 拍 ----
    explicit_plan = _to_explicit_plan(plan, n_micro)
    for tick in range(n_pre):
        a0, a1 = explicit_plan[tick]
        execute_tick(tick, a0, a1, "正常")

    # ---- 故障：该拍结束后设备重启，清空本段槽位里待反传的中间结果 ----
    fault_info = None
    recovery_plan: list = []
    if fault_stage is not None:
        tick_records[-1]["fault_after"] = True
        if fault_stage == 0:
            cleared = sorted(f0_valid)
            f0_valid.clear()
            cache_x.clear()
            cache_z.clear()
        else:
            cleared = sorted(f1_valid)
            f1_valid.clear()
            cache_h.clear()
            cache_y.clear()
            cache_dy.clear()

        # ---- 恢复：从故障后状态求最短恢复计划并接着执行 ----
        recovery_plan = plan_recovery(
            n_micro,
            limit0,
            limit1,
            fault_stage,
            list(progress),
            dict(h_send_tick),
            dict(dh_send_tick),
            start_tick=n_pre,
        )
        for i, (a0, a1) in enumerate(recovery_plan):
            execute_tick(n_pre + i, a0, a1, "恢复")

        pre_retained = [r["retained_bytes"] for r in tick_records[:n_pre]]
        pre_consumed = [r["retained_consumed_bytes"] for r in tick_records[:n_pre]]
        fault_info = {
            "stage": fault_stage,
            "tick": fault_tick,
            "cleared_micro": [k + 1 for k in cleared],
            "redone_f0": sorted(k + 1 for k in redone_f0),
            "redone_f1": sorted(k + 1 for k in redone_f1),
            "extra_fwd0": extra_fwd0,
            "extra_fwd1": extra_fwd1,
            "recovery_ticks": len(recovery_plan),
            "retained_peak_bytes": max(pre_retained) if pre_retained else 0,
            "retained_peak_consumed_bytes": max(pre_consumed) if pre_consumed else 0,
            "inflight_used": [
                {
                    "kind": m["kind"],
                    "micro": m["micro"] + 1,
                    "send_tick": m["send_tick"] + 1,
                    "use_tick": m["use_tick"] + 1,
                }
                for m in inflight_used
            ],
        }

    # 全部反传完成后：加权累加结果再除以全局样本数 M，得到与整批同口径的全梯度
    n_samples = X.shape[0]
    grads = {name: value / n_samples for name, value in grads.items()}
    final_weights = network.sgd_update(weights, grads, lr)

    # 整批参考：同样使用步初权重，结果应与流水线一致
    ref_weights, ref_grads, ref_loss = network.full_batch_step(X, y, init_weights, lr)
    max_grad_diff = max(
        float(np.max(np.abs(grads[name] - ref_grads[name]))) for name in grads
    )
    max_weight_diff = max(
        float(np.max(np.abs(final_weights[name] - ref_weights[name]))) for name in final_weights
    )

    if fault_info is not None:
        # 与无故障试跑直接核对：权重/梯度/损失必须一致
        nf = run_pipeline(micro_batch_size, limit0, limit1, lr=lr, seed=seed)
        fault_info["nofault_ticks"] = nf["total_ticks"]
        fault_info["extra_ticks"] = len(tick_records) - nf["total_ticks"]
        fault_info["max_weight_diff_vs_nofault"] = max(
            float(np.max(np.abs(final_weights[name] - nf["final_weights"][name])))
            for name in final_weights
        )
        fault_info["max_grad_diff_vs_nofault"] = max(
            float(np.max(np.abs(grads[name] - nf["grads_mean"][name]))) for name in grads
        )
        fault_info["loss_diff_vs_nofault"] = abs(total_loss / n_samples - nf["pipeline_loss"])

    return {
        "params": {
            "micro_batch_size": micro_batch_size,
            "limit0": limit0,
            "limit1": limit1,
            "lr": lr,
            "n_micro": n_micro,
            "n_samples": n_samples,
        },
        "batches": [idx.tolist() for idx in batches],
        "plan": plan,
        "recovery_plan": recovery_plan,
        "ticks": tick_records,
        "total_ticks": len(tick_records),
        "base_ticks": base_ticks,
        "idle0": idle0,
        "idle1": idle1,
        "slot0_peak": slot0_peak,
        "slot1_peak": slot1_peak,
        "pipeline_loss": total_loss / n_samples,
        "reference_loss": ref_loss,
        "max_grad_diff": max_grad_diff,
        "max_weight_diff": max_weight_diff,
        "init_weights": init_weights,
        "final_weights": final_weights,
        "ref_weights": ref_weights,
        "grads_mean": grads,
        "ref_grads_mean": ref_grads,
        "fault": fault_info,
    }
