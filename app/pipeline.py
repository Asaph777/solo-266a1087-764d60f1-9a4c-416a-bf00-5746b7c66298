"""按调度计划实际执行两段流水线，并统计空等拍与槽位峰值。

执行规则：
  * 每拍每段最多一次运算；段间通过“邮箱”传递 h / dh，
    发送当拍写入、下一拍才可读取（跨段结果下一拍才能用）；
  * 微批激活占用的槽位到本段反传结束才归还；
  * 全部微批都使用步初权重；梯度按样本数加权汇总，
    所有反传完成后才做一次 SGD 更新。
"""

import numpy as np

from . import network
from .data import X, y, split_micro_batches
from .scheduler import plan_schedule


def _parse_action(action: str | None) -> tuple[str, int] | None:
    if action is None:
        return None
    kind, k = action.split(":")
    return kind, int(k)


def run_pipeline(
    micro_batch_size: int,
    limit0: int,
    limit1: int,
    lr: float = 0.05,
    seed: int = network.INIT_SEED,
) -> dict:
    """执行一整步流水线训练并返回计划、逐拍实况、槽位指标与权重结果。"""
    batches = split_micro_batches(micro_batch_size)
    n_micro = len(batches)
    plan = plan_schedule(n_micro, limit0, limit1)

    init_weights = network.init_weights(seed)
    weights = network.clone_weights(init_weights)  # 全程只读，直到最后一次更新
    grads = network.zero_grads()

    # 每个微批的前向中间结果
    cache_x: dict[int, np.ndarray] = {}
    cache_z: dict[int, np.ndarray] = {}
    cache_h: dict[int, np.ndarray] = {}
    cache_y: dict[int, np.ndarray] = {}
    cache_dy: dict[int, np.ndarray] = {}

    # 段间邮箱：记录 (数据, 写入拍)，写入的下一拍起才对另一段可见，
    # 未被消费的消息保留，不会因为某段空等而丢失
    h_mailbox: dict[int, tuple[np.ndarray, int]] = {}
    dh_mailbox: dict[int, tuple[np.ndarray, int]] = {}

    slot0_used = 0
    slot1_used = 0
    slot0_peak = 0
    slot1_peak = 0
    idle0 = 0
    idle1 = 0
    total_loss = 0.0
    tick_records = []

    for tick, (act0, act1) in enumerate(plan):
        # 仅“写入拍 < 当前拍”的消息可见（跨段结果下一拍才能用）；
        # 邮箱本身不清空，未消费的消息后续拍仍可取
        h_available = {k: v for k, (v, t) in h_mailbox.items() if t < tick}
        dh_available = {k: v for k, (v, t) in dh_mailbox.items() if t < tick}

        detail0 = "空等"
        detail1 = "空等"
        peak0_before, peak1_before = slot0_used, slot1_used

        parsed0 = _parse_action(act0)
        parsed1 = _parse_action(act1)

        # ---- 段 0 ----
        if parsed0 is not None:
            kind, k = parsed0
            idx = batches[k]
            if kind == "F":
                x_mb = X[idx]
                h_mb, z_mb = network.stage0_forward(x_mb, weights)
                cache_x[k] = x_mb
                cache_z[k] = z_mb
                h_mailbox[k] = (h_mb, tick)  # 下一拍段 1 才能取
                slot0_used += 1
                detail0 = f"F0 微批{k+1}（{len(idx)} 样本）→ 写入 h"
            else:  # B
                dh = dh_available[k]
                g0 = network.stage0_backward(cache_x[k], cache_z[k], dh)
                m = len(idx)
                # 微批梯度带 1/m 归一化，按样本数 m 加权累加
                grads["W1"] += m * g0["W1"]
                grads["b1"] += m * g0["b1"]
                slot0_used -= 1  # 本段反传结束，归还槽位
                detail0 = f"B0 微批{k+1} → 归还段0槽位"
        else:
            idle0 += 1

        # ---- 段 1 ----
        if parsed1 is not None:
            kind, k = parsed1
            idx = batches[k]
            if kind == "F":
                h_mb = h_available[k]
                pred = network.stage1_forward(h_mb, weights)
                cache_h[k] = h_mb
                cache_y[k] = y[idx]
                loss, dy = network.mse_and_dy(pred, cache_y[k])
                cache_dy[k] = dy
                total_loss += len(idx) * loss
                slot1_used += 1
                detail1 = f"F1 微批{k+1}（损失 {loss:.4f}）→ 存激活"
            else:  # B
                g1, dh = network.stage1_backward(cache_h[k], cache_dy[k], weights)
                m = len(idx)
                grads["W2"] += m * g1["W2"]
                grads["b2"] += m * g1["b2"]
                dh_mailbox[k] = (dh, tick)  # 下一拍段 0 才能取
                slot1_used -= 1  # 本段反传结束，归还槽位
                detail1 = f"B1 微批{k+1} → 归还段1槽位，送出 dh"
        else:
            idle1 += 1

        slot0_peak = max(slot0_peak, slot0_used, peak0_before)
        slot1_peak = max(slot1_peak, slot1_used, peak1_before)

        tick_records.append(
            {
                "tick": tick + 1,
                "stage0": detail0,
                "stage1": detail1,
                "slot0_after": slot0_used,
                "slot1_after": slot1_used,
            }
        )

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
        "ticks": tick_records,
        "total_ticks": len(plan),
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
    }
