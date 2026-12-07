"""两层全连接网络（ReLU 激活 + MSE 损失）的前向、反传与整批参考实现。

网络被拆到两个模拟设备上：
    段 0：h = ReLU(x W1 + b1)   （输入 3 维 -> 隐藏 4 维）
    段 1：ŷ = h W2 + b2         （隐藏 4 维 -> 输出 1 维）

所有微批都用整步开始时的同一份初始权重，梯度先按微批累加，
等全部反传结束才做一次 SGD 更新。
"""

import numpy as np

INPUT_DIM = 3
HIDDEN_DIM = 4
OUTPUT_DIM = 1

INIT_SEED = 20261207


def init_weights(seed: int = INIT_SEED) -> dict[str, np.ndarray]:
    """用固定随机种子初始化整步权重（两段共享同一份初始权重）。"""
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(scale=0.5, size=(INPUT_DIM, HIDDEN_DIM)).copy(),
        "b1": np.zeros((HIDDEN_DIM,)),
        "W2": rng.normal(scale=0.5, size=(HIDDEN_DIM, OUTPUT_DIM)).copy(),
        "b2": np.zeros((OUTPUT_DIM,)),
    }


def clone_weights(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: value.copy() for name, value in weights.items()}


def stage0_forward(x_mb: np.ndarray, weights: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """段 0 前向：返回激活 h 与预激活 z（反传需要）。"""
    z = x_mb @ weights["W1"] + weights["b1"]
    h = np.maximum(z, 0.0)
    return h, z


def stage1_forward(h_mb: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    """段 1 前向：返回预测值 ŷ。"""
    return h_mb @ weights["W2"] + weights["b2"]


def mse_and_dy(pred_mb: np.ndarray, y_mb: np.ndarray) -> tuple[float, np.ndarray]:
    """返回该微批的平均 MSE 损失以及对 ŷ 的梯度（微批内按 1/m 归一化）。"""
    m = y_mb.shape[0]
    loss = float(np.mean((pred_mb - y_mb) ** 2))
    dy = 2.0 * (pred_mb - y_mb) / m
    return loss, dy


def stage1_backward(
    h_mb: np.ndarray, dy: np.ndarray, weights: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """段 1 反传：产出本段梯度与传给段 0 的 dh（下一拍才可用）。"""
    grads = {
        "W2": h_mb.T @ dy,
        "b2": dy.sum(axis=0),
    }
    dh = dy @ weights["W2"].T
    return grads, dh


def stage0_backward(
    x_mb: np.ndarray, z_mb: np.ndarray, dh: np.ndarray
) -> dict[str, np.ndarray]:
    """段 0 反传：经过 ReLU 后产出本段梯度。"""
    dz = dh * (z_mb > 0)
    return {
        "W1": x_mb.T @ dz,
        "b1": dz.sum(axis=0),
    }


def zero_grads() -> dict[str, np.ndarray]:
    return {
        "W1": np.zeros((INPUT_DIM, HIDDEN_DIM)),
        "b1": np.zeros((HIDDEN_DIM,)),
        "W2": np.zeros((HIDDEN_DIM, OUTPUT_DIM)),
        "b2": np.zeros((OUTPUT_DIM,)),
    }


def sgd_update(
    weights: dict[str, np.ndarray], grads: dict[str, np.ndarray], lr: float
) -> dict[str, np.ndarray]:
    """全部反传完成后执行一次 SGD，返回更新后的权重。"""
    return {name: value - lr * grads[name] for name, value in weights.items()}


def full_batch_step(
    x: np.ndarray,
    targets: np.ndarray,
    weights: dict[str, np.ndarray],
    lr: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]:
    """整批参考训练：一次性前向/反传，用于核对流水线结果。

    整批损失为逐样本 MSE（除以全局样本数 M），与“微批内 1/m 归一化 +
    按样本数 m 加权汇总”的流水线口径代数一致。

    返回 (更新后权重, 梯度, 平均损失)。
    """
    n_total = x.shape[0]
    h, z = stage0_forward(x, weights)
    pred = stage1_forward(h, weights)
    loss = float(np.mean((pred - targets) ** 2))
    dy = 2.0 * (pred - targets) / n_total
    g1, dh = stage1_backward(h, dy, weights)
    g0 = stage0_backward(x, z, dh)
    grads = {**g0, **g1}
    updated = sgd_update(weights, grads, lr)
    return updated, grads, loss
