"""内置的 7 个带标签回归样本。

每个样本是一个 (x_1, x_2, x_3) -> y 的带标签观测值，
由线性关系 + 固定随机种子的噪声生成后取整硬编码，保证复现。
"""

import numpy as np

# 7 个回归样本：X 为 3 维输入，y 为 1 维标签
X = np.array(
    [
        [1.0, 2.0, 3.0],
        [2.0, 1.0, 0.0],
        [3.0, 3.0, 1.0],
        [0.0, 2.0, 4.0],
        [4.0, 0.0, 2.0],
        [2.0, 3.0, 5.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)

y = np.array(
    [
        [6.2],
        [2.9],
        [8.1],
        [5.8],
        [6.0],
        [10.5],
        [2.1],
    ],
    dtype=np.float64,
)


def split_micro_batches(micro_batch_size: int) -> list[np.ndarray]:
    """按给定微批大小切分 7 个样本，返回每个微批的样本下标数组。

    最后一个微批允许不足 micro_batch_size（尾批）。
    """
    if not (2 <= micro_batch_size <= 7):
        raise ValueError("微批大小必须在 2~7 之间")
    n = X.shape[0]
    return [np.arange(i, min(i + micro_batch_size, n)) for i in range(0, n, micro_batch_size)]
