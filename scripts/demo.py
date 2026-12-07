"""命令行演示：打印某组参数下的最短拍计划与逐拍实况。

用法：python scripts/demo.py [微批大小] [段0槽位] [段1槽位]
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.pipeline import run_pipeline


def main() -> None:
    mb = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    l0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    l1 = int(sys.argv[3]) if len(sys.argv) > 3 else 1

    r = run_pipeline(mb, l0, l1)
    p = r["params"]
    print(
        f"微批大小={p['micro_batch_size']} 微批数={p['n_micro']} "
        f"槽位上限=({p['limit0']},{p['limit1']})"
    )
    print(f"微批划分（样本下标，0 起）：{r['batches']}")
    print(f"最少完成拍数：{r['total_ticks']}；"
          f"空等拍：段0={r['idle0']} 段1={r['idle1']}；"
          f"槽位峰值：段0={r['slot0_peak']} 段1={r['slot1_peak']}")
    print("逐拍：")
    for row in r["ticks"]:
        print(
            f"  拍{row['tick']:2d} | 段0[{row['slot0_after']}] {row['stage0']:<28}"
            f"| 段1[{row['slot1_after']}] {row['stage1']}"
        )
    print(f"损失：流水线={r['pipeline_loss']:.6f} 整批参考={r['reference_loss']:.6f}")
    print(f"梯度最大差={r['max_grad_diff']:.2e} 权重最大差={r['max_weight_diff']:.2e}")


if __name__ == "__main__":
    main()
