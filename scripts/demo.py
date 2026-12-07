"""命令行演示：打印某组参数下的最短拍计划与逐拍实况，可注入设备重启故障。

用法：python scripts/demo.py [微批大小] [段0槽位] [段1槽位] [故障段] [故障拍号]
  故障段为 0 或 1，故障拍号表示该拍结束后设备重启；两者都省略则无故障。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.pipeline import run_pipeline


def main() -> None:
    mb = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    l0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    l1 = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    fault_stage = int(sys.argv[4]) if len(sys.argv) > 4 else None
    fault_tick = int(sys.argv[5]) if len(sys.argv) > 5 else None

    r = run_pipeline(mb, l0, l1, fault_stage=fault_stage, fault_tick=fault_tick)
    p = r["params"]
    print(
        f"微批大小={p['micro_batch_size']} 微批数={p['n_micro']} "
        f"槽位上限=({p['limit0']},{p['limit1']})"
    )
    print(f"微批划分（样本下标，0 起）：{r['batches']}")
    print(f"完成拍数：{r['total_ticks']}；"
          f"空等拍：段0={r['idle0']} 段1={r['idle1']}；"
          f"槽位峰值：段0={r['slot0_peak']} 段1={r['slot1_peak']}")

    f = r["fault"]
    if f is not None:
        print(
            f"故障：拍{f['tick']}结束后段{f['stage']}重启，"
            f"清空槽位待反传中间结果（微批 {f['cleared_micro'] or '无'}）"
        )
        print(
            f"恢复：{f['recovery_ticks']} 拍（无故障 {f['nofault_ticks']} 拍，"
            f"多用 {f['extra_ticks']} 拍）；多做前向 段0={f['extra_fwd0']} 段1={f['extra_fwd1']}"
        )
        print(
            f"故障前恢复消息留存峰值 {f['retained_peak_bytes']} 字节，"
            f"其中已消费仍留存峰值 {f['retained_peak_consumed_bytes']} 字节"
        )
        used = [
            f"{m['kind']}·微批{m['micro']}(拍{m['send_tick']}→拍{m['use_tick']})"
            for m in f["inflight_used"]
        ]
        print(f"重启后接着用到的在途消息：{'、'.join(used) if used else '无'}")

    print("逐拍：")
    for row in r["ticks"]:
        marks = []
        if row["fault_after"]:
            marks.append(f"⟵拍末段{f['stage']}重启")
        for note in (row["note0"], row["note1"]):
            if note:
                marks.append(note)
        suffix = f"  ← {'；'.join(marks)}" if marks else ""
        print(
            f"  拍{row['tick']:2d}[{row['phase']}] | 段0[{row['slot0_after']}] {row['stage0']:<30}"
            f"| 段1[{row['slot1_after']}] {row['stage1']}{suffix}"
        )
    print(f"损失：流水线={r['pipeline_loss']:.6f} 整批参考={r['reference_loss']:.6f}")
    print(f"梯度最大差={r['max_grad_diff']:.2e} 权重最大差={r['max_weight_diff']:.2e}")
    if f is not None:
        print(
            f"与无故障试跑：权重最大差={f['max_weight_diff_vs_nofault']:.2e} "
            f"梯度最大差={f['max_grad_diff_vs_nofault']:.2e} "
            f"损失差={f['loss_diff_vs_nofault']:.2e}"
        )


if __name__ == "__main__":
    main()
