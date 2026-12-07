"""设备重启恢复测试：恢复调度、在途消息复用、损失不重计、权重与无故障一致。"""

import unittest

import numpy as np

from app.pipeline import run_pipeline
from app.scheduler import plan_recovery

HIDDEN_BYTES = 4 * 8  # 隐藏维 4 × float64


def _progress_after(ticks_result, n_micro, upto):
    """按逐拍记录回放 upto 拍（1 起）后的各微批进度。"""
    progress = [0] * n_micro
    for row in ticks_result[:upto]:
        for act in (row["act0"], row["act1"]):
            if act is None:
                continue
            kind, k = act.split(":")
            k = int(k)
            if kind in ("F0", "F1") and progress[k] in (0, 1):
                progress[k] += 1
            elif kind in ("B0", "B1"):
                progress[k] += 1
    return progress


def validate_recovery_plan(plan, n_micro, limit0, limit1, fault_stage, progress0,
                           h_send_tick, dh_send_tick, start_tick):
    """独立回放恢复计划，校验全部约束，返回恢复拍数。"""
    progress = list(progress0)
    if fault_stage == 0:
        v0 = [False] * n_micro
        v1 = [p == 2 for p in progress]
    else:
        v0 = [1 <= p <= 3 for p in progress]
        v1 = [False] * n_micro
    h_sent = dict(h_send_tick)
    dh_sent = dict(dh_send_tick)

    for i, (a0, a1) in enumerate(plan):
        tick = start_tick + i
        # 每段每拍至多一次运算：计划里每段每拍本就只有一格动作
        for act in (a0, a1):
            if act is None:
                continue
            kind, k = act.split(":")
            k = int(k)
            if kind == "F0":
                assert sum(v0) < limit0, "段0槽位超限"
                assert progress[k] == 0 or (progress[k] in (1, 2, 3) and not v0[k])
                v0[k] = True
                if progress[k] == 0:
                    progress[k] = 1
                h_sent.setdefault(k, tick)
            elif kind == "F1":
                assert sum(v1) < limit1, "段1槽位超限"
                assert progress[k] == 1 or (progress[k] == 2 and not v1[k])
                assert h_sent[k] < tick, "F1 未隔拍消费 h"
                v1[k] = True
                if progress[k] == 1:
                    progress[k] = 2
            elif kind == "B1":
                assert progress[k] == 2 and v1[k], "B1 前向无效或已完成（反传不得重做）"
                progress[k] = 3
                v1[k] = False
                dh_sent[k] = tick
            else:  # B0
                assert progress[k] == 3 and v0[k], "B0 前向无效或已完成（反传不得重做）"
                assert dh_sent[k] < tick, "B0 未隔拍消费 dh"
                progress[k] = 4
                v0[k] = False

    assert all(p == 4 for p in progress), "恢复后存在微批未完成"
    return len(plan)


class RecoverySchedulerTests(unittest.TestCase):
    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            plan_recovery(2, 1, 1, 2, [0, 0], {}, {}, 0)
        with self.assertRaises(ValueError):
            plan_recovery(2, 0, 1, 0, [0, 0], {}, {}, 0)
        with self.assertRaises(ValueError):
            plan_recovery(2, 1, 1, 0, [0], {}, {}, 0)

    def test_nothing_to_recover_when_all_done(self):
        plan = plan_recovery(2, 1, 1, 0, [4, 4], {0: 0, 1: 1}, {0: 2, 1: 3}, 4)
        self.assertEqual(plan, [])

    def test_stage1_restart_redoes_only_f1(self):
        # 微批 0 已 F1（进度 2），微批 1 已 F0（进度 1）；段 1 重启
        plan = plan_recovery(2, 2, 2, 1, [2, 1], {0: 0, 1: 1}, {}, 3)
        validate_recovery_plan(plan, 2, 2, 2, 1, [2, 1], {0: 0, 1: 1}, {}, 3)
        kinds = [a for row in plan for a in row if a]
        # 微批 0 重算 F1 后 B1；微批 1 正常 F1→B1；两者最后都 B0；无任何反传被重做
        self.assertEqual(kinds.count("F1:0"), 1)
        self.assertEqual(kinds.count("B1:0"), 1)
        self.assertEqual(kinds.count("B0:0"), 1)

    def test_stage0_restart_redoes_f0_for_inflight_micro_batches(self):
        # 微批 0 已 B1（进度 3），微批 1 已 F1（进度 2）；段 0 重启
        plan = plan_recovery(2, 2, 2, 0, [3, 2], {0: 0, 1: 1}, {0: 2}, 4)
        validate_recovery_plan(plan, 2, 2, 2, 0, [3, 2], {0: 0, 1: 1}, {0: 2}, 4)
        kinds = [a for row in plan for a in row if a]
        # 两个微批的段0前向都丢了，都要重算；B1 已完成的不重做
        self.assertEqual(kinds.count("F0:0"), 1)
        self.assertEqual(kinds.count("F0:1"), 1)
        self.assertNotIn("B1:0", kinds)

    def test_fifo_not_shorter_than_unordered_recovery(self):
        # 放开微批顺序的恢复计划不长于 FIFO；多数情形两者一致，
        # 但恢复状态进度参差时 FIFO 可能多等拍，故流水线默认用放开顺序求解
        scenarios = []
        for mb in (2, 3, 4, 7):
            nf = run_pipeline(mb, 2, 2)
            n_micro = nf["params"]["n_micro"]
            for stage in (0, 1):
                for t in (1, 2, 3, nf["base_ticks"] // 2, nf["base_ticks"]):
                    progress = _progress_after(nf["ticks"], n_micro, t)
                    h_sent, dh_sent = {}, {}
                    for row in nf["ticks"][:t]:
                        for act in (row["act0"], row["act1"]):
                            if act is None:
                                continue
                            kind, k = act.split(":")
                            k = int(k)
                            if kind == "F0":
                                h_sent.setdefault(k, row["tick"] - 1)
                            elif kind == "B1":
                                dh_sent[k] = row["tick"] - 1
                    scenarios.append((n_micro, stage, progress, h_sent, dh_sent, t))
        shorter = 0
        for n_micro, stage, progress, h_sent, dh_sent, t in scenarios:
            ordered = plan_recovery(n_micro, 2, 2, stage, progress, h_sent, dh_sent, t,
                                    in_order=True)
            unordered = plan_recovery(n_micro, 2, 2, stage, progress, h_sent, dh_sent, t,
                                      in_order=False)
            self.assertLessEqual(len(unordered), len(ordered))
            validate_recovery_plan(unordered, n_micro, 2, 2, stage, progress,
                                   h_sent, dh_sent, t)
            if len(unordered) < len(ordered):
                shorter += 1
        # 记录实测：确实存在 FIFO 更慢的情形（供 README 引用）
        self.assertGreater(shorter, 0)


class RecoveryPipelineTests(unittest.TestCase):
    def test_weights_match_nofault_for_full_matrix(self):
        for mb in range(2, 8):
            for l0, l1 in [(1, 1), (2, 2), (4, 4), (1, 99), (99, 1)]:
                nf = run_pipeline(mb, l0, l1)
                for stage in (0, 1):
                    for t in range(1, nf["base_ticks"] + 1):
                        r = run_pipeline(mb, l0, l1, fault_stage=stage, fault_tick=t)
                        f = r["fault"]
                        self.assertLessEqual(
                            f["max_weight_diff_vs_nofault"], 1e-12,
                            f"mb={mb} L=({l0},{l1}) 段{stage} 拍{t} 权重不一致",
                        )
                        self.assertLessEqual(f["max_grad_diff_vs_nofault"], 1e-12)
                        self.assertLessEqual(f["loss_diff_vs_nofault"], 1e-12)
                        self.assertLessEqual(r["max_weight_diff"], 1e-12)

    def test_completed_backwards_never_redone(self):
        for stage in (0, 1):
            for t in range(1, 11):
                r = run_pipeline(2, 4, 4, fault_stage=stage, fault_tick=t)
                n_micro = r["params"]["n_micro"]
                count = {f"B0:{k}": 0 for k in range(n_micro)}
                count.update({f"B1:{k}": 0 for k in range(n_micro)})
                fwd = {f"F0:{k}": 0 for k in range(n_micro)}
                fwd.update({f"F1:{k}": 0 for k in range(n_micro)})
                for row in r["ticks"]:
                    for act in (row["act0"], row["act1"]):
                        if act is None:
                            continue
                        if act in count:
                            count[act] += 1
                        if act in fwd:
                            fwd[act] += 1
                # 每个微批的每次反传全程恰好一次
                self.assertTrue(all(v == 1 for v in count.values()))
                # 前向：正常一次 + 恢复重算次数
                for k in range(n_micro):
                    self.assertEqual(fwd[f"F0:{k}"], 1 + (1 if k + 1 in r["fault"]["redone_f0"] else 0))
                    self.assertEqual(fwd[f"F1:{k}"], 1 + (1 if k + 1 in r["fault"]["redone_f1"] else 0))

    def test_extra_forward_counts_match_cleared_micro_batches(self):
        for mb in (2, 3, 5, 7):
            nf = run_pipeline(mb, 4, 4)
            for stage in (0, 1):
                for t in (1, 3, nf["base_ticks"]):
                    r = run_pipeline(mb, 4, 4, fault_stage=stage, fault_tick=t)
                    f = r["fault"]
                    # 清空几个槽位就要重算几次前向
                    if stage == 0:
                        self.assertEqual(f["extra_fwd0"], len(f["cleared_micro"]))
                        self.assertEqual(f["extra_fwd1"], 0)
                    else:
                        self.assertEqual(f["extra_fwd1"], len(f["cleared_micro"]))
                        self.assertEqual(f["extra_fwd0"], 0)

    def test_inflight_h_reused_after_stage1_restart(self):
        # 题目要求的自测情形：段1重启后，重算 F1 接着用故障前在途的 h
        r = run_pipeline(7, 1, 1, fault_stage=1, fault_tick=2)
        f = r["fault"]
        self.assertEqual(f["extra_fwd1"], 1)
        self.assertEqual(f["cleared_micro"], [1])
        self.assertEqual(f["redone_f1"], [1])
        # h 在拍 1 写入，拍 3 被重算的 F1 消费
        self.assertIn(
            {"kind": "h", "micro": 1, "send_tick": 1, "use_tick": 3},
            f["inflight_used"],
        )
        notes = " ".join(row["note1"] for row in r["ticks"])
        self.assertIn("接着用故障前在途 h", notes)
        self.assertIn("损失不重计", r["ticks"][2]["stage1"])
        self.assertEqual(f["max_weight_diff_vs_nofault"], 0.0)
        self.assertEqual(f["loss_diff_vs_nofault"], 0.0)

    def test_inflight_dh_reused_after_stage0_restart(self):
        # 段0重启后，B0 接着用故障前在途的 dh
        r = run_pipeline(7, 1, 1, fault_stage=0, fault_tick=3)
        f = r["fault"]
        self.assertEqual(f["extra_fwd0"], 1)
        self.assertIn(
            {"kind": "dh", "micro": 1, "send_tick": 3, "use_tick": 5},
            f["inflight_used"],
        )
        notes = " ".join(row["note0"] for row in r["ticks"])
        self.assertIn("接着用故障前在途 dh", notes)
        self.assertEqual(f["max_weight_diff_vs_nofault"], 0.0)

    def test_loss_not_recounted_by_recovery_forward(self):
        # 段1在微批1 F1 完成后重启：重算 F1 不得重复计损失
        r = run_pipeline(2, 4, 4, fault_stage=1, fault_tick=2)
        f = r["fault"]
        self.assertGreaterEqual(f["extra_fwd1"], 1)
        self.assertEqual(f["loss_diff_vs_nofault"], 0.0)
        self.assertAlmostEqual(r["pipeline_loss"], r["reference_loss"], places=12)

    def test_retention_peak_bytes_single_micro_batch(self):
        # 单微批 7 样本：h 与 dh 各 7×4×8 = 224 字节
        r = run_pipeline(7, 1, 1, fault_stage=1, fault_tick=4)
        f = r["fault"]
        self.assertEqual(f["retained_peak_bytes"], 7 * HIDDEN_BYTES)
        self.assertEqual(f["retained_peak_consumed_bytes"], 7 * HIDDEN_BYTES)
        # 逐拍留存：拍1 h 在途 224；拍2 h 已消费留存 224；拍3 dh 224；拍4 清空
        retained = [row["retained_bytes"] for row in r["ticks"][:4]]
        consumed = [row["retained_consumed_bytes"] for row in r["ticks"][:4]]
        self.assertEqual(retained, [224, 224, 224, 0])
        self.assertEqual(consumed, [0, 224, 0, 0])

    def test_retention_peak_bytes_multi_micro_batch(self):
        # mb=2：微批样本 2/2/2/1 -> h 字节 64/64/64/32
        r = run_pipeline(2, 4, 4, fault_stage=0, fault_tick=4)
        f = r["fault"]
        self.assertEqual(f["retained_peak_bytes"], 64 * 3 + 32)
        self.assertEqual(f["retained_peak_consumed_bytes"], 64 * 3)
        # 已消费留存不会超过总留存
        for row in r["ticks"]:
            self.assertLessEqual(row["retained_consumed_bytes"], row["retained_bytes"])

    def test_fault_at_last_tick_needs_no_recovery(self):
        nf = run_pipeline(2, 2, 2)
        r = run_pipeline(2, 2, 2, fault_stage=0, fault_tick=nf["base_ticks"])
        f = r["fault"]
        self.assertEqual(f["recovery_ticks"], 0)
        self.assertEqual(f["extra_fwd0"] + f["extra_fwd1"], 0)
        self.assertEqual(r["total_ticks"], nf["total_ticks"])
        self.assertEqual(f["max_weight_diff_vs_nofault"], 0.0)

    def test_fault_marks_and_phases_in_tick_records(self):
        r = run_pipeline(2, 4, 4, fault_stage=1, fault_tick=3)
        # 故障拍所在行有标记，之前为“正常”，之后为“恢复”
        self.assertTrue(r["ticks"][2]["fault_after"])
        self.assertTrue(all(row["phase"] == "正常" for row in r["ticks"][:3]))
        self.assertTrue(all(row["phase"] == "恢复" for row in r["ticks"][3:]))
        self.assertFalse(any(row["fault_after"] for row in r["ticks"][3:]))

    def test_invalid_fault_tick_rejected(self):
        with self.assertRaises(ValueError):
            run_pipeline(2, 2, 2, fault_stage=0, fault_tick=0)
        with self.assertRaises(ValueError):
            run_pipeline(2, 2, 2, fault_stage=1, fault_tick=99)
        with self.assertRaises(ValueError):
            run_pipeline(2, 2, 2, fault_stage=2, fault_tick=1)

    def test_slot_limits_respected_during_recovery(self):
        for stage in (0, 1):
            for t in range(1, 17):
                r = run_pipeline(2, 1, 1, fault_stage=stage, fault_tick=t)
                for row in r["ticks"]:
                    self.assertLessEqual(row["slot0_after"], 1)
                    self.assertLessEqual(row["slot1_after"], 1)


if __name__ == "__main__":
    unittest.main()
