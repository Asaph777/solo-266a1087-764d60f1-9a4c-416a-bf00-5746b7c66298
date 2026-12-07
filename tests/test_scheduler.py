"""调度器测试：最短拍数、隔拍依赖、槽位约束、FIFO 最优性。"""

import unittest

from app.scheduler import plan_schedule


def validate_plan(plan, n_micro, limit0, limit1):
    """独立回放计划，校验所有约束并返回 (总拍数, 段0峰值, 段1峰值)。"""
    progress = [0] * n_micro          # 0..4
    f0_tick, f1_tick, b1_tick, b0_tick = {}, {}, {}, {}
    slot0 = slot1 = 0
    peak0 = peak1 = 0

    for tick, (a0, a1) in enumerate(plan):
        # 每段每拍至多一次运算
        for action in (a0, a1):
            if action is None:
                continue
            kind, k = action.split(":")
            k = int(k)
            stage = 0 if (kind == "F" and progress[k] == 0) or (
                kind == "B" and progress[k] == 3
            ) else 1
            # 跨段结果下一拍才能用
            if kind == "F" and stage == 1:
                assert tick - f0_tick[k] >= 1, "F1 未隔拍消费 h"
            if kind == "B" and stage == 0:
                assert tick - b1_tick[k] >= 1, "B0 未隔拍消费 dh"

            if kind == "F" and stage == 0:
                assert progress[k] == 0
                assert slot0 < limit0, "段0槽位超限"
                slot0 += 1
                f0_tick[k] = tick
                progress[k] = 1
            elif kind == "F" and stage == 1:
                assert progress[k] == 1
                assert slot1 < limit1, "段1槽位超限"
                slot1 += 1
                f1_tick[k] = tick
                progress[k] = 2
            elif kind == "B" and stage == 1:
                assert progress[k] == 2
                b1_tick[k] = tick
                slot1 -= 1  # 段1反传结束即归还
                progress[k] = 3
            else:  # 段0反传
                assert progress[k] == 3
                b0_tick[k] = tick
                slot0 -= 1  # 段0反传结束即归还
                progress[k] = 4

        peak0 = max(peak0, slot0)
        peak1 = max(peak1, slot1)

    assert all(p == 4 for p in progress), "存在微批未完成"
    return len(plan), peak0, peak1


class SchedulerTests(unittest.TestCase):
    def test_unconstrained_makespan_2n_plus_2(self):
        for n in range(1, 7):
            plan = plan_schedule(n, 99, 99)
            self.assertEqual(len(plan), 2 * n + 2)
            validate_plan(plan, n, 99, 99)

    def test_single_slot_serializes_to_4n(self):
        for n in range(1, 6):
            plan = plan_schedule(n, 1, 1)
            self.assertEqual(len(plan), 4 * n)
            ticks, p0, p1 = validate_plan(plan, n, 1, 1)
            self.assertEqual((p0, p1), (1, 1))

    def test_plan_respects_slot_limits(self):
        for n in range(1, 7):
            for l0 in range(1, 5):
                for l1 in range(1, 5):
                    plan = plan_schedule(n, l0, l1)
                    _, p0, p1 = validate_plan(plan, n, l0, l1)
                    self.assertLessEqual(p0, l0)
                    self.assertLessEqual(p1, l1)

    def test_tight_limit0_dominates(self):
        # 段0只有 1 槽：F0 与 B0 共用该槽，整段被迫串行 -> 4n 拍
        self.assertEqual(len(plan_schedule(4, 1, 99)), 16)
        # 段1只有 1 槽不影响总拍数（F1/B1 天然交替）
        self.assertEqual(len(plan_schedule(4, 99, 1)), 10)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            plan_schedule(0, 1, 1)
        with self.assertRaises(ValueError):
            plan_schedule(2, 0, 1)
        with self.assertRaises(ValueError):
            plan_schedule(2, 1, 0)

    def test_fifo_does_not_cost_extra_ticks(self):
        # 解除 FIFO 限制的 BFS 不应找到更短计划
        for n in range(1, 6):
            for l0, l1 in [(1, 1), (1, 2), (2, 1), (2, 2), (3, 2)]:
                ordered = len(plan_schedule(n, l0, l1, in_order=True))
                unordered = len(plan_schedule(n, l0, l1, in_order=False))
                self.assertEqual(ordered, unordered)


if __name__ == "__main__":
    unittest.main()
