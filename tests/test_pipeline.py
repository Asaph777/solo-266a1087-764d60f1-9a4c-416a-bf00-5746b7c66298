"""数据切分与流水线数值等价性测试（含单槽位与尾批不足场景）。"""

import unittest

import numpy as np

from app.data import X, split_micro_batches
from app.network import full_batch_step, init_weights
from app.pipeline import run_pipeline


class DataTests(unittest.TestCase):
    def test_seven_labeled_samples(self):
        self.assertEqual(X.shape, (7, 3))

    def test_micro_batch_split_including_tail(self):
        cases = {
            2: [2, 2, 2, 1],  # 尾批只有 1 个样本
            3: [3, 3, 1],     # 尾批 1 个
            4: [4, 3],        # 尾批 3 个
            5: [5, 2],
            6: [6, 1],        # 尾批 1 个
            7: [7],
        }
        for mb, sizes in cases.items():
            batches = split_micro_batches(mb)
            self.assertEqual([len(b) for b in batches], sizes)
            # 切分必须覆盖全部 7 个样本且不重不漏
            self.assertEqual(np.concatenate(batches).tolist(), list(range(7)))

    def test_invalid_micro_batch_size(self):
        for bad in (1, 8, 0):
            with self.assertRaises(ValueError):
                split_micro_batches(bad)


class PipelineEquivalenceTests(unittest.TestCase):
    def test_matches_full_batch_for_all_micro_batch_sizes(self):
        w0 = init_weights()
        ref_w, ref_g, _ = full_batch_step(X, np.array(
            [[6.2], [2.9], [8.1], [5.8], [6.0], [10.5], [2.1]]
        ), w0, 0.05)
        for mb in range(2, 8):
            r = run_pipeline(mb, 99, 99, lr=0.05)
            np.testing.assert_allclose(
                r["final_weights"]["W1"], ref_w["W1"], atol=1e-12
            )
            np.testing.assert_allclose(
                r["final_weights"]["W2"], ref_w["W2"], atol=1e-12
            )
            np.testing.assert_allclose(
                r["grads_mean"]["b1"], ref_g["b1"], atol=1e-12
            )
            self.assertLessEqual(r["max_weight_diff"], 1e-12)
            self.assertLessEqual(r["max_grad_diff"], 1e-12)

    def test_tail_batch_run(self):
        # mb=3 -> 3+3+1，尾批不足
        r = run_pipeline(3, 99, 99)
        self.assertEqual([len(b) for b in r["batches"]], [3, 3, 1])
        self.assertEqual(r["total_ticks"], 8)
        self.assertLessEqual(r["max_weight_diff"], 1e-12)

    def test_single_slot_run_metrics(self):
        r = run_pipeline(2, 1, 1)
        self.assertEqual(r["total_ticks"], 16)
        self.assertEqual((r["slot0_peak"], r["slot1_peak"]), (1, 1))
        self.assertEqual((r["idle0"], r["idle1"]), (8, 8))
        self.assertLessEqual(r["max_weight_diff"], 1e-12)
        # 逐拍槽位占用永远不超过 1
        for row in r["ticks"]:
            self.assertLessEqual(row["slot0_after"], 1)
            self.assertLessEqual(row["slot1_after"], 1)

    def test_slot_peaks_and_idle_counts(self):
        r = run_pipeline(2, 4, 4)
        self.assertEqual((r["slot0_peak"], r["slot1_peak"]), (4, 4))
        self.assertEqual(r["idle0"] + r["idle1"], 4)  # 10 拍 × 2 段 = 20 个槽拍，16 个运算
        for row in r["ticks"]:
            self.assertGreaterEqual(row["slot0_after"], 0)
            self.assertGreaterEqual(row["slot1_after"], 0)

    def test_weights_frozen_until_all_backward_done(self):
        # 不同槽位限额只改变拍数，不改变数值结果
        a = run_pipeline(2, 1, 1)
        b = run_pipeline(2, 4, 4)
        for name in a["final_weights"]:
            np.testing.assert_array_equal(
                a["final_weights"][name], b["final_weights"][name]
            )

    def test_losses_identical(self):
        for mb in range(2, 8):
            r = run_pipeline(mb, 2, 2)
            self.assertAlmostEqual(
                r["pipeline_loss"], r["reference_loss"], places=12
            )


if __name__ == "__main__":
    unittest.main()
