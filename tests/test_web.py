"""Flask 页面与接口测试。"""

import unittest

from app import create_app


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def test_get_renders_default_run(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("两段流水线", html)
        self.assertIn("最少完成拍数", html)
        self.assertIn("逐拍实际运算", html)

    def test_post_single_slot(self):
        resp = self.client.post(
            "/",
            data={"micro_batch_size": "2", "limit0": "1", "limit1": "1", "lr": "0.05"},
        )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("16", html)  # 单槽位 4 微批 → 16 拍

    def test_post_tail_batch(self):
        resp = self.client.post(
            "/",
            data={"micro_batch_size": "6", "limit0": "3", "limit1": "3", "lr": "0.05"},
        )
        html = resp.get_data(as_text=True)
        self.assertIn("尾批不足", html)

    def test_validation_errors(self):
        resp = self.client.post(
            "/",
            data={"micro_batch_size": "1", "limit0": "1", "limit1": "1", "lr": "0.05"},
        )
        self.assertIn("微批大小必须在 2～7 之间", resp.get_data(as_text=True))

        resp = self.client.post(
            "/",
            data={"micro_batch_size": "2", "limit0": "0", "limit1": "1", "lr": "0.05"},
        )
        self.assertIn("至少为 1", resp.get_data(as_text=True))

        resp = self.client.post(
            "/",
            data={"micro_batch_size": "abc", "limit0": "1", "limit1": "1", "lr": "0.05"},
        )
        self.assertIn("合法的数字", resp.get_data(as_text=True))

    def test_json_api(self):
        resp = self.client.post(
            "/api/run",
            json={"micro_batch_size": 3, "limit0": 1, "limit1": 1, "lr": 0.05},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["total_ticks"], 12)
        self.assertLess(data["max_weight_diff"], 1e-12)
        self.assertIsNone(data["fault"])

    def test_json_api_validation(self):
        resp = self.client.post("/api/run", json={"micro_batch_size": 9})
        self.assertEqual(resp.status_code, 400)


class WebFaultTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app().test_client()

    def test_post_with_stage1_restart(self):
        resp = self.client.post(
            "/",
            data={
                "micro_batch_size": "7", "limit0": "1", "limit1": "1",
                "lr": "0.05", "fault_stage": "1", "fault_tick": "2",
            },
        )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("故障与恢复", html)
        self.assertIn("段 1 重启", html)
        self.assertIn("恢复重算", html)
        self.assertIn("接着用故障前在途 h", html)  # 重算 F1 复用留存的 h
        self.assertIn("多做的前向次数", html)
        self.assertIn("恢复消息留存峰值", html)
        self.assertIn("已消费仍留存", html)

    def test_post_with_stage0_restart_marks_inflight_dh(self):
        resp = self.client.post(
            "/",
            data={
                "micro_batch_size": "7", "limit0": "1", "limit1": "1",
                "lr": "0.05", "fault_stage": "0", "fault_tick": "3",
            },
        )
        html = resp.get_data(as_text=True)
        self.assertIn("段 0 重启", html)
        self.assertIn("接着用故障前在途 dh", html)

    def test_fault_tick_validation(self):
        # 拍号超出计划拍数
        resp = self.client.post(
            "/",
            data={
                "micro_batch_size": "7", "limit0": "1", "limit1": "1",
                "lr": "0.05", "fault_stage": "0", "fault_tick": "99",
            },
        )
        self.assertIn("故障拍号必须在", resp.get_data(as_text=True))
        # 选了故障段但没填拍号
        resp = self.client.post(
            "/",
            data={
                "micro_batch_size": "7", "limit0": "1", "limit1": "1",
                "lr": "0.05", "fault_stage": "0", "fault_tick": "",
            },
        )
        self.assertIn("请填写故障拍号", resp.get_data(as_text=True))

    def test_json_api_with_fault(self):
        resp = self.client.post(
            "/api/run",
            json={
                "micro_batch_size": 7, "limit0": 1, "limit1": 1,
                "fault_stage": 1, "fault_tick": 2,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["fault"]["extra_fwd1"], 1)
        self.assertEqual(data["fault"]["retained_peak_bytes"], 7 * 4 * 8)
        self.assertEqual(data["fault"]["max_weight_diff_vs_nofault"], 0.0)
        self.assertEqual(data["total_ticks"], 5)
        self.assertEqual(data["base_ticks"], 4)

    def test_json_api_fault_validation(self):
        resp = self.client.post(
            "/api/run",
            json={"micro_batch_size": 7, "fault_stage": 1, "fault_tick": 99},
        )
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
