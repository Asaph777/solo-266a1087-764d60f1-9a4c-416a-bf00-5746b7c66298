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

    def test_json_api_validation(self):
        resp = self.client.post("/api/run", json={"micro_batch_size": 9})
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
