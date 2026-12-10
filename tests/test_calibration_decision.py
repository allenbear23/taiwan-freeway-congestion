# -*- coding: utf-8 -*-
"""[MOCK_TEST_ONLY] 僅驗證校準與決策評估邏輯，絕不作為研究結論。

全部使用合成資料，不讀取任何真實面板或預測檔。
跑法（擇一，皆為標準庫 unittest 風格，不需 pytest）：

    cd ~/workspace/highway-review/repo
    ~/workspace/highway-review/venv/bin/python -m unittest tests.test_calibration_decision -v
    python3 -m unittest tests.test_calibration_decision -v

SHAP 相關測試：shap / lightgbm 未安裝時自動跳過（skip），只測
「未安裝時拋出清楚的 ImportError」；兩者皆可用時才跑形狀測試。
"""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np
import pandas as pd

from decision_eval import counterfactual_departure_savings, shap_summary, threshold_scan
from src.calibration import (
    apply_correction,
    conformalize_calibration,
    interval_metrics,
    stratified_coverage,
)

_HAS_SHAP = importlib.util.find_spec("shap") is not None
_HAS_LGBM = importlib.util.find_spec("lightgbm") is not None


def _mock_calibration(seed: int = 42, n: int = 300):
    """[MOCK_TEST_ONLY] 區間偏窄、覆蓋率不足的合成校準集。"""
    rng = np.random.default_rng(seed)
    center = rng.normal(60.0, 10.0, size=n)
    y = center + rng.normal(0.0, 8.0, size=n)
    qlo = center - 5.0
    qhi = center + 5.0
    return y, qlo, qhi


class TestCQR(unittest.TestCase):
    def test_correction_brings_calibration_coverage_close_to_target(self):
        y, qlo, qhi = _mock_calibration()
        before = interval_metrics(y, qlo, qhi)
        self.assertLess(before["coverage"], 0.90,
                        "[MOCK_TEST_ONLY] 合成區間應先覆蓋不足")
        correction = conformalize_calibration(y, qlo, qhi, alpha=0.10)
        self.assertGreater(correction, 0.0)
        qlo_c, qhi_c = apply_correction(qlo, qhi, correction)
        after = interval_metrics(y, qlo_c, qhi_c)
        # 有限樣本分位數取法保證校準集內覆蓋率 >= ceil((n+1)*0.9)/n；
        # 留一點浮點寬容， assert 0.89 而非 0.90。
        self.assertGreaterEqual(after["coverage"], 0.89)
        self.assertGreater(after["mean_width"], before["mean_width"])

    def test_smaller_alpha_gives_larger_correction(self):
        y, qlo, qhi = _mock_calibration()
        c90 = conformalize_calibration(y, qlo, qhi, alpha=0.10)
        c80 = conformalize_calibration(y, qlo, qhi, alpha=0.20)
        self.assertGreaterEqual(c90, c80,
                                "[MOCK_TEST_ONLY] 目標覆蓋率越高修正量越大")

    def test_apply_correction_keeps_lo_le_hi(self):
        qlo = np.array([10.0, 20.0])
        qhi = np.array([10.0, 20.0])
        lo, hi = apply_correction(qlo, qhi, -5.0)
        self.assertTrue(np.all(lo <= hi))

    def test_interval_metrics_winkler_hand_computed(self):
        # 全部落在區間內：Winkler = 寬度。
        m = interval_metrics([10.0, 20.0, 30.0],
                             [9.0, 19.0, 29.0], [11.0, 21.0, 31.0])
        self.assertAlmostEqual(m["coverage"], 1.0)
        self.assertAlmostEqual(m["mean_width"], 2.0)
        self.assertAlmostEqual(m["winkler_score"], 2.0)
        # y=15 落在 [9, 11] 之外：2 + (2/0.1)*(15-11) = 82。
        m2 = interval_metrics([15.0], [9.0], [11.0], alpha=0.10)
        self.assertAlmostEqual(m2["coverage"], 0.0)
        self.assertAlmostEqual(m2["winkler_score"], 82.0)

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            conformalize_calibration([1.0, 2.0], [0.0], [3.0, 4.0])
        with self.assertRaises(ValueError):
            interval_metrics([1.0], [0.0, 1.0], [2.0, 3.0])

    def test_stratified_coverage_by_corridor(self):
        df = pd.DataFrame({
            "corridor_id": ["N5_SB"] * 4 + ["N1_SB"] * 4,
            "travel_time_min": [50.0, 55.0, 60.0, 200.0,
                                50.0, 55.0, 60.0, 65.0],
            "p50": [45.0] * 8,
            "p90": [70.0] * 8,
        })
        out = stratified_coverage(df, ["corridor_id"])
        self.assertEqual(list(out.columns),
                         ["corridor_id", "n", "coverage", "mean_width",
                          "winkler_score"])
        n5 = out[out["corridor_id"] == "N5_SB"].iloc[0]
        n1 = out[out["corridor_id"] == "N1_SB"].iloc[0]
        self.assertEqual(n5["n"], 4)
        self.assertAlmostEqual(n5["coverage"], 0.75)  # 200 落在區間外
        self.assertAlmostEqual(n1["coverage"], 1.0)
        self.assertAlmostEqual(n5["mean_width"], 25.0)


class TestThresholdScan(unittest.TestCase):
    def test_selects_highest_precision_with_recall_at_least_0_7(self):
        y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
        result = threshold_scan(y, p, thresholds=[0.3, 0.5, 0.7])
        table = result["table"]
        # 閾值 0.5：TP=6、FP=0、recall=6/7、precision=1.0，應被選中。
        row = table[table["threshold"] == 0.5].iloc[0]
        self.assertEqual(row["tp"], 6)
        self.assertEqual(row["fp"], 0)
        self.assertAlmostEqual(row["recall"], 6 / 7)
        self.assertAlmostEqual(row["precision"], 1.0)
        self.assertAlmostEqual(row["f1"], 2 * 6 / 13)
        self.assertEqual(result["best_threshold"], 0.5)
        self.assertAlmostEqual(result["best"]["precision"], 1.0)
        # 閾值 0.7 的 recall=4/7 < 0.7，不得被選。
        self.assertLess(table[table["threshold"] == 0.7].iloc[0]["recall"], 0.7)

    def test_no_operating_point_returns_none(self):
        # 正例機率都很低，任何閾值都達不到 recall 0.7（除極低閾值外；
        # 用 0.5/0.9 兩個閾值使 recall 皆不足）。
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        result = threshold_scan(y, p, thresholds=[0.5, 0.9])
        self.assertIsNone(result["best_threshold"])
        self.assertIsNone(result["best"])
        self.assertEqual(len(result["table"]), 2)

    def test_default_threshold_grid(self):
        rng = np.random.default_rng(0)
        result = threshold_scan(rng.integers(0, 2, size=50),
                                rng.random(50))
        self.assertEqual(len(result["table"]), 19)  # 0.05..0.95
        self.assertTrue(result["table"]["threshold"].is_monotonic_increasing)


class TestCounterfactual(unittest.TestCase):
    def _mock_pred_df(self) -> pd.DataFrame:
        # [MOCK_TEST_ONLY] 兩組（日期、走廊），每組 4 個時段。
        return pd.DataFrame({
            "date": ["2025-01-01"] * 4 + ["2025-01-01"] * 4,
            "corridor_id": ["N5_SB"] * 4 + ["N1_SB"] * 4,
            "time_slot_15m": [0, 1, 2, 3] * 2,
            # N5：p50 最小的 3 時段是 1、3、0；N1：p50 順序與真實相反。
            "p50": [30.0, 20.0, 40.0, 25.0,
                    20.0, 30.0, 40.0, 50.0],
        })

    def test_savings_hand_computed(self):
        pred_df = self._mock_pred_df()
        true = np.array([50.0, 30.0, 60.0, 35.0,   # N5
                         60.0, 50.0, 40.0, 30.0])  # N1
        result = counterfactual_departure_savings(pred_df, true, top_k=3)
        detail = result["detail"]
        # N5：建議時段 1、3、0，真實均值 (30+35+50)/3，最塞 60。
        n5 = detail[detail["corridor_id"] == "N5_SB"].iloc[0]
        self.assertEqual(n5["recommended_slots"], [1, 3, 0])
        self.assertAlmostEqual(n5["recommended_true_mean_min"], 115 / 3)
        self.assertAlmostEqual(n5["worst_true_min"], 60.0)
        self.assertAlmostEqual(n5["savings_min"], 65 / 3)
        self.assertTrue(n5["effective"])
        # N1：建議時段 0、1、2，真實均值 (60+50+40)/3 = 50，最塞 60。
        n1 = detail[detail["corridor_id"] == "N1_SB"].iloc[0]
        self.assertEqual(n1["recommended_slots"], [0, 1, 2])
        self.assertAlmostEqual(n1["savings_min"], 10.0)
        self.assertEqual(result["n_groups"], 2)
        self.assertAlmostEqual(result["mean_savings_min"], (65 / 3 + 10.0) / 2)
        self.assertAlmostEqual(result["effective_rate"], 1.0)
        by = result["by_corridor"]
        self.assertEqual(list(by["corridor_id"]), ["N1_SB", "N5_SB"])
        self.assertTrue(
            (by.set_index("corridor_id")["mean_savings_min"] > 0).all())

    def test_true_travel_as_dataframe_column(self):
        pred_df = self._mock_pred_df()
        true_df = pd.DataFrame({"travel_time_min":
                                [50.0, 30.0, 60.0, 35.0,
                                 60.0, 50.0, 40.0, 30.0]})
        result = counterfactual_departure_savings(pred_df, true_df, top_k=3)
        self.assertAlmostEqual(result["mean_savings_min"], (65 / 3 + 10.0) / 2)

    def test_recommendation_uses_p50_only(self):
        # 把真實值洗牌後，建議時段不應改變（建議只看 p50）。
        pred_df = self._mock_pred_df()
        true_a = np.array([50.0, 30.0, 60.0, 35.0, 60.0, 50.0, 40.0, 30.0])
        true_b = np.array([10.0, 90.0, 10.0, 90.0, 10.0, 90.0, 10.0, 90.0])
        slots_a = counterfactual_departure_savings(
            pred_df, true_a)["detail"]["recommended_slots"].tolist()
        slots_b = counterfactual_departure_savings(
            pred_df, true_b)["detail"]["recommended_slots"].tolist()
        self.assertEqual(slots_a, slots_b)


class TestShapSummary(unittest.TestCase):
    @unittest.skipIf(_HAS_SHAP, "[MOCK_TEST_ONLY] shap 已安裝時不測缺失路徑")
    def test_missing_shap_raises_import_error(self):
        with self.assertRaises(ImportError):
            shap_summary(object(), np.zeros((2, 2)), ["a", "b"])

    @unittest.skipUnless(_HAS_SHAP and _HAS_LGBM,
                          "[MOCK_TEST_ONLY] 需 shap + lightgbm 才跑形狀測試")
    def test_importance_table_shape(self):
        import lightgbm as lgb

        rng = np.random.default_rng(7)
        X = pd.DataFrame(rng.normal(size=(60, 4)),
                         columns=["f0", "f1", "f2", "f3"])
        y = (X["f0"] + X["f1"] > 0).astype(int)
        clf = lgb.LGBMClassifier(n_estimators=20, verbose=-1)
        clf.fit(X, y)
        result = shap_summary(clf, X.iloc[:20], list(X.columns))
        importance = result["importance"]
        self.assertEqual(list(importance.columns), ["feature", "mean_abs_shap"])
        self.assertEqual(len(importance), 4)
        self.assertEqual(set(importance["feature"]), set(X.columns))
        self.assertTrue(
            importance["mean_abs_shap"].is_monotonic_decreasing)
        dependence = result["dependence"]
        self.assertEqual(len(dependence), 20)
        self.assertEqual(list(dependence.columns),
                         ["feature_value", "shap_value"])
        self.assertEqual(result["dependence_feature"],
                         importance.iloc[0]["feature"])


if __name__ == "__main__":
    unittest.main()
