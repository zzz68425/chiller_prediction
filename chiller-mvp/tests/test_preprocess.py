"""§14 單元測試 —— 全部用合成資料,不依賴任何特定資料集。

對應規格:資料前處理開發規格_可重複套用版.md

已實作階段(1–3)的情境:
    時間戳漂移 / 三台機台輪流 / 取樣間隔 5 分鐘 / 點位缺失 / 真實中斷 2 小時
    + 內插錨點有效性(實測踩到的 bug 的回歸測試)
待後續階段的情境(在 test_pending 標明):
    兩台同時運轉 assert(§5.2,階段 4)、MAD=0(§9,階段 5)、增量處理(§11)
"""

from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess.align import align_all, build_grid, find_gaps, infer_interval
from src.preprocess.clean import clean_and_flag, impute_short_gaps
from src.preprocess.common import Report, load_config
from src.preprocess.discover import check_completeness, discover
from src.preprocess.params import infer_run_threshold, steps_for
from src.preprocess.state import count_transitions, mark_running

CFG = load_config()
TAG_ROOT = "Drivers.ModbusTcpNetwork"

# 每個 role 對應的 tag 樣板;{m} 會替換成機台代號
ROLE_TAGS = {
    "elec_kw":    f"{TAG_ROOT}.CH.{{m}}.points.KW",
    "thermal_kw": f"{TAG_ROOT}.BTU.PROGRAM.RF_{{m}}_KW",
    "cop":        f"{TAG_ROOT}.BTU.PROGRAM.RF_{{m}}_COP",
    "flow":       f"{TAG_ROOT}.BTU.RF_{{m}}_BTU.points.FLOW",
    "chst":       f"{TAG_ROOT}.CH.{{m}}.points.CHST",
    "chrt":       f"{TAG_ROOT}.CH.{{m}}.points.CHRT",
    "cwst":       f"{TAG_ROOT}.CH.{{m}}.points.CWST",
    "cwrt":       f"{TAG_ROOT}.CH.{{m}}.points.CWRT",
    "h_p":        f"{TAG_ROOT}.CH.{{m}}.points.H_P",
    "l_p":        f"{TAG_ROOT}.CH.{{m}}.points.L_P",
}
OA_TAG = f"{TAG_ROOT}.PCD.PLC_RF.points.OA_T"


def _write_point(root: Path, group: str, tag: str, ts, values) -> None:
    d = root / group / group / tag
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "DateTime": [t.strftime("%Y-%m-%d %H:%M:%S") for t in ts],
        "Value": values,
        "TagName": tag,
        "DisplayName": tag.split(".")[-1],
    }).to_csv(d / f"{tag}_part1.csv", index=False)


def _make_site(root: Path, machines: list[str], n: int = 200,
               freq: str = "1min", roles: list[str] | None = None,
               with_oa: bool = True) -> None:
    """產生一個合成場站。目錄結構刻意多一層群組目錄,與真實資料一致。"""
    ts = pd.date_range("2026-01-01", periods=n, freq=freq)
    roles = roles or list(ROLE_TAGS)
    for m in machines:
        for role in roles:
            base = {"elec_kw": 50.0, "thermal_kw": 400.0, "cop": 8.0, "flow": 60.0,
                    "chst": 7.0, "chrt": 12.0, "cwst": 32.0, "cwrt": 30.0,
                    "h_p": 9.0, "l_p": 4.0}[role]
            _write_point(root, m, ROLE_TAGS[role].format(m=m), ts,
                         np.full(n, base) + np.random.default_rng(0).normal(0, .01, n))
    if with_oa:
        _write_point(root, "OA", OA_TAG, ts, np.full(n, 25.0))


class DiscoveryTests(unittest.TestCase):
    def test_three_machines_discovered_without_code_change(self) -> None:
        """§14:三台機台輪流 → 自動發現,不需改程式。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_site(root, ["CH4", "CH5", "CH6"])
            inv = discover(root, CFG)
            self.assertEqual(inv.machines, ["CH4", "CH5", "CH6"])
            self.assertEqual(inv.unmatched, [])
            self.assertTrue(check_completeness(inv, CFG).ok)

    def test_missing_required_fails_and_missing_optional_warns(self) -> None:
        """§14:某點位缺失 → 必要點位 FAIL、選配點位 WARN。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_site(root, ["CH4"], roles=["elec_kw", "chst", "chrt", "cwst", "cwrt"])
            comp = check_completeness(discover(root, CFG), CFG)
            self.assertIn("thermal_kw", comp.missing_required["CH4"])   # 必要 → FAIL
            self.assertIn("cop", comp.missing_optional["CH4"])          # 選配 → WARN
            self.assertFalse(comp.ok)

    def test_unrecognised_tag_is_reported_not_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_site(root, ["CH4"])
            _write_point(root, "X", f"{TAG_ROOT}.CH.CH4.points.MYSTERY",
                         pd.date_range("2026-01-01", periods=3, freq="1min"), [1, 2, 3])
            inv = discover(root, CFG)
            self.assertEqual(len(inv.unmatched), 1)


class AlignmentTests(unittest.TestCase):
    def test_drifting_timestamps_produce_no_fake_nan_or_transitions(self) -> None:
        """§14:時間戳漂移 ±5 秒 → 對齊後無假 NaN、無假啟停。

        這是 §3 的核心。resample('1min').first() 會在此情境製造假 NaN,
        每個假 NaN 再變成一次假停機。
        """
        rng = np.random.default_rng(7)
        n = 500
        # 起始秒數貼近整分交界:真實資料的漂移會反覆跨過 0/59,resample 才會誤分桶。
        # 若起點在 :30 附近,±5 秒不會跨界,resample 反而看不出問題。
        base = pd.date_range("2026-01-01 00:00:59", periods=n, freq="1min")
        drift = pd.to_timedelta(rng.integers(-5, 6, n), unit="s")
        s = pd.Series(np.full(n, 50.0), index=base + drift).sort_index()
        interval = pd.Timedelta(minutes=1)

        grid = build_grid({"elec_kw": s}, interval)
        aligned = align_all({"elec_kw": s}, grid, interval)
        # 邊界各一格可能對不上,內部不應有任何 NaN
        self.assertEqual(int(aligned["elec_kw"].iloc[1:-1].isna().sum()), 0)

        running = mark_running(aligned["elec_kw"], 10.0)
        valid = aligned["elec_kw"].notna()
        self.assertEqual(count_transitions(running, valid), 0)   # 機組一次都沒停

        # 對照組:resample 會製造假 NaN
        faked = s.resample("1min").first()
        self.assertGreater(int(faked.isna().sum()), 0)

    def test_five_minute_interval_is_inferred_and_windows_scale(self) -> None:
        """§14:取樣間隔 5 分鐘 → 間隔推導正確、穩態窗自動調整。"""
        ts = pd.date_range("2026-01-01", periods=300, freq="5min")
        interval, info = infer_interval(pd.DatetimeIndex(ts), CFG)
        self.assertEqual(interval.total_seconds(), 300.0)
        self.assertAlmostEqual(info["ratio"], 1.0)
        self.assertEqual(steps_for("15min", interval), 3)        # 1 分鐘時是 15
        self.assertEqual(steps_for("30min", interval), 6)

    def test_unstable_interval_raises(self) -> None:
        ts = pd.DatetimeIndex(
            list(pd.date_range("2026-01-01", periods=50, freq="1min"))
            + list(pd.date_range("2026-01-02", periods=50, freq="7min"))
        )
        with self.assertRaises(ValueError):
            infer_interval(ts, CFG)


class ImputationTests(unittest.TestCase):
    def test_two_hour_outage_is_not_imputed_and_is_flagged(self) -> None:
        """§14:真實中斷 2 小時 → 不補值、正確標記。"""
        idx = pd.date_range("2026-01-01", periods=400, freq="1min")
        df = pd.DataFrame({"a": np.arange(400, dtype=float)}, index=idx)
        df.iloc[100:220] = np.nan                     # 120 分鐘中斷
        out, imputed = impute_short_gaps(df, max_steps=15)
        self.assertEqual(int(imputed.sum().sum()), 0)
        self.assertTrue(out.iloc[100:220, 0].isna().all())
        gaps = find_gaps(df, min_steps=2)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0].n_steps, 120)

    def test_short_gap_is_imputed_and_edges_are_not(self) -> None:
        idx = pd.date_range("2026-01-01", periods=12, freq="1min")
        s = pd.Series([np.nan, 2., 3., np.nan, np.nan, 6., 7., 8., 9., 10., 11., np.nan],
                      index=idx)
        out, imputed = impute_short_gaps(pd.DataFrame({"a": s}), max_steps=5)
        self.assertEqual(int(imputed["a"].sum()), 2)          # 中間兩格補
        self.assertTrue(pd.isna(out["a"].iloc[0]))            # 邊界不補
        self.assertTrue(pd.isna(out["a"].iloc[-1]))


class AnchorValidityRegressionTests(unittest.TestCase):
    """回歸測試:內插的錨點必須是有效值(資料處理原則 C)。

    真實踩到的情境 —— 通訊中斷結束後 BMS 連寫三列 0,其中最後一列因為
    「不是全欄位皆 0」而躲過偵測,結果外氣溫度被線性內插成 27.5°C → 0°C,
    整段還被標成可訓練。
    """

    def _frame(self) -> pd.DataFrame:
        idx = pd.date_range("2026-02-25 11:45", periods=30, freq="1min")
        df = pd.DataFrame({
            "oa_t": 27.5, "M1.elec_kw": 48.0, "M1.thermal_kw": 460.0, "M1.cop": 9.5,
            "M1.flow": 60.0, "M1.chst": 7.0, "M1.chrt": 12.0,
            "M1.cwst": 32.0, "M1.cwrt": 30.0, "M1.h_p": 9.0, "M1.l_p": 4.0,
        }, index=idx)
        df.iloc[8:15] = np.nan                 # 7 分鐘真實中斷
        df.iloc[15:17] = 0.0                   # BMS 回填:全欄位皆 0
        df.iloc[17, df.columns.get_loc("oa_t")] = 0.0          # 只有 oa_t 是 0
        df.iloc[17, df.columns.get_loc("M1.chst")] = 0.0
        df.iloc[18:, df.columns.get_loc("oa_t")] = 26.5
        return df

    def _derived(self) -> dict:
        return {
            "interval_s": 60.0, "interp_limit_steps": 15, "transient_steps": 0,
            "run_thresholds": {"M1": {"threshold": 10.0}},
            "steady": {"window_steps": 3, "roles": [], "absolute_thresholds_running_only": {}},
        }

    def test_zero_written_after_outage_never_anchors_interpolation(self) -> None:
        raw = self._frame()
        before = raw.copy(deep=True)
        res = clean_and_flag(raw, ["M1"], self._derived(), deepcopy(CFG))

        pd.testing.assert_frame_equal(raw, before)            # 不得就地改動輸入
        filled = res.values["oa_t"].iloc[8:18]
        self.assertTrue((filled > 26.0).all(),
                        f"內插值掉到 {filled.min():.2f},代表錨點用到了無效的 0")
        self.assertTrue(res.flags["imputed.oa_t"].iloc[8:18].all())
        # 補過的列一律不得進入分析集(§6.2:補過的點必然看起來正常)
        self.assertFalse(res.flags["M1.analysis_ready"].iloc[8:18].any())

    def test_real_gap_is_recorded_before_cleaning(self) -> None:
        """中斷紀錄必須在清洗前擷取,否則補值後就消失了。"""
        res = clean_and_flag(self._frame(), ["M1"], self._derived(), deepcopy(CFG))
        self.assertEqual(int(res.flags["gap.all_columns"].sum()), 7)


class RunThresholdTests(unittest.TestCase):
    def test_bimodal_threshold_is_midpoint_of_largest_gap(self) -> None:
        v = pd.Series([0.0] * 50 + list(np.linspace(21.1, 90.0, 50)))
        rt = infer_run_threshold(v, CFG, "M1")
        self.assertAlmostEqual(rt.threshold, 21.1 / 2, places=6)
        self.assertEqual(rt.method, "max_gap")

    def test_non_bimodal_distribution_refuses_to_guess(self) -> None:
        v = pd.Series(np.linspace(0, 100, 500))       # 連續分布,無雙峰
        with self.assertRaises(ValueError):
            infer_run_threshold(v, CFG, "M1")


class PendingScenarios(unittest.TestCase):
    """§14 尚未實作的情境,待對應階段完成後補上。"""

    @unittest.skip("§5.2 廠級合併 assert —— 階段 4")
    def test_two_machines_running_simultaneously_aborts(self) -> None: ...

    @unittest.skip("§9.1 MAD=0 退化偵測 —— 階段 5")
    def test_constant_signal_is_flagged_degenerate(self) -> None: ...

    @unittest.skip("§11 增量處理接縫連續性 —— 階段 6")
    def test_incremental_seam_statistics_are_continuous(self) -> None: ...


if __name__ == "__main__":
    unittest.main(verbosity=2)
