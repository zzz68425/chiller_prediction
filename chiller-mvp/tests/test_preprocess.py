"""P1/P2 點位發現、載入與時間對齊測試。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.p2_align import format_interval
from src.preprocess.align import align_all, build_grid, find_gaps, infer_interval
from src.preprocess.common import load_config
from src.preprocess.discover import check_completeness, discover

CFG = load_config()

ROLE_TAGS = {
    "elec_kw": "Drivers.ModbusTcpNetwork.CH.{m}.points.KW",
    "thermal_kw": "Drivers.ModbusTcpNetwork.BTU.PROGRAM.RF_{m}_KW",
    "flow": "Drivers.ModbusTcpNetwork.BTU.RF_{m}_BTU.points.FLOW",
    "chst": "Drivers.ModbusTcpNetwork.CH.{m}.points.CHST",
    "chrt": "Drivers.ModbusTcpNetwork.CH.{m}.points.CHRT",
    "cwst": "Drivers.ModbusTcpNetwork.CH.{m}.points.CWST",
    "cwrt": "Drivers.ModbusTcpNetwork.CH.{m}.points.CWRT",
    "h_p": "Drivers.ModbusTcpNetwork.CH.{m}.points.H_P",
    "l_p": "Drivers.ModbusTcpNetwork.CH.{m}.points.L_P",
    "cond_sat_t": "Drivers.ModbusTcpNetwork.CH.{m}.points.C_T",
    "evap_sat_t": "Drivers.ModbusTcpNetwork.CH.{m}.points.E_T",
    "cop": "Drivers.ModbusTcpNetwork.BTU.PROGRAM.RF_{m}_COP",
}


def _write_point(root: Path, group: str, tag: str, timestamps, values) -> None:
    directory = root / group / tag
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"DateTime": timestamps, "Value": values, "TagName": tag}
    ).to_csv(directory / "part1.csv", index=False)


def _make_site(root: Path, machines: list[str], include_cop: bool = True) -> None:
    timestamps = pd.date_range("2026-01-01", periods=12, freq="1min")
    roles = list(CFG["discovery"]["required_per_machine"])
    if include_cop:
        roles += ["cop"]
    for machine in machines:
        for role in roles:
            _write_point(
                root,
                machine,
                ROLE_TAGS[role].format(m=machine),
                timestamps,
                np.arange(len(timestamps), dtype=float),
            )
    _write_point(
        root,
        "weather",
        "Drivers.ModbusTcpNetwork.PCD.PLC.points.OA_T",
        timestamps,
        np.arange(len(timestamps), dtype=float),
    )


class DiscoveryTests(unittest.TestCase):
    def test_machine_names_are_discovered_from_tags(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_site(root, ["UNIT_A", "UNIT_B", "UNIT_C"])
            inventory = discover(root, CFG)
            self.assertEqual(inventory.machines, ["UNIT_A", "UNIT_B", "UNIT_C"])
            self.assertTrue(check_completeness(inventory, CFG).ok)

    def test_missing_required_fails_and_optional_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_site(root, ["UNIT_A"], include_cop=False)
            inventory = discover(root, CFG)
            result = check_completeness(inventory, CFG)
            self.assertTrue(result.ok)
            self.assertEqual(result.missing_optional, {"UNIT_A": ["cop"]})

            # 移除一個必要點位後必須失敗。
            required_tag = ROLE_TAGS["flow"].format(m="UNIT_A")
            for csv_file in (root / "UNIT_A" / required_tag).glob("*.csv"):
                csv_file.unlink()
            inventory = discover(root, CFG)
            result = check_completeness(inventory, CFG)
            self.assertFalse(result.ok)
            self.assertIn("flow", result.missing_required["UNIT_A"])

    def test_unrecognised_tag_is_not_silently_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _make_site(root, ["UNIT_A"])
            timestamps = pd.date_range("2026-01-01", periods=3, freq="1min")
            _write_point(root, "misc", "Unknown.New.Sensor", timestamps, [1, 2, 3])
            inventory = discover(root, CFG)
            self.assertEqual(inventory.unmatched[0][0], "Unknown.New.Sensor")


class AlignmentTests(unittest.TestCase):
    def test_drifting_timestamps_align_without_fake_missing_values(self) -> None:
        grid = pd.date_range("2026-01-01", periods=120, freq="1min")
        drift = pd.to_timedelta(np.linspace(0, 9, len(grid)), unit="s")
        source = pd.Series(np.arange(len(grid)), index=grid + drift)
        aligned = align_all({"value": source}, grid, pd.to_timedelta(1, unit="m"))
        self.assertEqual(int(aligned.isna().sum().sum()), 0)

    def test_interval_and_filename_are_data_driven(self) -> None:
        index = pd.date_range("2026-01-01", periods=40, freq="5min")
        interval, info = infer_interval(index, CFG)
        self.assertEqual(interval, pd.to_timedelta(5, unit="m"))
        self.assertFalse(info["unstable"])
        self.assertEqual(format_interval(interval), "5min")

    def test_unstable_interval_raises(self) -> None:
        # 60 秒是唯一眾數，但多數差值落在約 300 秒，mode/median 明顯矛盾。
        seconds = np.array([60] * 20 + [300] * 15 + [301] * 14 + [302] * 11)
        index = pd.DatetimeIndex(
            pd.Timestamp("2026-01-01") + pd.to_timedelta(np.cumsum(seconds), unit="s")
        )
        with self.assertRaises(ValueError):
            infer_interval(index, CFG)

    def test_real_gap_is_detected_after_alignment(self) -> None:
        index = pd.date_range("2026-01-01", periods=10, freq="1min")
        frame = pd.DataFrame({"a": range(10), "b": range(10)}, index=index, dtype=float)
        frame.iloc[3:6] = np.nan
        gaps = find_gaps(frame, min_steps=2)
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0].n_steps, 3)

    def test_grid_uses_union_of_point_coverage(self) -> None:
        first = pd.Series(
            [1, 2], index=pd.date_range("2026-01-01 00:01", periods=2, freq="1min")
        )
        second = pd.Series(
            [3, 4], index=pd.date_range("2026-01-01 00:00", periods=2, freq="1min")
        )
        grid = build_grid({"a": first, "b": second}, pd.to_timedelta(1, unit="m"))
        self.assertEqual(grid[0], pd.Timestamp("2026-01-01 00:00"))
        self.assertEqual(grid[-1], pd.Timestamp("2026-01-01 00:02"))


if __name__ == "__main__":
    unittest.main()
