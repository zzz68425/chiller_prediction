"""分析資料契約：由對齊寬表建立運轉中廠級資料，並安全降頻。

清洗只做三件事：以 ``elec_kw > 0`` 選出運轉機台、拒絕多機同時運轉、把
NaN／inf／型別溢位哨兵留作缺值。沒有內插，也沒有物理合理值域門檻。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..preprocess.common import InvariantError, Report, duration_seconds

MACHINE_COL = "machine"
N_SAMPLES_COL = "n_samples"
COMPLETENESS_COL = "completeness"


@dataclass(frozen=True)
class PreparedAnalysis:
    """資料準備結果；``timeline`` 只用於品質診斷，不會寫成分析輸入。"""

    timeline: pd.DataFrame
    analysis: pd.DataFrame
    machines: list[str]
    variables: list[str]
    funnel: dict[str, int]
    missing_by_variable: dict[str, int]
    consistency: dict[str, dict[str, int | float | str]]


@dataclass(frozen=True)
class PlantFrame:
    """單一頻率下的資料；一列是某台機器在一個時間桶內的平均狀態。"""

    data: pd.DataFrame
    freq: str
    machines: list[str]
    variables: list[str]
    expected_per_bucket: int
    dropped_incomplete: int
    dropped_rows: pd.DataFrame
    funnel: dict[str, int] = field(default_factory=dict)

    @property
    def unique_index(self) -> pd.DataFrame:
        return self.data[~self.data.index.duplicated(keep="first")]


def discover_machines_from_columns(columns: pd.Index | list[str]) -> list[str]:
    """從 ``<machine>.elec_kw`` 欄位推導機台，不讀 raw 目錄。"""
    pattern = re.compile(r"^(?P<machine>[^.]+)\.elec_kw$")
    machines = sorted(
        match.group("machine")
        for column in columns
        if (match := pattern.match(str(column)))
    )
    if not machines:
        raise InvariantError("找不到任何 <machine>.elec_kw 欄位，無法推導機台")
    return machines


def structural_valid(series: pd.Series, sentinel_limit: float) -> pd.Series:
    """結構有效：有限數值且不是明顯型別溢位哨兵。"""
    values = series.to_numpy(dtype=float)
    return pd.Series(
        np.isfinite(values) & (np.abs(values) < sentinel_limit),
        index=series.index,
    )


def running_mask(raw: pd.DataFrame, machine: str, sentinel_limit: float) -> pd.Series:
    """唯一運轉規則是有效的 ``elec_kw > 0``。"""
    power = raw[f"{machine}.elec_kw"]
    return structural_valid(power, sentinel_limit) & power.gt(0)


def _source_column(raw: pd.DataFrame, machine: str, variable: str) -> str | None:
    per_machine = f"{machine}.{variable}"
    if per_machine in raw.columns:
        return per_machine
    return variable if variable in raw.columns else None


def _validate_aligned_input(raw: pd.DataFrame) -> None:
    if not isinstance(raw.index, pd.DatetimeIndex):
        raise InvariantError("對齊資料必須使用 DatetimeIndex")
    if not raw.index.is_monotonic_increasing or not raw.index.is_unique:
        raise InvariantError("對齊資料 timestamp 必須單調遞增且唯一")


def add_derived_features(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """依設定建立白名單衍生欄位，不執行任意字串公式。"""
    rules = cfg["preparation"].get("derived_features", {})
    if not rules:
        return raw

    machines = discover_machines_from_columns(raw.columns)
    derived = raw.copy()
    sentinel = float(cfg["preparation"]["sentinel_abs_limit"])
    for variable, rule in rules.items():
        operation = str(rule.get("operation", ""))
        if operation not in {"subtract", "divide", "divide_constant"}:
            raise InvariantError(
                f"衍生欄位 {variable} 使用未支援的運算：{operation!r}"
            )
        left = str(rule["left"])
        right = str(rule["right"]) if operation != "divide_constant" else None
        constant = (
            float(rule["constant"]) if operation == "divide_constant" else None
        )
        if constant is not None and (not np.isfinite(constant) or constant == 0):
            raise InvariantError(f"衍生欄位 {variable} 的固定分母必須是非零有限數值")
        for machine in machines:
            left_source = _source_column(derived, machine, left)
            right_source = (
                _source_column(derived, machine, right) if right is not None else None
            )
            if left_source is None or (right is not None and right_source is None):
                raise InvariantError(
                    f"衍生欄位 {machine}.{variable} 缺少來源：{left}"
                    + (f"、{right}" if right is not None else "")
                )
            left_values = pd.to_numeric(derived[left_source], errors="coerce")
            valid_sources = structural_valid(left_values, sentinel)
            if operation == "divide_constant":
                assert constant is not None
                values = left_values / constant
            else:
                assert right_source is not None
                right_values = pd.to_numeric(derived[right_source], errors="coerce")
                valid_sources &= structural_valid(right_values, sentinel)
                if operation == "subtract":
                    values = left_values - right_values
                else:
                    valid_sources &= right_values.ne(0)
                    values = left_values / right_values.where(right_values.ne(0))
            derived[f"{machine}.{variable}"] = values.where(valid_sources)
    return derived


def build_analysis_frame(
    raw: pd.DataFrame,
    variables: list[str],
    cfg: dict,
    rep: Report,
) -> PreparedAnalysis:
    """由寬表建立 ``machine + variables`` 的運轉資料。"""
    _validate_aligned_input(raw)
    raw = add_derived_features(raw, cfg)
    machines = discover_machines_from_columns(raw.columns)
    sentinel = float(cfg["preparation"]["sentinel_abs_limit"])

    missing_sources: list[str] = []
    for machine in machines:
        for variable in variables:
            if _source_column(raw, machine, variable) is None:
                missing_sources.append(f"{machine}.{variable}")
    if missing_sources:
        raise InvariantError(f"分析必要欄位缺失：{missing_sources}")

    running = {m: running_mask(raw, m, sentinel) for m in machines}
    n_running = sum(mask.astype(np.int8) for mask in running.values())
    simultaneous = n_running > 1
    if simultaneous.any():
        first = raw.index[simultaneous][0]
        raise InvariantError(
            f"偵測到 {int(simultaneous.sum())} 分鐘有多台同時運轉，首次於 {first}；"
            "現行廠級資料契約不允許任意選取或相加。"
        )

    timeline = pd.DataFrame(index=raw.index)
    timeline.index.name = "timestamp"
    timeline[MACHINE_COL] = pd.Series(pd.NA, index=raw.index, dtype="string")
    for machine, mask in running.items():
        timeline.loc[mask, MACHINE_COL] = machine

    funnel: dict[str, int] = {
        "aligned_rows": len(raw),
        "communication_gap_rows": int(raw.isna().all(axis=1).sum()),
        "simultaneous_running_rows": int(simultaneous.sum()),
    }
    for machine in machines:
        power = raw[f"{machine}.elec_kw"]
        valid = structural_valid(power, sentinel)
        funnel[f"running_{machine}"] = int(running[machine].sum())
        funnel[f"zero_{machine}"] = int((valid & power.eq(0)).sum())
        funnel[f"negative_{machine}"] = int((valid & power.lt(0)).sum())
        funnel[f"nonfinite_{machine}"] = int((~np.isfinite(power.to_numpy(float))).sum())
        funnel[f"sentinel_{machine}"] = int(
            (np.isfinite(power.to_numpy(float)) & power.abs().ge(sentinel)).sum()
        )

    structural_invalid_cells = 0
    for variable in variables:
        merged = pd.Series(np.nan, index=raw.index, dtype=float)
        for machine, mask in running.items():
            source = _source_column(raw, machine, variable)
            assert source is not None
            merged.loc[mask] = raw.loc[mask, source]
        valid = structural_valid(merged, sentinel)
        structural_invalid_cells += int((merged.notna() & ~valid).sum())
        timeline[variable] = merged.where(valid)

    analysis = timeline[timeline[MACHINE_COL].notna()].copy()
    analysis[MACHINE_COL] = analysis[MACHINE_COL].astype(str)
    analysis.index.name = "timestamp"
    funnel["no_machine_running_rows"] = int(timeline[MACHINE_COL].isna().sum())
    funnel["analysis_rows"] = len(analysis)
    funnel["structurally_invalid_cells"] = structural_invalid_cells

    if not analysis["elec_kw"].gt(0).all():
        rep.fail("analysis_1min 內出現 elec_kw <= 0 或缺值")
    if analysis.index.duplicated().any():
        rep.fail("analysis_1min timestamp 不唯一")
    rep.raise_if_failed("analysis frame")

    missing = {variable: int(analysis[variable].isna().sum()) for variable in variables}
    consistency: dict[str, dict[str, int | float | str]] = {}
    for name, rule in cfg["preparation"].get("consistency", {}).items():
        left, right = str(rule["left"]), str(rule["right"])
        checked = analysis[[left, right]].notna().all(axis=1)
        violated = checked & ~analysis[left].gt(analysis[right])
        n_checked = int(checked.sum())
        n_violated = int(violated.sum())
        consistency[name] = {
            "rule": f"{left} > {right}",
            "checked": n_checked,
            "violated": n_violated,
            "violation_rate": n_violated / n_checked if n_checked else 0.0,
        }

    rep.note(f"machines={machines}")
    rep.note(f"n_running max={int(n_running.max())}")
    return PreparedAnalysis(
        timeline=timeline,
        analysis=analysis,
        machines=machines,
        variables=list(variables),
        funnel=funnel,
        missing_by_variable=missing,
        consistency=consistency,
    )


def validate_analysis_frame(
    frame: pd.DataFrame,
    variables: list[str],
    cfg: dict,
) -> list[str]:
    """驗證磁碟上的分析資料契約，回傳資料中的機台清單。"""
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise InvariantError("analysis_1min 必須使用 DatetimeIndex")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise InvariantError("analysis_1min timestamp 必須單調遞增且唯一")
    required = [MACHINE_COL, *variables]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise InvariantError(f"analysis_1min 缺少欄位：{missing}")
    if frame[MACHINE_COL].isna().any():
        raise InvariantError("analysis_1min 不得包含 machine 缺值列")
    if not frame["elec_kw"].gt(0).all():
        raise InvariantError("analysis_1min 只能包含 elec_kw > 0 的運轉列")
    sentinel = float(cfg["preparation"]["sentinel_abs_limit"])
    values = frame[variables].to_numpy(float)
    finite = np.isfinite(values)
    if np.any(finite & (np.abs(values) >= sentinel)):
        raise InvariantError("analysis_1min 仍含型別溢位哨兵")
    return sorted(frame[MACHINE_COL].astype(str).unique().tolist())


def _base_interval(index: pd.DatetimeIndex) -> pd.Timedelta:
    differences = pd.Series(index).diff().dt.total_seconds().dropna()
    if differences.empty:
        raise InvariantError("資料不足，無法推導降頻所需的基礎間隔")
    return pd.to_timedelta(float(differences.mode().iloc[0]), unit="s")


def downsample(
    analysis: pd.DataFrame,
    freq: str,
    variables: list[str],
    machines: list[str],
    cfg: dict,
) -> PlantFrame:
    """依 ``(bucket, machine)`` 平均並以桶完整率作結構篩選。"""
    base = _base_interval(analysis.index)
    bucket_duration = pd.to_timedelta(duration_seconds(freq), unit="s")
    expected = max(int(bucket_duration / base), 1)
    work = analysis[[MACHINE_COL, *variables]].copy()
    work["_bucket"] = analysis.index.floor(freq)
    grouped = work.groupby(["_bucket", MACHINE_COL], observed=True)
    out = grouped[variables].mean()
    out[N_SAMPLES_COL] = grouped.size()
    out[COMPLETENESS_COL] = out[N_SAMPLES_COL] / expected
    out = out.reset_index().rename(columns={"_bucket": "bucket"})
    out = out.set_index("bucket").sort_index()

    minimum = float(cfg["resample"]["min_completeness"])
    keep = out[COMPLETENESS_COL] >= minimum
    return PlantFrame(
        data=out[keep].copy(),
        freq=freq,
        machines=list(machines),
        variables=list(variables),
        expected_per_bucket=expected,
        dropped_incomplete=int((~keep).sum()),
        dropped_rows=out[~keep].copy(),
    )


def diagnose_buckets(
    raw: pd.DataFrame,
    timeline: pd.DataFrame,
    frame: PlantFrame,
    freq: str,
    minimum: float,
) -> pd.DataFrame:
    """在準備階段用對齊寬表辨識不完整桶成因。"""
    bucket = raw.index.floor(freq)
    gap_minutes = raw.isna().all(axis=1).groupby(bucket).sum()
    off_minutes = timeline[MACHINE_COL].isna().groupby(bucket).sum() - gap_minutes
    machine_count = timeline.groupby(bucket)[MACHINE_COL].nunique()
    first_bucket, last_bucket = bucket[0], bucket[-1]

    all_buckets = pd.concat([frame.data, frame.dropped_rows]).sort_index()
    incomplete = all_buckets[all_buckets[COMPLETENESS_COL] < 1.0]
    rows: list[dict] = []
    for timestamp, row in incomplete.iterrows():
        causes: list[str] = []
        if machine_count.get(timestamp, 0) > 1:
            causes.append("machine_switch")
        if gap_minutes.get(timestamp, 0) > 0:
            causes.append("communication_gap")
        if off_minutes.get(timestamp, 0) > 0:
            causes.append("plant_off")
        if timestamp in (first_bucket, last_bucket):
            causes.append("record_boundary")
        rows.append(
            {
                "bucket": timestamp,
                "machine": row[MACHINE_COL],
                "n_samples": int(row[N_SAMPLES_COL]),
                "expected": frame.expected_per_bucket,
                "completeness": float(row[COMPLETENESS_COL]),
                "kept": bool(row[COMPLETENESS_COL] >= minimum),
                "cause": "+".join(causes) if causes else "unknown",
            }
        )
    return pd.DataFrame(rows)
