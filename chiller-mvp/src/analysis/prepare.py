"""P4 §4 資料準備:結構篩選、廠級合併、降頻。

輸入只有 `raw_1min.parquet`。**不讀 P3 的清洗版,也不讀旗標層。**

不讀清洗版(陷阱 #3):清洗版做了內插,而補值是「用鄰居猜」——相關性量測的正是
變數之間的共變關係,用合成值填進去會人為提高相關係數。

不讀旗標層:所需資訊全部可由 raw 直接推導,而且比旗標更可靠——
  * 真實中斷    `raw.isna().all(axis=1)`,與旗標層的 gap.all_columns 逐筆一致(75 筆)
  * 機台切換    `groupby(bucket).machine.nunique() > 1`
  * 資料邊界    bucket 為首 / 末
  旗標層的 `is_run` 反而不能用:它算在 P3 補值**之後**的值上,
  與 `elec_kw > 0` 差 9 筆(CH4),差異來自補值政策而非門檻,拿來當「免門檻」的
  證據會把兩件事混在一起。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..preprocess.common import InvariantError, Report

MACHINE_COL = "machine"
N_SAMPLES_COL = "n_samples"
COMPLETENESS_COL = "completeness"


@dataclass(frozen=True)
class PlantFrame:
    """單一頻率下的廠級資料。一列 = 某台機在某個時間桶內的平均狀態。"""

    data: pd.DataFrame          # 索引 bucket;含 machine / n_samples / completeness
    freq: str
    machines: list[str]
    variables: list[str]
    expected_per_bucket: int
    dropped_incomplete: int
    dropped_rows: pd.DataFrame          # 被 completeness 濾掉的桶,供診斷用
    funnel: dict[str, int] = field(default_factory=dict)

    @property
    def unique_index(self) -> pd.DataFrame:
        """時序方法(落後相關、autocorr、bootstrap)專用的唯一索引版本。

        拆桶後跨機台切換的桶會有兩列共用同一個時間戳,`shift()` 在重複索引上
        語意不明(陷阱 #16)。
        """
        return self.data[~self.data.index.duplicated(keep="first")]


# ---------------------------------------------------------------------------
# §4.2 結構篩選 —— 只排除結構性無效值,不做任何範圍判斷
# ---------------------------------------------------------------------------


def structural_valid(s: pd.Series, sentinel_limit: float) -> pd.Series:
    """僅排除結構性無效值:值不存在(NaN/inf)、或型別錯誤(int64 溢位哨兵值)。

    這不是門檻——「太大或太小」是主觀判斷,「不是一個數」不是。
    """
    v = s.to_numpy(dtype=float)
    return pd.Series(np.isfinite(v) & (np.abs(v) < sentinel_limit), index=s.index)


def running_mask(raw: pd.DataFrame, machine: str) -> pd.Series:
    """停機判定:elec_kw > 0。

    不需要推導門檻:實測 0 與最小運轉值之間沒有任何一筆資料
    (非零最小值 CH4 21.1 / CH5 42.9),`> 0` 與推導門檻的篩選結果差 0 筆。

    ⚠️ 停機列必須整台排除(陷阱 #2)。「其他欄位會歸零」的假設是錯的:
    只有電功率與冷凍能力會歸零,溫度與壓力在停機期間仍持續讀值——
    那是管內滯留水溫與冷媒均壓值,不是系統運轉值。不濾掉會嚴重污染整個矩陣。
    """
    return raw[f"{machine}.elec_kw"] > 0


def _source_column(raw: pd.DataFrame, machine: str, variable: str) -> str | None:
    """分機點位用 `<machine>.<var>`,全場點位(oa_t)直接用欄名。"""
    per_machine = f"{machine}.{variable}"
    if per_machine in raw.columns:
        return per_machine
    return variable if variable in raw.columns else None


# ---------------------------------------------------------------------------
# §4.3 廠級合併
# ---------------------------------------------------------------------------


def build_plant_series(
    raw: pd.DataFrame,
    machines: list[str],
    variables: list[str],
    cfg: dict,
    rep: Report,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """兩台從不同時運轉,取「當時在跑的那台」壓成一組欄位。

    回傳的 DataFrame 保留完整長度,停機列的 machine 為 NaN(供桶診斷用),
    真正的分析在 downsample() 時由 groupby 自動排除。
    """
    sentinel = float(cfg["filter"]["sentinel_limit"])
    running = {m: running_mask(raw, m) for m in machines}
    n_running = sum(r.astype(int) for r in running.values())

    # ⚠️ 必須 assert(陷阱 #4 的近親):若運轉策略改變成兩台並聯,
    # 下面的 mask 疊加只會留下最後一台,第二台的功率憑空消失,
    # 而數值看起來完全合理 —— 最難察覺的錯誤類型。
    if int(n_running.max()) > 1:
        bad = n_running > 1
        raise InvariantError(
            f"偵測到 {int(bad.sum())} 分鐘有多台同時運轉,"
            f"首次於 {raw.index[bad][0]}。"
            f"廠級合併假設同時最多一台,此結果不可信,請改用加權合併邏輯。"
        )

    plant = pd.DataFrame(index=raw.index)
    plant[MACHINE_COL] = pd.Series(pd.NA, index=raw.index, dtype="object")
    for m in machines:
        plant.loc[running[m], MACHINE_COL] = m

    funnel: dict[str, int] = {"raw_rows": len(raw)}
    n_all_nan = int(raw.isna().all(axis=1).sum())
    funnel["real_gap_rows"] = n_all_nan
    for m in machines:
        funnel[f"running_{m}"] = int(running[m].sum())
        funnel[f"off_{m}"] = int((raw[f"{m}.elec_kw"] == 0).sum())
        funnel[f"nan_{m}"] = int(raw[f"{m}.elec_kw"].isna().sum())
    funnel["no_machine_running"] = int(plant[MACHINE_COL].isna().sum())
    funnel["merged_usable_rows"] = int(plant[MACHINE_COL].notna().sum())

    invalid_cells = 0
    for v in variables:
        col = pd.Series(np.nan, index=raw.index, dtype=float)
        for m in machines:
            src = _source_column(raw, m, v)
            if src is None:
                continue
            col = col.mask(running[m], raw[src])
        ok = structural_valid(col, sentinel)
        invalid_cells += int((col.notna() & ~ok).sum())
        plant[v] = col.where(ok)
    funnel["structurally_invalid_cells"] = invalid_cells

    # §11 不變量:守恆與輪流運轉
    for m in machines:
        total = funnel[f"running_{m}"] + funnel[f"off_{m}"] + funnel[f"nan_{m}"]
        if total != len(raw):
            rep.fail(f"{m} 筆數不守恆:{total:,} != {len(raw):,}")
    if funnel["merged_usable_rows"] > len(raw):
        rep.fail("合併後筆數超過原始總筆數")
    rep.note(f"n_running max = {int(n_running.max())}")
    return plant, funnel


# ---------------------------------------------------------------------------
# §4.4 降頻:單位為 (時間桶, 機台)
# ---------------------------------------------------------------------------


def _base_interval(index: pd.DatetimeIndex) -> pd.Timedelta:
    return pd.Timedelta(seconds=float(pd.Series(index).diff().dt.total_seconds().mode().iloc[0]))


def downsample(plant: pd.DataFrame, freq: str, variables: list[str],
               machines: list[str], cfg: dict) -> PlantFrame:
    """groupby(['bucket','machine']).mean(),附 n_samples / completeness。

    ⚠️ 單位必須是 (bucket, machine) 而非只有 bucket(陷阱 #4)。
    跨越機台切換的桶若直接對整桶取平均,會把兩台不同機器的值混在一起,
    產生「不存在的運轉狀態」——例如 elec_kw 71.6(CH4 103.4 與 CH5 42.9 的平均)、
    h_p 7.73(兩個不同感測器的平均)。用 groupby 自動拆成兩筆,
    每筆都是單一機台的真實狀態,不需要任何特殊處理分支。
    """
    base = _base_interval(plant.index)
    expected = max(int(pd.Timedelta(freq) / base), 1)
    bucket = plant.index.floor(freq)

    grp = plant.groupby([bucket, plant[MACHINE_COL]], observed=True)
    out = grp[variables].mean()
    out[N_SAMPLES_COL] = grp.size()
    out[COMPLETENESS_COL] = out[N_SAMPLES_COL] / expected

    out = out.reset_index()
    out = out.rename(columns={out.columns[0]: "bucket"})
    out = out.set_index("bucket").sort_index()

    # completeness 低於門檻的桶代表性不足。兩欄都保留在輸出中,不只用來過濾——
    # 後續檢查異常結果時可回頭看是不是桶的問題,換批資料時不完整桶暴增即代表通訊劣化。
    min_c = float(cfg["filter"]["min_completeness"])
    keep = out[COMPLETENESS_COL] >= min_c
    dropped = int((~keep).sum())
    return PlantFrame(
        data=out[keep], freq=freq, machines=machines, variables=variables,
        expected_per_bucket=expected, dropped_incomplete=dropped,
        dropped_rows=out[~keep],
    )


def diagnose_buckets(raw: pd.DataFrame, plant: pd.DataFrame, pf: PlantFrame,
                     freq: str, min_completeness: float) -> pd.DataFrame:
    """列出不完整桶並判定成因。四種成因全部由 raw 直接推導,不需要旗標層。

    診斷對象含「已被 completeness 濾掉」的桶 —— 那些正是最值得看的
    (機台切換桶被拆成兩列,少的那一列往往低於門檻而消失在 pf.data 裡)。
    """
    bucket = plant.index.floor(freq)
    is_gap = raw.isna().all(axis=1)
    gap_min = is_gap.groupby(bucket).sum()
    # plant_off 必須排除通訊中斷:中斷列的 machine 也是 NaN,兩者都標會變成無資訊的重複標籤
    off_min = (plant[MACHINE_COL].isna() & ~is_gap).groupby(bucket).sum()
    n_machine = plant.groupby(bucket)[MACHINE_COL].nunique()
    first_b, last_b = bucket[0], bucket[-1]

    allb = pd.concat([pf.data, pf.dropped_rows]).sort_index()
    inc = allb[allb[COMPLETENESS_COL] < 1.0]
    rows = []
    for ts, r in inc.iterrows():
        causes = []
        if n_machine.get(ts, 0) > 1:
            causes.append("machine_switch")
        if gap_min.get(ts, 0) > 0:
            causes.append("comm_gap")
        if ts in (first_b, last_b):
            causes.append("record_boundary")
        if off_min.get(ts, 0) > 0:
            causes.append("plant_off")
        rows.append({
            "bucket": ts, "machine": r[MACHINE_COL],
            "n_samples": int(r[N_SAMPLES_COL]),
            "expected": pf.expected_per_bucket,
            "completeness": float(r[COMPLETENESS_COL]),
            "kept": bool(r[COMPLETENESS_COL] >= float(min_completeness)),
            "cause": "+".join(causes) if causes else "unknown",
        })
    return pd.DataFrame(rows)
