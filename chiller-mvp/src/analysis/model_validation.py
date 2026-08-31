"""可解釋多元 OLS 與 XGBoost 的時間外驗證流程。

本模組只讀取目前篩選、降頻後的 ``analysis_1min.parquet`` 資料，不做額外
清洗，也不使用 Tagname threshold 篩除樣本。每台機台各自建立模型，兩種模型
共用相同 complete-case 資料與依時間排序的 train/validation/test 切分。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score

from src.preprocess.common import duration_seconds

from .collinear import collinearity_diagnostics
from .prepare import MACHINE_COL


@dataclass(frozen=True)
class MachineModelBundle:
    """固定一台機台的兩種模型及情境預測所需資訊。"""

    machine: str
    target: str
    load_control: str
    features: tuple[str, ...]
    intercept: float
    coefficients: dict[str, float]
    xgb_model: Any
    reference: pd.DataFrame


@dataclass(frozen=True)
class ModelValidationResult:
    """Dashboard 使用的模型、長表與診斷結果。"""

    coefficients: pd.DataFrame
    formulas: pd.DataFrame
    metrics: pd.DataFrame
    comparisons: pd.DataFrame
    predictions: pd.DataFrame
    importance: pd.DataFrame
    splits: pd.DataFrame
    bundles: dict[str, MachineModelBundle]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ScenarioResult:
    """固定製冷量情境的輸入、預測與歷史支持範圍。"""

    predictions: pd.DataFrame
    inputs: pd.DataFrame
    support: pd.DataFrame
    warnings: tuple[str, ...]


def _ordered_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _settings(cfg: dict) -> dict:
    if "model_validation" not in cfg:
        raise ValueError("analysis.yaml 缺少 model_validation 設定")
    return cfg["model_validation"]


def selectable_predictors(cfg: dict, target: str) -> list[str]:
    """回傳目標可選的 X；載入控制量與洩漏欄位不出現在選單。"""
    settings = _settings(cfg)
    targets = list(settings["targets"])
    if target not in targets:
        raise ValueError(f"不支援的模型目標：{target}")
    load_control = str(settings["load_control"])
    excluded = {
        target,
        load_control,
        *settings.get("leakage_exclusions", {}).get(target, []),
    }
    return [
        variable
        for variable in cfg["variables"]["primary"]
        if variable not in excluded
    ]


def default_predictors(cfg: dict, target: str) -> list[str]:
    allowed = set(selectable_predictors(cfg, target))
    return [
        variable
        for variable in _settings(cfg).get("default_predictors", [])
        if variable in allowed
    ]


def validate_model_selection(
    frame: pd.DataFrame,
    target: str,
    predictors: list[str],
    cfg: dict,
) -> None:
    """拒絕資料洩漏、欄位衝突與確定性的線性恆等式。"""
    settings = _settings(cfg)
    if target not in settings["targets"]:
        raise ValueError(f"不支援的模型目標：{target}")
    if not predictors:
        raise ValueError("至少需要一個解釋變數")
    if len(predictors) != len(set(predictors)):
        raise ValueError("解釋變數不可重複")

    load_control = str(settings["load_control"])
    if target == load_control:
        raise ValueError("目標不可與固定製冷量控制欄相同")
    if load_control in predictors:
        raise ValueError(f"{load_control} 已固定作為負載控制，不可重複選入 X")

    allowed = set(selectable_predictors(cfg, target))
    disallowed = [variable for variable in predictors if variable not in allowed]
    if disallowed:
        leakage = set(settings.get("leakage_exclusions", {}).get(target, []))
        leaked = sorted(set(disallowed) & leakage)
        if leaked:
            raise ValueError(f"目標 {target} 的資料洩漏欄位不可作為 X：{leaked}")
        raise ValueError(f"目標 {target} 不允許使用的 X：{disallowed}")

    required = [MACHINE_COL, target, load_control, *predictors]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"模型資料缺少欄位：{missing}")

    selected = {target, load_control, *predictors}
    for name, rule in settings.get("exact_identity_groups", {}).items():
        variables = set(rule["variables"])
        maximum = int(rule["max_selected"])
        overlap = sorted(selected & variables)
        if len(overlap) > maximum:
            raise ValueError(
                f"{name} 是確定性恆等式，同一模型最多選 {maximum} 個；"
                f"目前選到 {overlap}"
            )


def _selection_warnings(target: str, predictors: list[str], cfg: dict) -> list[str]:
    warnings = [
        "多元 OLS 與 XGBoost 都是觀察資料模型；時間外表現較好仍不代表因果。"
    ]
    if target == "cop":
        warnings.append(
            "COP 是 BMS 原始點位且來源公式未知；已排除 elec_kw 與 load_ratio，"
            "但 thermal_kw 仍只可解讀為負載控制。"
        )
    possible = set(cfg["target_analysis"].get("possible_thermal_measurements", []))
    selected_possible = sorted(possible & set(predictors))
    if selected_possible:
        warnings.append(
            "thermal_kw 來源公式未知；"
            f"{selected_possible} 可能參與其量測或計算，係數需保守解讀。"
        )
    return warnings


def _complete_source(
    frame: pd.DataFrame,
    target: str,
    predictors: list[str],
    load_control: str,
) -> pd.DataFrame:
    columns = _ordered_unique([MACHINE_COL, target, load_control, *predictors])
    source = frame[columns].replace([np.inf, -np.inf], np.nan)
    source = source.dropna(subset=[target, load_control, *predictors])
    return source.sort_index(kind="stable")


def _split_group(
    work: pd.DataFrame,
    cfg: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    settings = _settings(cfg)
    train_fraction = float(settings["train_fraction"])
    validation_fraction = float(settings["validation_fraction"])
    test_fraction = float(settings["test_fraction"])
    if not np.isclose(train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError("train/validation/test 比例總和必須等於 1")

    ordered_times = pd.DatetimeIndex(work.index.unique()).sort_values()
    train_stop = int(np.floor(len(ordered_times) * train_fraction))
    validation_stop = int(
        np.floor(len(ordered_times) * (train_fraction + validation_fraction))
    )
    if train_stop < 1 or validation_stop <= train_stop or validation_stop >= len(
        ordered_times
    ):
        raise ValueError("時間點不足，無法切成 train/validation/test")

    validation_start = ordered_times[train_stop]
    test_start = ordered_times[validation_stop]
    train = work.loc[work.index < validation_start]
    validation = work.loc[
        (work.index >= validation_start) & (work.index < test_start)
    ]
    test = work.loc[work.index >= test_start]
    minimum = int(settings["minimum_rows_per_split"])
    counts = {"train": len(train), "validation": len(validation), "test": len(test)}
    if any(count < minimum for count in counts.values()):
        raise ValueError(
            f"各時間切分至少需要 {minimum} 列；目前為 {counts}"
        )
    return train, validation, test


def _rolling_segments(
    work: pd.DataFrame,
    cfg: dict,
) -> list[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """依日曆窗切出多個依時間排列的測試段，每段各自訓練。

    測試段之前保留一段驗證期供 XGBoost early stopping；訓練期預設用測試期
    之前的全部資料。資料不足的段直接跳過而不中止，機台輪替造成的停機期
    因此不會讓整台機台失去驗證。
    """
    settings = _settings(cfg)
    rolling = settings["rolling"]
    segment = pd.to_timedelta(int(rolling["segment_days"]), unit="D")
    validation_span = pd.to_timedelta(int(rolling["validation_days"]), unit="D")
    minimum_train = int(rolling["minimum_train_rows"])
    minimum_test = int(rolling["minimum_test_rows"])
    window = rolling["training_window"]

    ordered = work.sort_index(kind="stable")
    start = ordered.index.min()
    end = ordered.index.max() + pd.to_timedelta(1, unit="s")
    count = int(rolling["n_segments"])

    segments: list[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = []
    for position in range(count):
        test_start = end - segment * (count - position)
        test_stop = test_start + segment
        validation_start = test_start - validation_span
        if validation_start <= start:
            continue
        train_stop = validation_start
        if str(window) == "cumulative":
            train_start = start
        else:
            train_start = train_stop - pd.to_timedelta(int(window), unit="D")
        train = ordered.loc[(ordered.index >= train_start) & (ordered.index < train_stop)]
        validation = ordered.loc[
            (ordered.index >= validation_start) & (ordered.index < test_start)
        ]
        test = ordered.loc[(ordered.index >= test_start) & (ordered.index < test_stop)]
        if len(train) < minimum_train or len(test) < minimum_test or validation.empty:
            continue
        segments.append((f"S{position + 1}", train, validation, test))
    return segments


def chronological_segments(
    work: pd.DataFrame,
    cfg: dict,
) -> tuple[list[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame]], str]:
    """回傳切分結果與實際採用的模式；滾動段數不足時退回單次切分。"""
    settings = _settings(cfg)
    mode = str(settings.get("validation_mode", "single"))
    if mode == "rolling":
        segments = _rolling_segments(work, cfg)
        minimum = int(settings["rolling"]["minimum_segments"])
        if len(segments) >= minimum:
            return segments, "rolling"
    train, validation, test = _split_group(work, cfg)
    return [("single", train, validation, test)], "single"


def _extrapolation_share(train_x: pd.DataFrame, test_x: pd.DataFrame) -> float:
    """測試列中至少有一個特徵落在訓練範圍之外的比例。

    樹模型無法外插，這個比例過高時 MLR 與 XGBoost 的測試指標不可直接比較。
    """
    if test_x.empty or train_x.empty:
        return np.nan
    low = train_x.min()
    high = train_x.max()
    outside = (test_x < low).any(axis=1) | (test_x > high).any(axis=1)
    return float(outside.mean())


def _hac_maxlags(frequency: str, hours: float, n_rows: int) -> int:
    if hours <= 0:
        raise ValueError("HAC 時間窗必須大於 0")
    requested = max(
        int(round(hours * 3600.0 / duration_seconds(frequency))),
        1,
    )
    return min(requested, max(n_rows - 1, 0))


def _metric_row(
    machine: str,
    segment: str,
    model: str,
    split: str,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict[str, object]:
    residual = actual - predicted
    return {
        "machine": machine,
        "segment": segment,
        "model": model,
        "split": split,
        "n": len(actual),
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r_squared": float(r2_score(actual, predicted))
        if len(actual) >= 2 and np.std(actual) > 0
        else np.nan,
    }


def _display_label(cfg: dict, variable: str) -> str:
    return str(
        cfg.get("variables", {})
        .get("metadata", {})
        .get(variable, {})
        .get("label", variable)
    )


def _formula(
    target: str,
    intercept: float,
    coefficients: dict[str, float],
    cfg: dict,
) -> str:
    expression = f"{_display_label(cfg, target)} = {intercept:.6g}"
    for variable, coefficient in coefficients.items():
        sign = "+" if coefficient >= 0 else "−"
        expression += (
            f" {sign} {abs(coefficient):.6g} × {_display_label(cfg, variable)}"
        )
    return expression


def _comparison_rows(
    metrics: pd.DataFrame,
    splits: pd.DataFrame,
    cfg: dict,
) -> pd.DataFrame:
    """跨所有測試段彙總 MLR 與 XGBoost 的比較。

    外插比例過高的段，樹模型必然吃虧，因此判讀先看這個比例再看指標。
    """
    warn_share = float(_settings(cfg).get("extrapolation_warn_share", 0.20))
    outside = (
        splits.set_index(["machine", "segment"])["extrapolation_share"]
        if not splits.empty and "extrapolation_share" in splits.columns
        else pd.Series(dtype=float)
    )
    rows: list[dict[str, object]] = []
    test = metrics[metrics["split"].eq("test")]
    for machine, group in test.groupby("machine", sort=True):
        wide = group.pivot_table(
            index="segment", columns="model", values=["rmse", "r_squared"]
        )
        if ("rmse", "MLR") not in wide.columns or ("rmse", "XGBoost") not in wide.columns:
            continue
        mlr_rmse = wide[("rmse", "MLR")]
        xgb_rmse = wide[("rmse", "XGBoost")]
        improvement = (mlr_rmse - xgb_rmse).divide(mlr_rmse.where(mlr_rmse > 0))
        shares = pd.Series(
            [
                float(outside.get((str(machine), segment), np.nan))
                for segment in wide.index
            ],
            index=wide.index,
        )
        comparable = shares <= warn_share
        mean_improvement = float(improvement.mean())
        mlr_r2 = wide[("r_squared", "MLR")]
        xgb_r2 = wide[("r_squared", "XGBoost")]

        if comparable.sum() == 0:
            interpretation = (
                f"每一段都有超過 {warn_share:.0%} 的測試樣本落在訓練範圍外，"
                "兩種模型的比較不成立"
            )
        else:
            usable = improvement[comparable]
            usable_mean = float(usable.mean())
            if np.isfinite(mlr_r2.max()) and max(float(mlr_r2.max()), float(xgb_r2.max())) < 0:
                interpretation = "兩種模型在所有段皆無法通過時間外驗證"
            elif usable_mean >= 0.05:
                interpretation = "XGBoost 明顯較好，線性模型存在非線性缺口"
            elif usable_mean <= -0.05:
                interpretation = "MLR 較好；XGBoost 沒有帶來時間外改善"
            else:
                interpretation = "兩者接近，優先使用較容易說明的 MLR"
        rows.append(
            {
                "machine": str(machine),
                "n_segments": int(len(wide)),
                "n_comparable_segments": int(comparable.sum()),
                "mean_extrapolation_share": float(shares.mean()),
                "mlr_test_rmse": float(mlr_rmse.mean()),
                "xgb_test_rmse": float(xgb_rmse.mean()),
                "xgb_rmse_improvement": mean_improvement,
                "xgb_better_segments": int((improvement > 0).sum()),
                "mlr_test_r_squared": float(mlr_r2.mean()),
                "xgb_test_r_squared": float(xgb_r2.mean()),
                "mlr_positive_r_squared_segments": int((mlr_r2 > 0).sum()),
                "interpretation": interpretation,
            }
        )
    return pd.DataFrame(rows)


def _fit_xgboost(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    validation_x: pd.DataFrame,
    validation_y: pd.Series,
    cfg: dict,
) -> Any:
    try:
        from xgboost import XGBRegressor
    except ImportError as error:  # pragma: no cover - dependency contract
        raise RuntimeError("缺少 xgboost，請先執行 uv sync") from error

    params = dict(_settings(cfg)["xgboost"])
    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        **params,
    )
    model.fit(
        train_x,
        train_y,
        eval_set=[(validation_x, validation_y)],
        verbose=False,
    )
    return model


def _importance_rows(
    machine: str,
    model: Any,
    test_x: pd.DataFrame,
    test_y: pd.Series,
    cfg: dict,
) -> list[dict[str, object]]:
    settings = _settings(cfg)
    maximum = int(settings["permutation_max_rows"])
    if len(test_x) > maximum:
        positions = np.linspace(0, len(test_x) - 1, maximum, dtype=int)
        sample_x = test_x.iloc[positions]
        sample_y = test_y.iloc[positions]
    else:
        sample_x, sample_y = test_x, test_y
    result = permutation_importance(
        model,
        sample_x,
        sample_y,
        scoring="neg_root_mean_squared_error",
        n_repeats=int(settings["permutation_repeats"]),
        random_state=int(settings["random_state"]),
        n_jobs=1,
    )
    positive_total = float(np.clip(result.importances_mean, 0, None).sum())
    return [
        {
            "machine": machine,
            "feature": feature,
            "importance_mean": float(result.importances_mean[position]),
            "importance_std": float(result.importances_std[position]),
            "positive_share": float(
                max(result.importances_mean[position], 0.0) / positive_total
            )
            if positive_total > 0
            else np.nan,
            "n_test_sample": len(sample_x),
        }
        for position, feature in enumerate(test_x.columns)
    ]


def fit_model_validation(
    frame: pd.DataFrame,
    target: str,
    predictors: list[str],
    frequency: str,
    hac_hours: int | float,
    cfg: dict,
) -> ModelValidationResult:
    """以相同資料列與時間切分比較多元 OLS 與 XGBoost。"""
    predictors = _ordered_unique(list(predictors))
    validate_model_selection(frame, target, predictors, cfg)
    settings = _settings(cfg)
    load_control = str(settings["load_control"])
    features = _ordered_unique([load_control, *predictors])
    source = _complete_source(frame, target, predictors, load_control)
    warnings = _selection_warnings(target, predictors, cfg)

    coefficient_rows: list[dict[str, object]] = []
    formula_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    importance_rows: list[dict[str, object]] = []
    split_rows: list[dict[str, object]] = []
    bundles: dict[str, MachineModelBundle] = {}

    requested_mode = str(settings.get("validation_mode", "single"))
    original_counts = frame.groupby(MACHINE_COL, observed=True).size().to_dict()
    for machine, machine_source in source.groupby(
        MACHINE_COL, observed=True, sort=True
    ):
        machine_name = str(machine)
        try:
            machine_segments, applied_mode = chronological_segments(machine_source, cfg)
        except ValueError as error:
            warnings.append(f"{machine_name}: {error}")
            continue
        if applied_mode != requested_mode:
            warnings.append(
                f"{machine_name}: 期間不足以切出足夠的滾動段，已退回單次切分"
            )
        elif applied_mode == "rolling":
            requested_segments = int(settings["rolling"]["n_segments"])
            missing = requested_segments - len(machine_segments)
            if missing > 0:
                # 兩台機台輪替運轉時，停機那幾段本來就沒有資料；標明段數，
                # 避免「8 段變 5 段」被誤讀成資料遺失。
                warnings.append(
                    f"{machine_name}: {requested_segments} 段中有 {missing} 段"
                    "資料不足（多為機台停機期），實際驗證 "
                    f"{len(machine_segments)} 段"
                )

        for position, (segment_label, train, validation, test) in enumerate(
            machine_segments
        ):
            is_last = position == len(machine_segments) - 1
            train_x = train[features].astype(float)
            validation_x = validation[features].astype(float)
            test_x = test[features].astype(float)
            train_y = train[target].astype(float)
            validation_y = validation[target].astype(float)
            test_y = test[target].astype(float)
            if train_y.nunique() < 2:
                warnings.append(f"{machine_name}: 訓練期目標沒有變異，未建立模型")
                continue
            constant_features = [name for name in features if train_x[name].nunique() < 2]
            if constant_features:
                warnings.append(
                    f"{machine_name}: 訓練期特徵沒有變異 {constant_features}，未建立模型"
                )
                continue

            maxlags = _hac_maxlags(frequency, float(hac_hours), len(train))
            train_design = sm.add_constant(train_x, has_constant="add")
            linear_fit = sm.OLS(train_y, train_design).fit(
                cov_type="HAC",
                cov_kwds={"maxlags": maxlags, "use_correction": True},
            )
            intervals = linear_fit.conf_int(
                alpha=1.0 - float(settings["confidence"])
            )
            collinearity = collinearity_diagnostics(train_x, features, cfg)
            vif = collinearity.table.set_index("variable")
            if collinearity.rank < len(features):
                warnings.append(
                    f"{machine_name}: 設計矩陣 rank {collinearity.rank}/{len(features)}，"
                    "係數不可唯一辨識"
                )
            high_vif = vif[vif["display_high"]].index.tolist()
            if high_vif:
                warnings.append(
                    f"{machine_name}: 高 VIF {high_vif}；模型保留結果但不作單一係數結論"
                )

            target_scale = float(train_y.std(ddof=0))
            raw_coefficients = {
                feature: float(linear_fit.params[feature]) for feature in features
            }
            reported_features = features if is_last else []
            for feature in reported_features:
                feature_scale = float(train_x[feature].std(ddof=0))
                scale_ratio = feature_scale / target_scale if target_scale > 0 else np.nan
                lower, upper = intervals.loc[feature]
                coefficient_rows.append(
                    {
                        "machine": machine_name,
                        "target": target,
                        "feature": feature,
                        "role": "load_control" if feature == load_control else "predictor",
                        "raw_coefficient": float(linear_fit.params[feature]),
                        "standardized_coefficient": float(
                            linear_fit.params[feature] * scale_ratio
                        ),
                        "hac_standard_error": float(linear_fit.bse[feature]),
                        "hac_ci_low": float(lower),
                        "hac_ci_high": float(upper),
                        "standardized_ci_low": float(lower * scale_ratio),
                        "standardized_ci_high": float(upper * scale_ratio),
                        "hac_pvalue": float(linear_fit.pvalues[feature]),
                        "ci_crosses_zero": bool(lower <= 0 <= upper),
                        "vif": float(vif.loc[feature, "vif"]),
                        "vif_high": bool(vif.loc[feature, "display_high"]),
                        "n_train": len(train),
                        "hac_maxlags": maxlags,
                    }
                )

            intercept = float(linear_fit.params["const"])
            if is_last:
                formula_rows.append(
                    {
                        "machine": machine_name,
                        "target": target,
                        "formula": _formula(
                            target, intercept, raw_coefficients, cfg
                        ),
                        "n_train": len(train),
                        "r_squared_train": float(linear_fit.rsquared),
                        "adjusted_r_squared_train": float(linear_fit.rsquared_adj),
                        "condition_number": float(collinearity.condition_number),
                        "rank": int(collinearity.rank),
                        "feature_count": len(features),
                    }
                )

            xgb_model = _fit_xgboost(
                train_x, train_y, validation_x, validation_y, cfg
            )
            for split_name, split_frame, split_x, split_y in (
                ("validation", validation, validation_x, validation_y),
                ("test", test, test_x, test_y),
            ):
                linear_design = sm.add_constant(split_x, has_constant="add")
                linear_prediction = np.asarray(linear_fit.predict(linear_design), dtype=float)
                xgb_prediction = np.asarray(xgb_model.predict(split_x), dtype=float)
                actual = split_y.to_numpy(float)
                metric_rows.append(
                    _metric_row(
                        machine_name,
                        segment_label,
                        "MLR",
                        split_name,
                        actual,
                        linear_prediction,
                    )
                )
                metric_rows.append(
                    _metric_row(
                        machine_name,
                        segment_label,
                        "XGBoost",
                        split_name,
                        actual,
                        xgb_prediction,
                    )
                )
                prediction_frames.append(
                    pd.DataFrame(
                        {
                            "timestamp": split_frame.index,
                            MACHINE_COL: machine_name,
                            "segment": segment_label,
                            "split": split_name,
                            "actual": actual,
                            "mlr_prediction": linear_prediction,
                            "xgb_prediction": xgb_prediction,
                        }
                    )
                )

            for row in _importance_rows(
                machine_name, xgb_model, test_x, test_y, cfg
            ):
                row["segment"] = segment_label
                importance_rows.append(row)
            split_rows.append(
                {
                    "machine": machine_name,
                    "segment": segment_label,
                    "extrapolation_share": _extrapolation_share(train_x, test_x),
                    "source_rows": int(original_counts.get(machine, len(machine_source))),
                    "complete_rows": len(machine_source),
                    "dropped_missing": int(
                        original_counts.get(machine, len(machine_source)) - len(machine_source)
                    ),
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "test_rows": len(test),
                    "train_start": train.index.min(),
                    "train_end": train.index.max(),
                    "validation_start": validation.index.min(),
                    "validation_end": validation.index.max(),
                    "test_start": test.index.min(),
                    "test_end": test.index.max(),
                    "xgb_best_iteration": int(getattr(xgb_model, "best_iteration", -1)),
                }
            )
            if not is_last:
                continue
            bundles[machine_name] = MachineModelBundle(
                machine=machine_name,
                target=target,
                load_control=load_control,
                features=tuple(features),
                intercept=intercept,
                coefficients=raw_coefficients,
                xgb_model=xgb_model,
                reference=machine_source[[target, *features]].copy(),
            )

    if not bundles:
        detail = "；".join(warnings[-3:]) if warnings else "沒有可用機台"
        raise ValueError(f"沒有成功建立任何模型：{detail}")

    metrics = pd.DataFrame(metric_rows).sort_values(
        ["machine", "segment", "split", "model"], kind="stable"
    ).reset_index(drop=True)
    splits = pd.DataFrame(split_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    coefficients = pd.DataFrame(coefficient_rows).sort_values(
        ["machine", "role", "standardized_coefficient"],
        ascending=[True, True, False],
        kind="stable",
    ).reset_index(drop=True)
    importance = pd.DataFrame(importance_rows).sort_values(
        ["machine", "segment", "importance_mean"],
        ascending=[True, True, False],
        kind="stable",
    ).reset_index(drop=True)
    return ModelValidationResult(
        coefficients=coefficients,
        formulas=pd.DataFrame(formula_rows),
        metrics=metrics,
        comparisons=_comparison_rows(metrics, splits, cfg),
        predictions=predictions,
        importance=importance,
        splits=splits,
        bundles=bundles,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def _load_support(
    reference: pd.DataFrame,
    load_control: str,
    fixed_load: float,
    method: str,
    relative_band: float,
) -> tuple[pd.DataFrame, float, float]:
    loads = reference[load_control].astype(float)
    if method == "relative_band":
        width = abs(fixed_load) * relative_band
        if width == 0:
            width = max(float(loads.std(ddof=0)) * relative_band, 1e-9)
        lower, upper = fixed_load - width, fixed_load + width
        return reference.loc[loads.between(lower, upper)], lower, upper
    if method != "decile":
        raise ValueError(f"不支援的歷史支持方式：{method}")

    edges = np.unique(loads.quantile(np.linspace(0.0, 1.0, 11)).to_numpy(float))
    if len(edges) < 2:
        value = float(edges[0]) if len(edges) else fixed_load
        return reference, value, value
    position = int(np.searchsorted(edges, fixed_load, side="right") - 1)
    position = int(np.clip(position, 0, len(edges) - 2))
    lower, upper = float(edges[position]), float(edges[position + 1])
    if position == len(edges) - 2:
        selected = reference.loc[loads.between(lower, upper, inclusive="both")]
    else:
        selected = reference.loc[(loads >= lower) & (loads < upper)]
    return selected, lower, upper


def predict_fixed_load_scenario(
    result: ModelValidationResult,
    machine: str,
    fixed_load: float,
    parameter: str,
    delta: float,
    support_method: str,
    cfg: dict,
) -> ScenarioResult:
    """在兩個預測情境中把 thermal_kw 設為完全相同的固定值。"""
    if machine not in result.bundles:
        raise ValueError(f"沒有機台 {machine} 的模型")
    bundle = result.bundles[machine]
    if parameter == bundle.load_control:
        raise ValueError("情境參數不可選 thermal_kw；它必須固定不變")
    if parameter not in bundle.features:
        raise ValueError(f"模型沒有使用情境參數 {parameter}")
    controllable = set(_settings(cfg).get("controllable_features", []))
    if parameter not in controllable:
        raise ValueError(f"{parameter} 是診斷量，不是目前允許的直接調整參數")

    relative_band = float(_settings(cfg)["support_relative_band"])
    support, load_lower, load_upper = _load_support(
        bundle.reference,
        bundle.load_control,
        float(fixed_load),
        support_method,
        relative_band,
    )
    warnings: list[str] = []
    baseline_source = support
    if support.empty:
        baseline_source = bundle.reference
        warnings.append("選定負載附近沒有歷史資料；基準值改用整段資料中位數")

    baseline = baseline_source[list(bundle.features)].median().astype(float)
    baseline[bundle.load_control] = float(fixed_load)
    scenario = baseline.copy()
    scenario[parameter] = float(scenario[parameter] + delta)
    model_input = pd.DataFrame(
        [baseline, scenario],
        index=["baseline", "scenario"],
        columns=list(bundle.features),
    )
    linear_prediction = (
        bundle.intercept
        + model_input[list(bundle.features)]
        .mul(pd.Series(bundle.coefficients))
        .sum(axis=1)
    ).to_numpy(float)
    xgb_prediction = np.asarray(bundle.xgb_model.predict(model_input), dtype=float)

    prediction_rows: list[dict[str, object]] = []
    for model, values in (("MLR", linear_prediction), ("XGBoost", xgb_prediction)):
        baseline_value, scenario_value = map(float, values)
        prediction_rows.append(
            {
                "machine": machine,
                "model": model,
                "target": bundle.target,
                "baseline_prediction": baseline_value,
                "scenario_prediction": scenario_value,
                "change": scenario_value - baseline_value,
                "change_percent": (
                    (scenario_value - baseline_value) / abs(baseline_value)
                    if baseline_value != 0
                    else np.nan
                ),
            }
        )

    parameter_values = support[parameter].dropna().astype(float)
    observed_loads = bundle.reference[bundle.load_control].astype(float)
    parameter_low = float(parameter_values.min()) if len(parameter_values) else np.nan
    parameter_high = float(parameter_values.max()) if len(parameter_values) else np.nan
    scenario_value = float(scenario[parameter])
    if np.isfinite(parameter_low) and not parameter_low <= scenario_value <= parameter_high:
        warnings.append("調整後參數超出相近負載歷史範圍，XGBoost 預測屬外插風險")
    if not float(observed_loads.min()) <= fixed_load <= float(observed_loads.max()):
        warnings.append("固定製冷量超出模型看過的歷史範圍")

    input_rows = [
        {
            "variable": feature,
            "baseline": float(baseline[feature]),
            "scenario": float(scenario[feature]),
            "delta": float(scenario[feature] - baseline[feature]),
            "fixed": feature == bundle.load_control,
        }
        for feature in bundle.features
    ]
    support_table = pd.DataFrame(
        [
            {
                "machine": machine,
                "method": support_method,
                "support_rows": len(support),
                "fixed_load": float(fixed_load),
                "load_lower": load_lower,
                "load_upper": load_upper,
                "observed_load_min": float(observed_loads.min()),
                "observed_load_max": float(observed_loads.max()),
                "parameter": parameter,
                "parameter_support_min": parameter_low,
                "parameter_support_max": parameter_high,
            }
        ]
    )
    return ScenarioResult(
        predictions=pd.DataFrame(prediction_rows),
        inputs=pd.DataFrame(input_rows),
        support=support_table,
        warnings=tuple(warnings),
    )
