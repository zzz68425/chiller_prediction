"""由對齊寬表建立唯一的分析用資料 ``analysis_1min.parquet``。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.analysis.prepare import (
    MACHINE_COL,
    build_analysis_frame,
    diagnose_buckets,
    downsample,
    validate_analysis_frame,
)
from src.preprocess.common import (
    PROJECT_ROOT,
    Report,
    load_config,
    resolve,
    tee_output,
    write_json_atomic,
    write_parquet_atomic,
)

CONFIG_PATH = PROJECT_ROOT / "config" / "analysis.yaml"


def _run() -> None:
    cfg = load_config(CONFIG_PATH)
    rep = Report()
    primary_variables = list(cfg["variables"]["primary"])
    stored_variables = list(
        dict.fromkeys(
            [
                *primary_variables,
                *cfg["variables"].get("timeseries_extra", []),
            ]
        )
    )
    data_dir = resolve(cfg, "data_dir")
    source = data_dir / cfg["input"]["aligned_file"]
    target = data_dir / cfg["input"]["analysis_file"]
    quality_path = resolve(cfg, "artifacts_dir") / cfg["input"]["quality_report"]

    print(f"1) input: {source}")
    raw = pd.read_parquet(source)
    print(f"   shape: {raw.shape[0]:,} x {raw.shape[1]}")
    print(f"   time : {raw.index.min()} .. {raw.index.max()}")

    prepared = build_analysis_frame(raw, stored_variables, cfg, rep)
    validate_analysis_frame(prepared.analysis, stored_variables, cfg)

    print("\n2) filtering funnel")
    print("   running rule: finite elec_kw > 0")
    for key, value in prepared.funnel.items():
        print(f"   {key:<34} {value:>10,}")

    print("\n3) missing values retained for pairwise dropna")
    for variable, count in prepared.missing_by_variable.items():
        print(f"   {variable:<14} {count:>8,}")

    print("\n4) physical consistency observations (record only; no filtering)")
    for name, observation in prepared.consistency.items():
        print(
            f"   {name:<12} {observation['rule']:<15} "
            f"{observation['violated']:>5,}/{observation['checked']:,} "
            f"({observation['violation_rate']:.4%})"
        )

    primary_frequency = str(cfg["resample"]["primary"])
    primary = downsample(
        prepared.analysis,
        primary_frequency,
        primary_variables,
        prepared.machines,
        cfg,
    )
    incomplete = diagnose_buckets(
        raw,
        prepared.timeline,
        primary,
        primary_frequency,
        float(cfg["resample"]["min_completeness"]),
    )

    tables = resolve(cfg, "outputs_dir") / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    funnel_path = tables / "funnel.csv"
    incomplete_path = tables / "incomplete_buckets.csv"
    pd.DataFrame(
        [{"metric": key, "value": value} for key, value in prepared.funnel.items()]
    ).to_csv(funnel_path, index=False)
    incomplete.to_csv(incomplete_path, index=False)

    quality = {
        "source": {
            "file": str(source.relative_to(PROJECT_ROOT)),
            "shape": list(raw.shape),
            "start": str(raw.index.min()),
            "end": str(raw.index.max()),
        },
        "contract": {
            "running_rule": "elec_kw > 0",
            "imputation": False,
            "physical_range_thresholds": False,
            "primary_variables": primary_variables,
            "timeseries_extra_variables": [
                variable
                for variable in stored_variables
                if variable not in primary_variables
            ],
            "stored_variables": stored_variables,
            "derived_features": cfg["preparation"].get("derived_features", {}),
            "machines": prepared.machines,
        },
        "output": {
            "file": str(target.relative_to(PROJECT_ROOT)),
            "shape": list(prepared.analysis.shape),
            "columns": prepared.analysis.columns.tolist(),
        },
        "funnel": prepared.funnel,
        "missing_by_variable": prepared.missing_by_variable,
        "consistency_observations": prepared.consistency,
        "primary_bucket_diagnostics": {
            "frequency": primary_frequency,
            "rows": len(primary.data),
            "dropped_incomplete": primary.dropped_incomplete,
            "incomplete_buckets": len(incomplete),
            "causes": incomplete["cause"].value_counts().to_dict()
            if not incomplete.empty
            else {},
        },
        "warnings": rep.warns,
        "notes": rep.notes,
    }

    write_parquet_atomic(prepared.analysis, target)
    write_json_atomic(quality, quality_path)

    print("\n5) written")
    for path in (target, quality_path, funnel_path, incomplete_path):
        print(f"   {Path(path).relative_to(PROJECT_ROOT)}")
    counts = prepared.analysis[MACHINE_COL].value_counts().to_dict()
    print(f"   machine rows: {counts}")
    print(f"\nanalysis preparation result: {rep.summary()}")


def main() -> None:
    with tee_output(load_config(CONFIG_PATH), "prepare_analysis"):
        _run()


if __name__ == "__main__":
    main()
