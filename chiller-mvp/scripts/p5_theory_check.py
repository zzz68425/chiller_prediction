"""P5：跨機台共同支撐下的條件式 MLR／GAM，與 docx 理論方向表比對。

方法取自「冰水主機 MLR／GAM 分析包」，改用本專案的欄名與資料契約重寫：
跨機台共同負載支撐、機台×日期群聚穩健標準誤、BH-FDR、GAM 曲線判讀。
"""

from __future__ import annotations

import pandas as pd

from src.analysis.prepare import MACHINE_COL, validate_analysis_frame
from src.analysis.theory_check import run_theory_check
from src.analysis.theory_report import generate_theory_report
from src.preprocess.common import (
    PROJECT_ROOT,
    Report,
    load_config,
    resolve,
    tee_output,
    write_json_atomic,
)

CONFIG_PATH = PROJECT_ROOT / "config" / "analysis.yaml"


def _run() -> None:
    cfg = load_config(CONFIG_PATH)
    rep = Report()
    settings = cfg["theory_check"]
    variables = list(cfg["variables"]["primary"])
    source = resolve(cfg, "data_dir") / cfg["input"]["analysis_file"]

    print("1) analysis data contract")
    analysis = pd.read_parquet(source)
    validate_analysis_frame(analysis, variables, cfg)
    print(f"   input    : {source.relative_to(PROJECT_ROOT)}")
    print(f"   shape    : {analysis.shape[0]:,} x {analysis.shape[1]}")
    print(f"   machines : {analysis[MACHINE_COL].value_counts().to_dict()}")

    print("2) conditional MLR + GAM against the docx direction table")
    result = run_theory_check(analysis, variables, cfg)
    support = result.support
    print(f"   frequency: {result.frequency}")
    print(
        f"   support  : {support.lower:.2f} – {support.upper:.2f} kW "
        f"({support.rows_common:,} / {support.rows_total:,} rows)"
    )
    print(f"   by machine: {support.rows_by_machine}")
    for message in result.warnings:
        rep.warn(message)

    failed = result.mlr[result.mlr["status"] != "ok"]
    if not failed.empty:
        rep.warn(f"{len(failed)} 個 MLR 規格未成立：{sorted(set(failed['status']))}")
    gam_failed = result.gam[result.gam["status"] != "ok"]
    if not gam_failed.empty:
        rep.warn(f"{len(gam_failed)} 個 GAM 規格未成立：{sorted(set(gam_failed['status']))}")
    if result.comparison.empty:
        rep.fail("理論比對表為空")
    rep.raise_if_failed("P5")

    print("3) write tables and report")
    tables = resolve(cfg, "outputs_dir") / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in (
        ("theory_check_mlr.csv", result.mlr),
        ("theory_check_gam.csv", result.gam),
        ("theory_check_curves.csv", result.curves),
        ("theory_check_comparison.csv", result.comparison),
    ):
        path = tables / name
        table.to_csv(path, index=False, encoding="utf-8-sig")
        written.append(path)

    quality = resolve(cfg, "artifacts_dir") / "theory_check_support.json"
    write_json_atomic(
        {
            "frequency": result.frequency,
            "load_control": support.load_control,
            "common_support_kw": [support.lower, support.upper],
            "common_support_quantiles": list(settings["common_support_quantiles"]),
            "rows_total": support.rows_total,
            "rows_common": support.rows_common,
            "rows_by_machine": support.rows_by_machine,
            "per_machine_quantiles": support.per_machine.to_dict(orient="index"),
            "warnings": list(result.warnings),
        },
        quality,
    )

    report_path = generate_theory_report(
        resolve(cfg, "outputs_dir") / "THEORY_CHECK_REPORT.md", result, cfg
    )
    for path in [*written, quality, report_path]:
        print(f"   wrote  : {path.relative_to(PROJECT_ROOT)}")

    verdicts = result.comparison["verdict"].value_counts()
    print("\n   judgement counts")
    for verdict, count in verdicts.items():
        print(f"     {count:>3}  {verdict}")
    print(f"\nP5 result: {rep.summary()}")


def main() -> None:
    with tee_output(load_config(CONFIG_PATH), "p5_theory_check"):
        _run()


if __name__ == "__main__":
    main()
