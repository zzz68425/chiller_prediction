"""前處理模組共用:設定檔載入、路徑、WARN/FAIL 收集器。"""

from __future__ import annotations

import re
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Windows 主控台預設 cp950,中文訊息(WARN/FAIL 說明)會變亂碼。
# 報告檔一律以 utf-8 寫出,這裡把 stdout 也統一,兩邊才會一致。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):  # 非 TTY 或已被重導向
        pass


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        path = PROJECT_ROOT / "config" / "preprocess.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(cfg: dict, key: str) -> Path:
    """把 config 的相對路徑解析成絕對路徑。"""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


_DURATION = re.compile(
    r"^\s*(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>ms|s|sec|secs|second|seconds|min|mins|minute|minutes|h|hr|hour|hours|d|day|days)\s*$",
    re.IGNORECASE,
)


def duration_seconds(value: str | int | float) -> float:
    """解析設定檔的簡單時間長度，避免依賴版本敏感的 pandas 字串解析。"""
    if isinstance(value, (int, float)):
        return float(value)
    match = _DURATION.match(value)
    if not match:
        raise ValueError(f"不支援的時間長度格式: {value!r}")
    amount = float(match.group("value"))
    unit = match.group("unit").lower()
    multipliers = {
        "ms": 0.001,
        "s": 1.0, "sec": 1.0, "secs": 1.0,
        "second": 1.0, "seconds": 1.0,
        "min": 60.0, "mins": 60.0,
        "minute": 60.0, "minutes": 60.0,
        "h": 3600.0, "hr": 3600.0,
        "hour": 3600.0, "hours": 3600.0,
        "d": 86400.0, "day": 86400.0, "days": 86400.0,
    }
    return amount * multipliers[unit]


class _Tee:
    """同時寫到終端機與檔案。"""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self._streams:
            s.flush()


@contextmanager
def tee_output(cfg: dict, name: str):
    """把整段 stdout 存成 outputs/logs/<name>.log。

    終端機輸出是一次性的:重跑一次就沒了,而每一階段回報的數字(推導門檻、NaN 分布、
    命中率)正是後面要拿來比對的依據。固定檔名、每次覆寫,所以不會像逐列掃描那樣長肥。
    """
    log_dir = resolve(cfg, "outputs_dir") / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}.log"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"# {name}  run at {datetime.now().isoformat(timespec='seconds')}\n\n")
        original = sys.stdout
        sys.stdout = _Tee(original, fh)
        try:
            yield path
        finally:
            sys.stdout = original
    print(f"\n[log] {path}")


class InvariantError(AssertionError):
    """§7 不變量違反 —— 物理或邏輯上永遠成立的約束被打破,必須中止。"""


@dataclass
class Report:
    """WARN / FAIL 分層收集(§0 原則三)。

    不變量違反 → fail,中止;參考輪廓差異 → warn,繼續執行並記錄。
    兩者混在一起是前一版規格最大的錯誤。
    """

    warns: list[str] = field(default_factory=list)
    fails: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def warn(self, msg: str) -> None:
        self.warns.append(msg)
        print(f"  [WARN] {msg}")

    def fail(self, msg: str) -> None:
        self.fails.append(msg)
        print(f"  [FAIL] {msg}")

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def raise_if_failed(self, stage: str) -> None:
        if self.fails:
            joined = "\n  - ".join(self.fails)
            raise InvariantError(f"{stage} 有 {len(self.fails)} 項不變量違反:\n  - {joined}")

    def summary(self) -> str:
        return f"{len(self.fails)} FAIL / {len(self.warns)} WARN"
