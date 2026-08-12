"""§1 目錄掃描與點位識別。

設計原則(§0 原則一):機台名稱、點位清單、時間範圍一律從目錄結構與資料本身推導,
不在程式中列舉。本模組不含任何機台名稱、日期或筆數的字面值。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PointRef:
    """一個點位 = 一個含 CSV 的葉目錄。"""

    role: str                # elec_kw / thermal_kw / chst / ... (config 定義)
    machine: str | None      # 分機點位的機台代號;全場級點位為 None
    tag: str                 # 目錄名(即完整 TagName)
    directory: Path
    files: tuple[Path, ...]

    @property
    def key(self) -> str:
        return f"{self.machine}.{self.role}" if self.machine else self.role

    def short_tag(self, prefix: str) -> str:
        return self.tag[len(prefix):] if self.tag.startswith(prefix) else self.tag


@dataclass
class Inventory:
    points: list[PointRef] = field(default_factory=list)
    machines: list[str] = field(default_factory=list)
    unmatched: list[tuple[str, Path]] = field(default_factory=list)
    empty_dirs: list[Path] = field(default_factory=list)

    # -- 查詢 ---------------------------------------------------------------
    def by_machine(self, machine: str) -> dict[str, PointRef]:
        return {p.role: p for p in self.points if p.machine == machine}

    def globals(self) -> dict[str, PointRef]:
        return {p.role: p for p in self.points if p.machine is None}

    def roles_present(self, machine: str) -> set[str]:
        return set(self.by_machine(machine))


@dataclass
class CompletenessResult:
    missing_required: dict[str, list[str]]    # machine -> 缺少的必要角色
    missing_optional: dict[str, list[str]]    # machine -> 缺少的選配角色
    missing_global: list[str]
    duplicated: dict[str, list[str]]          # key -> 重複出現的 tag

    @property
    def ok(self) -> bool:
        return not self.missing_required and not self.missing_global


# ---------------------------------------------------------------------------


def _leaf_dirs_with_csv(raw_dir: Path, csv_glob: str) -> dict[Path, list[Path]]:
    """找出所有「直接含有 CSV」的目錄。

    不假設目錄層數:規格範例是 raw/<機台>/<TagDir>/,實際資料多了一層群組目錄。
    用 rglob 掃到底再依父目錄分組,兩種結構都能吃。
    """
    found: dict[Path, list[Path]] = {}
    for f in sorted(raw_dir.rglob(csv_glob)):
        if f.is_file():
            found.setdefault(f.parent, []).append(f)
    return found


def _sort_key(path: Path) -> tuple:
    """檔名含 _part<N>,用數字排序而非字串排序(否則 part10 會排在 part2 前面)。"""
    nums = [int(x) for x in re.findall(r"\d+", path.stem)]
    return (nums, path.name)


def discover(raw_dir: Path, cfg: dict) -> Inventory:
    """掃描 raw_dir,回傳點位清單、機台清單、未識別的 TagName。"""
    dcfg = cfg["discovery"]
    patterns = {role: re.compile(p) for role, p in dcfg["point_patterns"].items()}

    inv = Inventory()
    for directory, files in _leaf_dirs_with_csv(raw_dir, dcfg["csv_glob"]).items():
        tag = directory.name
        if not files:
            inv.empty_dirs.append(directory)
            continue

        matched = False
        for role, rx in patterns.items():
            m = rx.search(tag)
            if not m:
                continue
            machine = m.groupdict().get("machine")
            inv.points.append(
                PointRef(
                    role=role,
                    machine=machine,
                    tag=tag,
                    directory=directory,
                    files=tuple(sorted(files, key=_sort_key)),
                )
            )
            matched = True
            break
        if not matched:
            # 未識別的 TagName 一律列出,不可靜默忽略 —— 新裝的感測器就是這樣被發現的
            inv.unmatched.append((tag, directory))

    # 機台清單 = 所有 match 到的 machine 群組的聯集
    inv.machines = sorted({p.machine for p in inv.points if p.machine})
    inv.points.sort(key=lambda p: (p.machine or "", p.role))
    return inv


def check_completeness(inv: Inventory, cfg: dict) -> CompletenessResult:
    """§1.2 點位完整性:缺必要點位 → FAIL;缺選配點位 → WARN。"""
    dcfg = cfg["discovery"]
    req = list(dcfg["required_per_machine"])
    opt = list(dcfg["optional_per_machine"])
    req_global = list(dcfg["required_global"])

    missing_required, missing_optional = {}, {}
    for m in inv.machines:
        present = inv.roles_present(m)
        if miss := [r for r in req if r not in present]:
            missing_required[m] = miss
        if miss := [r for r in opt if r not in present]:
            missing_optional[m] = miss

    present_global = set(inv.globals())
    missing_global = [r for r in req_global if r not in present_global]

    # 同一個 (machine, role) 出現多個目錄 → 來源不明確,必須提出
    seen: dict[str, list[str]] = {}
    for p in inv.points:
        seen.setdefault(p.key, []).append(p.tag)
    duplicated = {k: v for k, v in seen.items() if len(v) > 1}

    return CompletenessResult(
        missing_required=missing_required,
        missing_optional=missing_optional,
        missing_global=missing_global,
        duplicated=duplicated,
    )
