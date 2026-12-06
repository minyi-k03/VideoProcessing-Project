"""동결 스냅샷 검증 (T8.1, SPEC.md US68·US82, ADR-0006).

- `check_traceability`: `results/aggregated/`의 모든 표 수치가 실행 ID까지 거슬러 올라가고, 그 실행이 행의
  구성·시드·패치 풀과 맞는지 본다.
- `compare_tables`: 커밋된 표가 실행 기록에서 다시 만든 표와 같은지 본다.
- `check_freeze_tag`: 작업 트리의 스냅샷 경로가 동결 태그의 트리와 같은지 본다.

세 함수 모두 문제 목록을 돌려주며 빈 목록이 통과다.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path

# 행에 기여한 실행 수를 적는 열. 이 값이 0이고 다른 수치가 없는 행만 실행 ID 없이 둘 수 있다.
_RUN_COUNT_COLUMNS = ("complete_count", "n_paired_seeds", "n_seeds")
# 실행 수를 세는 열(수치지만 측정값이 아님).
_COUNT_COLUMNS = frozenset((*_RUN_COUNT_COLUMNS, "expected_count"))
# 실행 ID 열 → 그 실행들의 구성이 적힌 열(값이 열 이름이 아니라 고정 구성이면 `=구성`).
_RUN_ID_CONFIG_COLUMN = {
    "run_id": "config_id",
    "run_ids": "config_id",
    "incomplete_run_ids": "config_id",
    "baseline_run_id": "=baseline",
    "baseline_run_ids": "=baseline",
    "target_run_ids": "target_config_id",
    "reference_run_ids": "reference_config_id",
}
# 행의 `seed`와 같아야 하는 단일 실행 ID 열(시드 쌍 비교 행).
_SEEDED_RUN_ID_COLUMNS = ("run_id", "baseline_run_id")
# Δ(대상 − 기준) 값 열. 이 중 하나라도 값이 있는 행은 대상·기준 실행 ID가 모두 있어야 한다.
_DELTA_COLUMNS = ("delta", "mean_delta", "std_delta", "seed_delta_std")
# (대상 쪽 실행 ID 열, 기준 쪽 실행 ID 열). Δ 열이 있는 표는 이 중 하나 이상의 쌍을 모두 가져야 한다.
_DELTA_RUN_ID_PAIRS = (
    (("run_id",), ("baseline_run_id",)),
    (("run_ids", "incomplete_run_ids"), ("baseline_run_ids",)),
    (("target_run_ids",), ("reference_run_ids",)),
)


def _is_run_id_column(name: str) -> bool:
    return name in ("run_id", "baseline_run_id") or name.endswith("run_ids")


def _split_run_ids(cell: str) -> list[str]:
    return [token.strip() for token in cell.split(",") if token.strip()]


def _read_csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def _parse_float(cell: str) -> float | None:
    try:
        return float(cell)
    except ValueError:
        return None


def _is_unmeasured_row(row: dict[str, str]) -> bool:
    """기여 실행 수가 0이고 실행 수 외의 수치가 하나도 없는 행(예: 미승격 구성의 진행 현황·Ablation 행)."""
    if not any(row.get(col, "").strip() == "0" for col in _RUN_COUNT_COLUMNS):
        return False
    return all(
        col in _COUNT_COLUMNS or _parse_float(value) is None
        for col, value in row.items()
    )


def _load_run_info(runs_dir: Path) -> dict[str, dict[str, str]]:
    """실행 ID → 실행 기록 `summary.csv` 첫 행의 `config_id`·`seed`·`patch_pool_id`."""
    info: dict[str, dict[str, str]] = {}
    if not runs_dir.is_dir():
        return info
    for run_dir in sorted(runs_dir.iterdir()):
        summary = run_dir / "summary.csv"
        if not summary.is_file():
            continue
        with summary.open(encoding="utf-8", newline="") as f:
            first = next(csv.DictReader(f), None) or {}
        info[run_dir.name] = {
            key: str(first.get(key, "")).strip()
            for key in ("config_id", "seed", "patch_pool_id")
        }
    return info


def _check_run_matches_row(
    where: str,
    run_id: str,
    run: dict[str, str],
    *,
    config_id: str | None,
    seed: str | None,
    patch_pool_id: str | None,
) -> list[str]:
    problems: list[str] = []
    for key, expected in (
        ("config_id", config_id),
        ("seed", seed),
        ("patch_pool_id", patch_pool_id),
    ):
        if expected not in (None, "") and run[key] != str(expected).strip():
            problems.append(
                f"{where}: 실행 {run_id}의 {key}({run[key]})가 행의 값({expected})과 다릅니다"
            )
    return problems


def _check_listed_files(folder: Path, listed: list[str], label: str) -> list[str]:
    problems: list[str] = []
    present = (
        {p.name for p in folder.iterdir() if p.is_file()} if folder.is_dir() else set()
    )
    for name in sorted(set(listed) - present):
        problems.append(f"manifest에 있는 {label} 파일이 없습니다: {name}")
    for name in sorted(present - set(listed)):
        problems.append(f"manifest에 없는 {label} 파일이 있습니다: {name}")
    return problems


def _check_table_rows(
    table: str,
    rows: list[list[str]],
    manifest_runs: set[str],
    runs: dict[str, dict[str, str]],
) -> list[str]:
    header = rows[0]
    id_columns = [name for name in header if _is_run_id_column(name)]
    if not id_columns:
        return [f"{table}: 실행 ID 열이 없습니다"]
    problems: list[str] = _check_delta_header(table, header)
    for line_no, values in enumerate(rows[1:], start=2):
        where = f"{table}:{line_no}"
        row = dict(zip(header, values))
        has_run_id = False
        for column in id_columns:
            config_source = _RUN_ID_CONFIG_COLUMN.get(column)
            if config_source is None:
                config_id = None
            elif config_source.startswith("="):
                config_id = config_source[1:]
            else:
                config_id = row.get(config_source)
            seed = row.get("seed") if column in _SEEDED_RUN_ID_COLUMNS else None
            for token in _split_run_ids(row.get(column, "")):
                has_run_id = True
                if token not in manifest_runs:
                    problems.append(f"{where}: manifest에 없는 실행 ID입니다: {token}")
                elif token in runs:
                    problems += _check_run_matches_row(
                        f"{where} {column}",
                        token,
                        runs[token],
                        config_id=config_id,
                        seed=seed,
                        patch_pool_id=row.get("patch_pool_id"),
                    )
        if not has_run_id and not _is_unmeasured_row(row):
            problems.append(f"{where}: 실행 ID가 없는 행입니다")
        problems += _check_delta_row_sides(where, header, row)
    return problems


def _check_delta_header(table: str, header: Sequence[str]) -> list[str]:
    """Δ 열이 있는 표의 헤더에 대상·기준 실행 ID 열 쌍이 모두 있는지 확인한다."""
    if not any(col in _DELTA_COLUMNS for col in header):
        return []
    problems: list[str] = []
    has_complete_pair = False
    for target_columns, reference_columns in _DELTA_RUN_ID_PAIRS:
        present_target = [col for col in target_columns if col in header]
        present_reference = [col for col in reference_columns if col in header]
        if present_target and present_reference:
            has_complete_pair = True
        elif present_target:
            problems.append(
                f"{table}: Δ가 있는 표에 기준 실행 ID 열({'·'.join(reference_columns)})이 없습니다"
            )
        elif present_reference:
            problems.append(
                f"{table}: Δ가 있는 표에 대상 실행 ID 열({'·'.join(target_columns)})이 없습니다"
            )
    if not has_complete_pair and not problems:
        problems.append(f"{table}: Δ가 있는 표에 대상·기준 실행 ID 열 쌍이 없습니다")
    return problems


def _check_delta_row_sides(
    where: str, header: Sequence[str], row: dict[str, str]
) -> list[str]:
    """Δ 값이 있는 행에서 대상 쪽과 기준 쪽 실행 ID가 모두 있는지 확인한다."""
    if not any(
        _parse_float(row.get(col, "").strip()) is not None for col in _DELTA_COLUMNS
    ):
        return []
    problems: list[str] = []
    for target_columns, reference_columns in _DELTA_RUN_ID_PAIRS:
        present_target = [col for col in target_columns if col in header]
        present_reference = [col for col in reference_columns if col in header]
        if not present_target or not present_reference:
            continue
        for side, columns in (("대상", present_target), ("기준", present_reference)):
            if not any(_split_run_ids(row.get(col, "")) for col in columns):
                problems.append(
                    f"{where}: Δ가 있는 행에 {side} 실행 ID({'·'.join(columns)})가 없습니다"
                )
    return problems


# `per_image_seed_deltas.csv`에서 시드별 Δ 한 행을 가리키는 열.
_SEED_DELTA_KEYS = (
    "patch_pool_id", "dataset", "config_id", "image_id", "metric", "seed", "run_id", "baseline_run_id",
)  # fmt: skip
# 생성된 사례 그림 파일명 접두사 → `case_study_figures` 항목의 대응 필드와 설명.
_CASE_STUDY_FIGURE_PREFIXES = (
    ("case_study_comparison_", "comparison_figure", "사례 비교 그림"),
    ("case_study_error_maps_", "error_maps_figure", "사례 오차 지도"),
)


def _read_dict_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _check_delta_value(
    where: str, name: str, value: object, source_value: str | None, source: str
) -> list[str]:
    """manifest의 Δ 값이 출처 표의 값과 같은지(허용 오차 1e-9) 확인한다."""
    if source_value is None:
        return [f"{where}: {name}에 대응하는 행이 {source}에 없습니다"]
    if _parse_float(str(value)) is None or not _cells_match(
        source_value, str(value), 1e-9, 1e-12
    ):
        return [f"{where}: {name}({value})가 {source} 값({source_value})과 다릅니다"]
    return []


def _expected_case_study_figure_name(
    prefix: str, entry: dict, *, multi_pool: bool
) -> str:
    pool_prefix = f"{entry.get('patch_pool_id')}_" if multi_pool else ""
    return (
        f"{prefix}{pool_prefix}{entry.get('config_id')}_{entry.get('dataset')}"
        f"_{entry.get('image_id')}_{entry.get('case_type')}.png"
    )


def _check_case_study_figures(
    aggregated_dir: Path,
    manifest: dict,
    manifest_runs: set[str],
    runs: dict[str, dict[str, str]],
) -> list[str]:
    problems: list[str] = []
    figure_set = set(manifest.get("figures", []))
    pools = {
        runs[run_id]["patch_pool_id"]
        for run_id in manifest_runs
        if run_id in runs and runs[run_id].get("patch_pool_id")
    }
    multi_pool = len(pools) > 1
    case_rows = _read_dict_rows(aggregated_dir / "tables" / "case_studies.csv")
    seed_deltas = {
        tuple(r.get(k, "") for k in _SEED_DELTA_KEYS): r.get("delta", "")
        for r in _read_dict_rows(
            aggregated_dir / "tables" / "per_image_seed_deltas.csv"
        )
    }
    raw_entries = manifest.get("case_study_figures", [])
    if not isinstance(raw_entries, list):
        problems.append("manifest.json의 case_study_figures가 목록이 아닙니다")
        raw_entries = []
    referenced: dict[str, set[str]] = {
        "comparison_figure": set(),
        "error_maps_figure": set(),
    }
    for i, entry in enumerate(raw_entries):
        where = f"case_study_figures[{i}]"
        if not isinstance(entry, dict):
            problems.append(f"{where}: 항목이 객체가 아닙니다")
            continue
        for key, config_id in (
            ("run_id", entry.get("config_id")),
            ("baseline_run_id", "baseline"),
        ):
            run_id = entry.get(key)
            if run_id not in manifest_runs:
                problems.append(
                    f"{where}.{key}가 manifest에 없는 실행 ID입니다: {run_id}"
                )
            elif run_id in runs:
                seed = entry.get("seed")
                problems += _check_run_matches_row(
                    f"{where}.{key}",
                    run_id,
                    runs[run_id],
                    config_id=config_id,
                    seed=None if seed is None else str(seed),
                    patch_pool_id=entry.get("patch_pool_id"),
                )
        for prefix, key, _label in _CASE_STUDY_FIGURE_PREFIXES:
            name = entry.get(key)
            if (
                not isinstance(name, str)
                or name not in figure_set
                or not (aggregated_dir / "figures" / name).is_file()
            ):
                problems.append(f"{where}.{key} 그림이 없습니다: {name}")
                continue
            expected = _expected_case_study_figure_name(
                prefix, entry, multi_pool=multi_pool
            )
            if name != expected:
                problems.append(
                    f"{where}.{key} 파일명({name})이 항목의 사례 정보({expected})와 다릅니다"
                )
            else:
                referenced[key].add(name)
        keys = ("patch_pool_id", "config_id", "dataset", "image_id", "case_type")
        matches = [
            r for r in case_rows if all(r.get(k) == str(entry.get(k)) for k in keys)
        ]
        if len(matches) != 1:
            problems.append(
                f"{where}: case_studies.csv에서 대응하는 사례 행을 하나로 찾을 수 없습니다"
            )
            continue
        case = matches[0]
        if "mean_delta" not in entry:
            problems.append(f"{where}: mean_delta 필드가 없습니다")
        else:
            problems += _check_delta_value(
                where, "mean_delta", entry["mean_delta"], case.get("mean_delta"),
                "case_studies.csv",
            )  # fmt: skip
        if "seed_delta" not in entry:
            problems.append(f"{where}: seed_delta 필드가 없습니다")
        else:
            key = (
                str(entry.get("patch_pool_id")), str(entry.get("dataset")),
                str(entry.get("config_id")), str(entry.get("image_id")),
                case.get("metric", ""), str(entry.get("seed")),
                str(entry.get("run_id")), str(entry.get("baseline_run_id")),
            )  # fmt: skip
            problems += _check_delta_value(
                where, "seed_delta", entry["seed_delta"], seed_deltas.get(key),
                "per_image_seed_deltas.csv(같은 영상·지표·시드·실행 ID 쌍)",
            )  # fmt: skip
    for name in sorted(figure_set):
        for prefix, key, label in _CASE_STUDY_FIGURE_PREFIXES:
            if name.startswith(prefix) and name not in referenced[key]:
                problems.append(
                    f"case_study_figures에 대응하는 출처 항목이 없는 {label} 파일이 있습니다: {name}"
                )
    return problems


def check_traceability(aggregated_dir: Path, runs_dir: Path) -> list[str]:
    """집계 산출물의 모든 수치가 `runs_dir`의 실행 기록(실행 ID)으로 추적되는지 확인한다.

    확인 항목:
    - `manifest.json`의 `run_ids`가 `runs_dir`의 실행 폴더(`summary.csv`가 있는 폴더) 집합과 같다.
    - `manifest`의 `tables`·`figures` 파일이 모두 있고, 목록에 없는 파일이 없다.
    - 모든 표 CSV에 실행 ID 열(`run_id`, `baseline_run_id`, `*run_ids`)이 있고, 그 값이 모두 `manifest`에 있다.
      각 실행 ID의 실행 기록은 행의 구성(`config_id`·`target_config_id`·`reference_config_id`, 베이스라인 열은
      `baseline`)·패치 풀과 같고, 단일 실행 ID 열(`run_id`·`baseline_run_id`)은 행의 `seed`와도 같다.
    - 모든 행에 실행 ID가 하나 이상 있다. 예외는 기여 실행 수 열(`complete_count`·`n_paired_seeds`·`n_seeds`)이
      0이고 실행 수 외의 수치가 없는 행뿐이다(미승격 구성처럼 측정값이 없는 행).
    - Δ 값(`delta`·`mean_delta`·`std_delta`·`seed_delta_std`)이 있는 표는 대상·기준 실행 ID 열 쌍을
      모두 가지고, Δ 값이 있는 행은 대상 쪽(`run_id`, `run_ids`·`incomplete_run_ids`, `target_run_ids`)과
      기준 쪽(`baseline_run_id`, `baseline_run_ids`, `reference_run_ids`) 실행 ID가 모두 있다.
    - `case_study_figures`의 실행 ID가 `manifest`에 있고 항목의 구성·시드·패치 풀과 맞으며, 그림 파일이 있고,
      `mean_delta`와 `seed_delta` 필드가 모두 있어 각각 `case_studies.csv`의 같은 사례 값과
      `per_image_seed_deltas.csv`의 같은 영상·지표·시드·실행 ID 쌍의 Δ와 같다.
    - 생성된 사례 비교 그림(`case_study_comparison_*`)과 사례 오차 지도(`case_study_error_maps_*`)마다
      `case_study_figures`에 대응하는 출처 항목이 있고, 각 그림 파일명이 항목의 패치 풀·구성·데이터셋·
      영상 ID·사례 유형과 일치한다.

    `.md` 표는 같은 집계에서 CSV와 함께 만들어지므로 여기서는 보지 않는다. `.md`·CSV가 실행 기록에서 나온
    그대로인지는 `compare_tables`(재생성 대조)로 확인한다.
    """
    aggregated_dir = Path(aggregated_dir)
    runs_dir = Path(runs_dir)
    manifest_path = aggregated_dir / "manifest.json"
    if not manifest_path.is_file():
        return [f"manifest.json이 없습니다: {manifest_path}"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    problems: list[str] = []

    manifest_runs = set(manifest.get("run_ids", []))
    runs = _load_run_info(runs_dir)
    for run_id in sorted(manifest_runs - set(runs)):
        problems.append(f"manifest의 실행 ID에 해당하는 실행 기록이 없습니다: {run_id}")
    for run_id in sorted(set(runs) - manifest_runs):
        problems.append(
            f"실행 기록이 manifest에 빠져 있습니다(집계 뒤 추가된 실행?): {run_id}"
        )

    tables = list(manifest.get("tables", []))
    problems += _check_listed_files(aggregated_dir / "tables", tables, "표")
    problems += _check_listed_files(
        aggregated_dir / "figures", list(manifest.get("figures", [])), "그림"
    )
    for table in tables:
        path = aggregated_dir / "tables" / table
        if path.suffix != ".csv" or not path.is_file():
            continue
        rows = _read_csv(path)
        if not rows:
            problems.append(f"{table}: 빈 표입니다")
            continue
        problems += _check_table_rows(table, rows, manifest_runs, runs)

    problems += _check_case_study_figures(aggregated_dir, manifest, manifest_runs, runs)
    return problems


def _cells_match(a: str, b: str, rel_tol: float, abs_tol: float) -> bool:
    if a == b:
        return True
    fa, fb = _parse_float(a), _parse_float(b)
    if fa is None or fb is None:
        return False
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return math.isclose(fa, fb, rel_tol=rel_tol, abs_tol=abs_tol)


def _compare_csv(
    name: str, committed: Path, regenerated: Path, rel_tol: float, abs_tol: float
) -> list[str]:
    committed_rows, regenerated_rows = _read_csv(committed), _read_csv(regenerated)
    if (
        not committed_rows
        or not regenerated_rows
        or committed_rows[0] != regenerated_rows[0]
    ):
        return [f"{name}: 머리 행(열 구성)이 다릅니다"]
    if len(committed_rows) != len(regenerated_rows):
        return [
            f"{name}: 행 수가 다릅니다 (커밋 {len(committed_rows) - 1}행, 재생성 {len(regenerated_rows) - 1}행)"
        ]
    header = committed_rows[0]
    problems: list[str] = []
    for line_no, (committed_values, regenerated_values) in enumerate(
        zip(committed_rows[1:], regenerated_rows[1:]), start=2
    ):
        if len(committed_values) != len(regenerated_values):
            problems.append(f"{name}:{line_no}: 칸 수가 다릅니다")
            continue
        for col, committed_cell, regenerated_cell in zip(
            header, committed_values, regenerated_values
        ):
            if not _cells_match(committed_cell, regenerated_cell, rel_tol, abs_tol):
                problems.append(
                    f"{name}:{line_no}: {col} 값이 다릅니다 (커밋 {committed_cell!r}, 재생성 {regenerated_cell!r})"
                )
    return problems


def compare_tables(
    committed_dir: Path,
    regenerated_dir: Path,
    *,
    rel_tol: float = 1e-9,
    abs_tol: float = 1e-12,
) -> list[str]:
    """커밋된 집계 표가 실행 기록에서 다시 만든 표와 같은지 확인한다.

    `manifest.json`의 `run_ids`·`tables`는 정확히 같아야 한다. `.md` 표는 바이트 단위로, CSV 표는 머리 행·행 수·비수치 칸이 정확히 같아야 하고, 수치 칸(`+inf`·`-inf`·`nan`
    포함)은 `math.isclose`(`rel_tol`, `abs_tol`)로 비교한다. 허용 오차는 실행 환경(CPU·라이브러리)에 따른
    부동소수점 연산 순서 차이만 흡수하려는 것이다.

    그림과 `manifest.json`의 `figures`·`case_study_figures`는 비교하지 않는다. 글꼴 렌더링이 환경마다 다르고,
    사례 그림은 데이터·체크포인트가 있어야 다시 만들 수 있다. 사례 그림 항목은 `check_traceability`가
    `case_studies.csv`와 대조한다.
    """
    committed_dir, regenerated_dir = Path(committed_dir), Path(regenerated_dir)
    manifests = []
    for folder in (committed_dir, regenerated_dir):
        path = folder / "manifest.json"
        if not path.is_file():
            return [f"manifest.json이 없습니다: {path}"]
        manifests.append(json.loads(path.read_text(encoding="utf-8")))
    committed_manifest, regenerated_manifest = manifests
    problems: list[str] = []
    for key in ("run_ids", "tables"):
        if committed_manifest.get(key) != regenerated_manifest.get(key):
            problems.append(f"manifest.json의 {key}가 다릅니다")
    for name in committed_manifest.get("tables", []):
        committed_path = committed_dir / "tables" / name
        regenerated_path = regenerated_dir / "tables" / name
        if not committed_path.is_file() or not regenerated_path.is_file():
            problems.append(f"{name}: 한쪽에 표 파일이 없습니다")
        elif committed_path.suffix == ".csv":
            problems += _compare_csv(
                name, committed_path, regenerated_path, rel_tol, abs_tol
            )
        elif committed_path.read_bytes() != regenerated_path.read_bytes():
            problems.append(f"{name}: 내용이 다릅니다")
    return problems


def _git_bytes(repo_root: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    """git을 대체 객체 없이 실행한다. 실패하면 `RuntimeError`."""
    try:
        result = subprocess.run(
            [
                "git",
                "--no-replace-objects",
                "-C",
                str(repo_root),
                "-c",
                "core.quotePath=false",
                *args,
            ],
            input=input_bytes,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError as error:
        raise RuntimeError("git을 찾을 수 없습니다") from error
    if result.returncode != 0:
        detail = (
            (result.stderr or result.stdout).decode("utf-8", errors="replace").strip()
        )
        raise RuntimeError(f"git {' '.join(args)} 실패: {detail}")
    return result.stdout


def _repo_relative(path: Path, repo_top: Path) -> str:
    # 심볼릭 링크를 따라가지 않고 저장소 안 경로 자체로 판정한다(scripts/aggregate_results.py와 같은 규칙).
    raw = Path(path)
    abs_path = raw if raw.is_absolute() else Path.cwd() / raw
    candidate = abs_path.parent.resolve() / abs_path.name
    try:
        return candidate.relative_to(repo_top).as_posix()
    except ValueError as error:
        raise RuntimeError(f"{path}가 git 저장소 밖에 있습니다") from error


def _freeze_tag_problems(
    tag: str, paths: Sequence[Path], repo_root: Path, main_ref: str
) -> list[str]:
    repo_top = Path(
        _git_bytes(repo_root, "rev-parse", "--show-toplevel").decode("utf-8").strip()
    ).resolve()
    rel_paths = [_repo_relative(p, repo_top) for p in paths]
    tag_ref = f"refs/tags/{tag}"
    tag_sha = (
        _git_bytes(repo_top, "rev-parse", "--verify", f"{tag_ref}^{{commit}}")
        .decode("ascii")
        .strip()
    )
    problems: list[str] = []
    if _git_bytes(repo_top, "cat-file", "-t", tag_ref).decode("ascii").strip() != "tag":
        problems.append(f"{tag}는 주석 태그(annotated)가 아닙니다")
    main_sha = (
        _git_bytes(repo_top, "rev-parse", "--verify", f"{main_ref}^{{commit}}")
        .decode("ascii")
        .strip()
    )
    if (
        _git_bytes(repo_top, "merge-base", tag_sha, main_sha).decode("ascii").strip()
        != tag_sha
    ):
        problems.append(f"{tag}가 가리키는 커밋이 {main_ref}에 병합되어 있지 않습니다")

    diff = _git_bytes(
        repo_top, "diff", "--name-status", "-z", tag_sha, "--", *rel_paths
    )
    if diff:
        problems.append(
            "태그 이후 바뀐 파일이 있습니다: "
            + diff.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        )
    status = _git_bytes(
        repo_top,
        "status",
        "--porcelain",
        "-z",
        "--untracked-files=all",
        "--ignored",
        "--",
        *rel_paths,
    )
    if status:
        problems.append(
            "커밋되지 않았거나 추적되지 않는 파일이 있습니다: "
            + status.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        )

    # skip-worktree·assume-unchanged로 diff·status에서 숨긴 변경까지 잡으려고 내용 해시를 태그 blob과 직접 비교한다.
    entries: list[tuple[str, str]] = []
    listing = _git_bytes(repo_top, "ls-tree", "-r", "-z", tag_sha, "--", *rel_paths)
    for record in listing.split(b"\x00"):
        if not record:
            continue
        meta, _sep, path_bytes = record.partition(b"\t")
        mode, obj_type, sha = meta.decode("ascii").split(" ")
        rel = path_bytes.decode("utf-8")
        if mode == "120000" or obj_type != "blob":
            problems.append(
                f"태그의 {rel}가 일반 파일이 아닙니다(mode={mode}, type={obj_type})"
            )
            continue
        entries.append((sha, rel))
    if not entries:
        return [
            *problems,
            f"태그 {tag}에 검증할 파일이 없습니다: {', '.join(rel_paths)}",
        ]
    present: list[tuple[str, str]] = []
    for sha, rel in entries:
        fs_path = repo_top / rel
        if fs_path.is_symlink() or not fs_path.is_file():
            problems.append(f"태그의 파일이 작업 트리에 일반 파일로 없습니다: {rel}")
        else:
            present.append((sha, rel))
    if present:
        payload = "".join(f"{rel}\n" for _sha, rel in present).encode("utf-8")
        actual = (
            _git_bytes(repo_top, "hash-object", "--stdin-paths", input_bytes=payload)
            .decode("ascii")
            .split()
        )
        if len(actual) != len(present):
            return [*problems, "git hash-object 결과 수가 파일 수와 다릅니다"]
        for (expected, rel), got in zip(present, actual):
            if got != expected:
                problems.append(f"작업 트리 파일 내용이 태그와 다릅니다: {rel}")
    return problems


def check_freeze_tag(
    tag: str,
    paths: Sequence[Path],
    repo_root: Path,
    *,
    main_ref: str = "refs/heads/main",
) -> list[str]:
    """`paths`의 작업 트리가 동결 태그 `tag`의 트리와 같은지 확인한다.

    태그는 주석 태그여야 하고 `main_ref`에 병합된 커밋을 가리켜야 한다. 태그 이후 커밋된 변경, 커밋되지 않은 변경,
    미추적·무시 파일, skip-worktree 등으로 숨긴 내용 변경, 심볼릭 링크를 모두 문제로 보고한다. git 오류도 예외 대신
    문제 목록으로 돌려준다.
    """
    try:
        return _freeze_tag_problems(tag, paths, Path(repo_root), main_ref)
    except RuntimeError as error:
        return [f"동결 태그를 확인할 수 없습니다: {error}"]
