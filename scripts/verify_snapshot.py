"""동결 스냅샷 검증 CLI (T8.1, SPEC.md US68·US82, ADR-0006).

세 가지를 확인하고 항목마다 PASS/FAIL을 출력한다. 하나라도 실패하면 종료 코드 1이다.

1. 추적성(항상): `results/aggregated/`의 모든 표 수치가 `results/runs/`의 실행 ID로 거슬러 올라간다.
2. `--freeze-tag <태그>`: `results/aggregated/`·`results/runs/`·`configs/`가 동결 태그(주석 태그, main에 병합된
   커밋)의 트리와 같다. 보고서·발표·데모 작성자는 동결 스냅샷의 수치·그림을 쓰기 전에 이 옵션으로 확인한다.
3. `--regenerate`: `scripts/aggregate_results.py`(main 병합 검증 포함)로 집계를 임시 폴더에 다시 만들어
   커밋된 표와 비교한다. 공식 폴더(`results/aggregated/`)에는 쓰지 않는다(ADR-0006: 동결 후 표를 다시 생성하지 않음).
   그림은 비교하지 않는다(`sr_pipeline.reporting.snapshot.compare_tables` 참고).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from sr_pipeline.reporting.snapshot import (
    check_freeze_tag,
    check_traceability,
    compare_tables,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AGGREGATED_DIR = REPO_ROOT / "results" / "aggregated"
DEFAULT_RUNS_DIR = REPO_ROOT / "results" / "runs"
MAX_LISTED_PROBLEMS = 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the frozen aggregated snapshot (traceability, freeze tag, regeneration)."
    )
    parser.add_argument(
        "--aggregated-dir",
        type=Path,
        default=None,
        help="Aggregated outputs dir (default: results/aggregated).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Run records dir (default: results/runs).",
    )
    parser.add_argument(
        "--freeze-tag",
        type=str,
        default=None,
        help="Check that aggregated outputs, runs and configs match this tag.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Re-aggregate merged main records into a temp dir and compare tables (default dirs only).",
    )
    return parser.parse_args(argv)


def _regenerate_and_compare(aggregated_dir: Path) -> list[str]:
    output_dir = Path(tempfile.mkdtemp(prefix="verify_snapshot_"))
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "aggregate_results.py"),
                "--output-dir",
                str(output_dir),
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            return [f"집계 재생성 실패: {(result.stderr or result.stdout).strip()}"]
        return compare_tables(aggregated_dir, output_dir)
    finally:
        shutil.rmtree(output_dir, ignore_errors=True)


def _report(name: str, problems: list[str]) -> bool:
    if not problems:
        print(f"PASS {name}")
        return True
    print(f"FAIL {name} ({len(problems)}건)")
    for problem in problems[:MAX_LISTED_PROBLEMS]:
        print(f"  - {problem}")
    if len(problems) > MAX_LISTED_PROBLEMS:
        print(f"  ... 외 {len(problems) - MAX_LISTED_PROBLEMS}건")
    return False


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    aggregated_dir = (
        args.aggregated_dir
        if args.aggregated_dir is not None
        else DEFAULT_AGGREGATED_DIR
    )
    runs_dir = args.runs_dir if args.runs_dir is not None else DEFAULT_RUNS_DIR
    if args.regenerate and (
        Path(aggregated_dir).resolve() != DEFAULT_AGGREGATED_DIR.resolve()
        or Path(runs_dir).resolve() != DEFAULT_RUNS_DIR.resolve()
    ):
        print(
            "FAIL --regenerate는 기본 results/aggregated·results/runs에서만 쓸 수 있습니다(main 병합 기록과 비교)."
        )
        return 1

    ok = _report(
        "추적성: 모든 표 수치가 실행 ID로 추적됨",
        check_traceability(aggregated_dir, runs_dir),
    )
    if args.freeze_tag is not None:
        paths = [Path(aggregated_dir), Path(runs_dir), REPO_ROOT / "configs"]
        ok &= _report(
            f"동결 태그 일치: {args.freeze_tag}",
            check_freeze_tag(args.freeze_tag, paths, REPO_ROOT),
        )
    if args.regenerate:
        ok &= _report(
            "재생성 일치: main 실행 기록으로 다시 만든 표와 같음(그림 제외)",
            _regenerate_and_compare(aggregated_dir),
        )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
