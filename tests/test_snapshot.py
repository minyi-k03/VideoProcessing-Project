"""동결 스냅샷 검증 테스트 (T8.1, SPEC.md US68·US82, ADR-0006).

합성 실행 기록을 실제 집계(`export_report_assets`)로 묶은 스냅샷을 만든 뒤, 거기에 손상을 하나씩 넣어
`check_traceability`·`compare_tables`·`scripts/verify_snapshot.py`가 이를 알아채는지 본다.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from experiment_helpers import commit_file, git

from sr_pipeline.reporting.aggregate import export_report_assets
from sr_pipeline.reporting.snapshot import check_traceability, compare_tables

REPO_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
SUMMARY_COLUMNS = [
    "run_id", "commit", "config_id", "seed", "patch_pool_id", "switches", "dataset",
    "psnr_y", "ssim_y", "psnr_rgb", "edge_psnr", "lpips", "psnr_y_pre_rgb",
    "params", "infer_ms_net", "infer_ms_total", "train_minutes", "status",
]  # fmt: skip
PER_IMAGE_COLUMNS = [
    "run_id",
    "dataset",
    "image_id",
    "psnr_y",
    "ssim_y",
    "psnr_rgb",
    "edge_psnr",
    "lpips",
]


def _write_run(
    runs_dir: Path,
    config_id: str,
    seed: int,
    psnr_y: float,
    *,
    patch_pool_id: str = "pool_x",
) -> str:
    prefix = "c0" if patch_pool_id == "pool_x" else f"c0_{patch_pool_id}"
    run_id = f"{prefix}-{config_id}-s{seed}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "run_id": run_id, "commit": "c0", "config_id": config_id, "seed": seed, "patch_pool_id": patch_pool_id,
        "switches": "none" if config_id == "baseline" else config_id, "dataset": "BSD100",
        "psnr_y": psnr_y, "ssim_y": 0.9, "psnr_rgb": 28.0, "edge_psnr": 25.0, "lpips": 0.1,
        "psnr_y_pre_rgb": None, "params": 37200, "infer_ms_net": 1.5, "infer_ms_total": 1.6,
        "train_minutes": 10.0, "status": "complete",
    }  # fmt: skip
    pd.DataFrame([summary], columns=SUMMARY_COLUMNS).to_csv(
        run_dir / "summary.csv", index=False
    )
    per_image = [
        {"run_id": run_id, "dataset": "BSD100", "image_id": img, "psnr_y": psnr_y + d,
         "ssim_y": 0.9, "psnr_rgb": 28.0, "edge_psnr": 25.0, "lpips": 0.1}
        for img, d in (("b0", 0.2 + 0.01 * seed), ("b1", -0.2))
    ]  # fmt: skip
    pd.DataFrame(per_image, columns=PER_IMAGE_COLUMNS).to_csv(
        run_dir / "per_image.csv", index=False
    )
    (run_dir / "train_log.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "config_id": config_id,
                "seed": seed,
                "epochs_done": 1,
                "epochs_total": 1,
                "epoch_losses": [0.1],
            }
        ),
        encoding="utf-8",
    )
    return run_id


@pytest.fixture
def snapshot(tmp_path: Path) -> tuple[Path, Path]:
    """(집계 폴더, 실행 기록 폴더): 베이스라인·+A × 시드 3개를 실제 집계로 만든 일관된 스냅샷."""
    runs_dir = tmp_path / "runs"
    for seed in SEEDS:
        _write_run(runs_dir, "baseline", seed, 30.0)
        _write_run(runs_dir, "A", seed, 30.1 + 0.02 * seed)
    aggregated = tmp_path / "aggregated"
    export_report_assets(
        runs_dir,
        aggregated,
        fair_config_path=REPO_ROOT / "configs" / "fair_comparison.yaml",
        experiments_config_path=REPO_ROOT / "configs" / "experiments.yaml",
    )
    return aggregated, runs_dir


def _manifest(aggregated: Path) -> dict:
    return json.loads((aggregated / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(aggregated: Path, manifest: dict) -> None:
    (aggregated / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _rewrite_csv(path: Path, edit) -> None:
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    edit(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)


class TestCheckTraceability:
    def test_consistent_snapshot_passes(self, snapshot: tuple[Path, Path]) -> None:
        aggregated, runs_dir = snapshot
        assert check_traceability(aggregated, runs_dir) == []

    def test_reports_table_run_id_not_in_manifest(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot

        def edit(rows: list[list[str]]) -> None:
            rows[1][rows[0].index("run_id")] = "c0-ghost-s0"

        _rewrite_csv(aggregated / "tables" / "seed_deltas.csv", edit)
        problems = check_traceability(aggregated, runs_dir)
        assert any("seed_deltas.csv" in p and "c0-ghost-s0" in p for p in problems)

    def test_reports_run_record_missing_from_manifest(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        _write_run(runs_dir, "B", 0, 30.2)  # 집계 뒤에 실행 기록이 추가됨
        problems = check_traceability(aggregated, runs_dir)
        assert any("c0-B-s0" in p for p in problems)

    def test_reports_manifest_run_without_run_record(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        shutil.rmtree(runs_dir / "c0-A-s2")
        problems = check_traceability(aggregated, runs_dir)
        assert any("c0-A-s2" in p for p in problems)

    def test_reports_missing_and_unlisted_table_files(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        (aggregated / "tables" / "results.md").unlink()
        (aggregated / "tables" / "hand_written.csv").write_text(
            "config_id,psnr_y\nA,31.0\n", encoding="utf-8"
        )
        problems = check_traceability(aggregated, runs_dir)
        assert any("results.md" in p for p in problems)
        assert any("hand_written.csv" in p for p in problems)

    def test_reports_measured_row_without_run_id(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot

        def edit(rows: list[list[str]]) -> None:
            header = rows[0]
            for i, name in enumerate(header):
                if name.endswith("run_ids") or name in ("run_id", "baseline_run_id"):
                    rows[1][i] = ""

        _rewrite_csv(aggregated / "tables" / "results.csv", edit)
        problems = check_traceability(aggregated, runs_dir)
        assert any(p.startswith("results.csv:2:") for p in problems)

    def test_reports_missing_case_study_figure(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        manifest = _manifest(aggregated)
        manifest["case_study_figures"] = [
            {
                "comparison_figure": "case_study_comparison_A_BSD100_b0_success.png",
                "error_maps_figure": "case_study_error_maps_A_BSD100_b0_success.png",
                "run_id": "c0-A-s0",
                "baseline_run_id": "c0-baseline-s0",
            }
        ]
        _write_manifest(aggregated, manifest)
        problems = check_traceability(aggregated, runs_dir)
        assert any("comparison_figure" in p for p in problems)
        assert any("error_maps_figure" in p for p in problems)

    def test_reports_run_id_of_other_config_in_row(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot

        def edit(rows: list[list[str]]) -> None:
            header = rows[0]
            row = next(r for r in rows[1:] if r[header.index("config_id")] == "A")
            row[header.index("run_ids")] = "c0-baseline-s0,c0-A-s1,c0-A-s2"

        _rewrite_csv(aggregated / "tables" / "results.csv", edit)
        problems = check_traceability(aggregated, runs_dir)
        assert any(
            "results.csv" in p and "c0-baseline-s0" in p and "config_id" in p
            for p in problems
        )

    def test_reports_run_id_of_other_seed_in_row(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot

        def edit(rows: list[list[str]]) -> None:
            header = rows[0]
            row = next(r for r in rows[1:] if r[header.index("seed")] == "0")
            row[header.index("run_id")] = row[header.index("run_id")].replace(
                "-s0", "-s1"
            )

        _rewrite_csv(aggregated / "tables" / "seed_deltas.csv", edit)
        problems = check_traceability(aggregated, runs_dir)
        assert any("seed_deltas.csv" in p and "seed" in p for p in problems)

    def test_zero_run_count_does_not_excuse_row_with_measurement(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot

        def edit(rows: list[list[str]]) -> None:
            header = rows[0]
            for i, name in enumerate(header):
                if name.endswith("run_ids") or name in ("run_id", "baseline_run_id"):
                    rows[1][i] = ""
            rows[1][header.index("n_seeds")] = "0"  # 평균 칸에는 수치가 남아 있음

        _rewrite_csv(aggregated / "tables" / "results.csv", edit)
        problems = check_traceability(aggregated, runs_dir)
        assert any(p.startswith("results.csv:2:") for p in problems)

    def _add_case_study_figures(
        self, aggregated: Path, *, limit: int | None = None, multi_pool: bool = False
    ) -> list[dict[str, object]]:
        """`case_studies.csv`의 사례(시드 0 쌍)들로 manifest 사례 그림 항목과 빈 그림 파일을 만든다."""
        with (aggregated / "tables" / "case_studies.csv").open(encoding="utf-8") as f:
            cases = list(csv.DictReader(f))
        if limit is not None:
            cases = cases[:limit]
        with (aggregated / "tables" / "per_image_seed_deltas.csv").open(
            encoding="utf-8"
        ) as f:
            seed_rows = list(csv.DictReader(f))
        entries: list[dict[str, object]] = []
        manifest = _manifest(aggregated)
        for case in cases:
            seed_row = next(
                r
                for r in seed_rows
                if (
                    r["patch_pool_id"],
                    r["config_id"],
                    r["dataset"],
                    r["image_id"],
                    r["metric"],
                    r["seed"],
                )
                == (
                    case["patch_pool_id"],
                    case["config_id"],
                    case["dataset"],
                    case["image_id"],
                    case["metric"],
                    "0",
                )
            )
            pool_prefix = f"{case['patch_pool_id']}_" if multi_pool else ""
            suffix = (
                f"{pool_prefix}{case['config_id']}_{case['dataset']}"
                f"_{case['image_id']}_{case['case_type']}.png"
            )
            entry: dict[str, object] = {
                "comparison_figure": f"case_study_comparison_{suffix}",
                "error_maps_figure": f"case_study_error_maps_{suffix}",
                "patch_pool_id": case["patch_pool_id"],
                "config_id": case["config_id"],
                "dataset": case["dataset"],
                "image_id": case["image_id"],
                "case_type": case["case_type"],
                "seed": 0,
                "seed_delta": float(seed_row["delta"]),
                "mean_delta": float(case["mean_delta"]),
                "run_id": seed_row["run_id"],
                "baseline_run_id": seed_row["baseline_run_id"],
            }
            entries.append(entry)
            for key in ("comparison_figure", "error_maps_figure"):
                (aggregated / "figures" / str(entry[key])).write_bytes(b"png")
                manifest["figures"].append(entry[key])
        manifest["case_study_figures"] = entries
        _write_manifest(aggregated, manifest)
        return entries

    def _add_case_study_figure(
        self, aggregated: Path, **overrides: object
    ) -> dict[str, object]:
        """`case_studies.csv` 첫 사례(시드 0 쌍)로 manifest 사례 그림 항목과 빈 그림 파일을 만든다.

        `seed_delta`는 집계가 쓰는 것과 같은 출처인 `per_image_seed_deltas.csv`의 해당 행 Δ다.
        """
        entry = self._add_case_study_figures(aggregated, limit=1)[0]
        if overrides:
            manifest = _manifest(aggregated)
            old_names = {entry["comparison_figure"], entry["error_maps_figure"]}
            entry.update(overrides)
            manifest["case_study_figures"] = [entry]
            for key in ("comparison_figure", "error_maps_figure"):
                name = str(entry[key])
                if name not in old_names:
                    (aggregated / "figures" / name).write_bytes(b"png")
                    manifest["figures"].append(name)
            _write_manifest(aggregated, manifest)
        return entry

    def test_consistent_case_study_figure_passes(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        self._add_case_study_figure(aggregated)
        assert check_traceability(aggregated, runs_dir) == []

    def test_reports_case_study_figure_mean_delta_mismatch(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        self._add_case_study_figure(aggregated, mean_delta=9.99)
        problems = check_traceability(aggregated, runs_dir)
        assert any("mean_delta" in p for p in problems)

    def test_reports_case_study_figure_seed_delta_mismatch(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        self._add_case_study_figure(aggregated, seed_delta=99.0)
        problems = check_traceability(aggregated, runs_dir)
        assert any("seed_delta" in p for p in problems)

    @pytest.mark.parametrize("removed_keys", [("seed_delta",), ("mean_delta",), ("seed_delta", "mean_delta")])
    def test_reports_case_study_figure_missing_delta_fields(
        self, snapshot: tuple[Path, Path], removed_keys: tuple[str, ...]
    ) -> None:
        aggregated, runs_dir = snapshot
        self._add_case_study_figure(aggregated)
        manifest = _manifest(aggregated)
        for key in removed_keys:
            manifest["case_study_figures"][0].pop(key)
        _write_manifest(aggregated, manifest)
        problems = check_traceability(aggregated, runs_dir)
        for key in removed_keys:
            assert any(key in p for p in problems)

    @pytest.mark.parametrize("remove_key", [False, True])
    def test_reports_case_study_figure_entry_deleted_while_files_remain(
        self, snapshot: tuple[Path, Path], remove_key: bool
    ) -> None:
        aggregated, runs_dir = snapshot
        entry = self._add_case_study_figure(aggregated)
        manifest = _manifest(aggregated)
        if remove_key:
            manifest.pop("case_study_figures")
        else:
            manifest["case_study_figures"].pop(0)
        _write_manifest(aggregated, manifest)
        problems = check_traceability(aggregated, runs_dir)
        assert any(str(entry["comparison_figure"]) in p for p in problems)
        assert any(str(entry["error_maps_figure"]) in p for p in problems)

    @pytest.mark.parametrize(
        "orphan_name",
        [
            "case_study_comparison_A_BSD100_b1_failure.png",
            "case_study_error_maps_A_BSD100_b1_failure.png",
        ],
    )
    def test_reports_unreferenced_case_study_figure_individually(
        self, snapshot: tuple[Path, Path], orphan_name: str
    ) -> None:
        aggregated, runs_dir = snapshot
        self._add_case_study_figure(aggregated)
        (aggregated / "figures" / orphan_name).write_bytes(b"png")
        manifest = _manifest(aggregated)
        manifest["figures"].append(orphan_name)
        _write_manifest(aggregated, manifest)
        problems = check_traceability(aggregated, runs_dir)
        assert any(orphan_name in p for p in problems)

    def test_reports_swapped_case_study_figure_fields(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        entry = self._add_case_study_figure(aggregated)
        manifest = _manifest(aggregated)
        manifest["case_study_figures"][0]["comparison_figure"] = entry["error_maps_figure"]
        manifest["case_study_figures"][0]["error_maps_figure"] = entry["comparison_figure"]
        _write_manifest(aggregated, manifest)
        problems = check_traceability(aggregated, runs_dir)
        assert any(str(entry["comparison_figure"]) in p for p in problems)
        assert any(str(entry["error_maps_figure"]) in p for p in problems)

    @pytest.mark.parametrize("field", ["comparison_figure", "error_maps_figure"])
    def test_reports_swapped_case_study_figures_between_cases(
        self, snapshot: tuple[Path, Path], field: str
    ) -> None:
        aggregated, runs_dir = snapshot
        entries = self._add_case_study_figures(aggregated)
        assert len(entries) >= 2
        assert check_traceability(aggregated, runs_dir) == []
        manifest = _manifest(aggregated)
        manifest["case_study_figures"][0][field], manifest["case_study_figures"][1][field] = (
            manifest["case_study_figures"][1][field],
            manifest["case_study_figures"][0][field],
        )
        _write_manifest(aggregated, manifest)
        problems = check_traceability(aggregated, runs_dir)
        assert any(f"case_study_figures[0].{field}" in p for p in problems)
        assert any(f"case_study_figures[1].{field}" in p for p in problems)

    @pytest.mark.parametrize("field", ["comparison_figure", "error_maps_figure"])
    def test_reports_swapped_case_study_figures_between_pools(
        self, tmp_path: Path, field: str
    ) -> None:
        runs_dir = tmp_path / "runs"
        for pool in ("pool_x", "pool_y"):
            for seed in SEEDS:
                _write_run(runs_dir, "baseline", seed, 30.0, patch_pool_id=pool)
                _write_run(runs_dir, "A", seed, 30.1 + 0.02 * seed, patch_pool_id=pool)
        aggregated = tmp_path / "aggregated"
        export_report_assets(
            runs_dir,
            aggregated,
            fair_config_path=REPO_ROOT / "configs" / "fair_comparison.yaml",
            experiments_config_path=REPO_ROOT / "configs" / "experiments.yaml",
        )
        entries = self._add_case_study_figures(aggregated, multi_pool=True)
        assert check_traceability(aggregated, runs_dir) == []
        pool_x_idx = next(
            i
            for i, e in enumerate(entries)
            if e["patch_pool_id"] == "pool_x" and e["case_type"] == "success"
        )
        pool_y_idx = next(
            i
            for i, e in enumerate(entries)
            if e["patch_pool_id"] == "pool_y" and e["case_type"] == "success"
        )
        manifest = _manifest(aggregated)
        manifest["case_study_figures"][pool_x_idx][field], manifest["case_study_figures"][pool_y_idx][field] = (
            manifest["case_study_figures"][pool_y_idx][field],
            manifest["case_study_figures"][pool_x_idx][field],
        )
        _write_manifest(aggregated, manifest)
        problems = check_traceability(aggregated, runs_dir)
        assert any(f"case_study_figures[{pool_x_idx}].{field}" in p for p in problems)
        assert any(f"case_study_figures[{pool_y_idx}].{field}" in p for p in problems)

    @pytest.mark.parametrize(
        ("table", "dropped_column"),
        [
            ("seed_deltas.csv", "baseline_run_id"),
            ("seed_deltas.csv", "run_id"),
            ("per_image_seed_deltas.csv", "baseline_run_id"),
            ("results.csv", "baseline_run_ids"),
            ("case_studies.csv", "baseline_run_ids"),
            ("per_image_summary.csv", "baseline_run_ids"),
            ("ablation.csv", "reference_run_ids"),
            ("ablation.csv", "target_run_ids"),
        ],
    )
    def test_reports_delta_table_missing_run_id_column(
        self, snapshot: tuple[Path, Path], table: str, dropped_column: str
    ) -> None:
        aggregated, runs_dir = snapshot

        def edit(rows: list[list[str]]) -> None:
            idx = rows[0].index(dropped_column)
            for row in rows:
                del row[idx]

        _rewrite_csv(aggregated / "tables" / table, edit)
        problems = check_traceability(aggregated, runs_dir)
        assert any(p.startswith(f"{table}:") and dropped_column in p for p in problems)

    def test_reports_delta_table_without_any_run_id_pair(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot

        def edit(rows: list[list[str]]) -> None:
            header = rows[0]
            drop = {header.index("run_id"), header.index("baseline_run_id")}
            rows[0] = [c for i, c in enumerate(header) if i not in drop] + [
                "other_run_ids"
            ]
            for r in range(1, len(rows)):
                rows[r] = [v for i, v in enumerate(rows[r]) if i not in drop] + [
                    "c0-A-s0"
                ]

        _rewrite_csv(aggregated / "tables" / "seed_deltas.csv", edit)
        problems = check_traceability(aggregated, runs_dir)
        assert any(p.startswith("seed_deltas.csv:") and "열 쌍" in p for p in problems)

    @pytest.mark.parametrize(
        ("table", "cleared_column"),
        [
            ("seed_deltas.csv", "baseline_run_id"),
            ("seed_deltas.csv", "run_id"),
            ("per_image_seed_deltas.csv", "baseline_run_id"),
            ("results.csv", "baseline_run_ids"),
            ("case_studies.csv", "baseline_run_ids"),
            ("ablation.csv", "reference_run_ids"),
        ],
    )
    def test_reports_delta_row_missing_one_side_of_run_ids(
        self, snapshot: tuple[Path, Path], table: str, cleared_column: str
    ) -> None:
        aggregated, runs_dir = snapshot
        edited: list[int] = []

        def edit(rows: list[list[str]]) -> None:
            header = rows[0]
            delta_col = header.index("delta" if "delta" in header else "mean_delta")
            for line_no, values in enumerate(rows[1:], start=2):
                if values[delta_col].strip() and values[header.index(cleared_column)]:
                    values[header.index(cleared_column)] = ""  # Δ는 그대로 둔다
                    edited.append(line_no)
                    return

        _rewrite_csv(aggregated / "tables" / table, edit)
        assert edited, f"{table}에 Δ가 있는 행이 없습니다"
        problems = check_traceability(aggregated, runs_dir)
        assert any(p.startswith(f"{table}:{edited[0]}:") for p in problems)

    def test_reports_case_study_figure_run_of_wrong_seed(
        self, snapshot: tuple[Path, Path]
    ) -> None:
        aggregated, runs_dir = snapshot
        self._add_case_study_figure(aggregated, baseline_run_id="c0-baseline-s1")
        problems = check_traceability(aggregated, runs_dir)
        assert any("baseline_run_id" in p and "seed" in p for p in problems)


def _numeric_cell(rows: list[list[str]], column: str) -> tuple[int, int]:
    """`column` 열에서 수치가 들어 있는 첫 데이터 행의 (행, 열) 위치."""
    col = rows[0].index(column)
    for r, values in enumerate(rows[1:], start=1):
        if values[col].strip():
            float(values[col])
            return r, col
    raise AssertionError(f"{column}에 수치가 없습니다")


class TestCompareTables:
    @pytest.fixture
    def pair(self, snapshot: tuple[Path, Path], tmp_path: Path) -> tuple[Path, Path]:
        """(커밋된 집계, 다시 만든 집계): 처음에는 같은 내용의 두 사본."""
        committed, _runs = snapshot
        regenerated = tmp_path / "regenerated"
        shutil.copytree(committed, regenerated)
        return committed, regenerated

    def _shift(self, path: Path, column: str, rel: float) -> None:
        def edit(rows: list[list[str]]) -> None:
            r, c = _numeric_cell(rows, column)
            rows[r][c] = repr(float(rows[r][c]) * (1.0 + rel))

        _rewrite_csv(path, edit)

    def test_identical_tables_pass(self, pair: tuple[Path, Path]) -> None:
        assert compare_tables(*pair) == []

    def test_floating_point_noise_is_tolerated(self, pair: tuple[Path, Path]) -> None:
        committed, regenerated = pair
        self._shift(regenerated / "tables" / "results.csv", "mean", 1e-14)
        assert compare_tables(committed, regenerated) == []

    def test_numeric_change_is_reported(self, pair: tuple[Path, Path]) -> None:
        committed, regenerated = pair
        self._shift(regenerated / "tables" / "results.csv", "mean", 1e-6)
        problems = compare_tables(committed, regenerated)
        assert any("results.csv" in p and "mean" in p for p in problems)

    def test_markdown_change_is_reported(self, pair: tuple[Path, Path]) -> None:
        committed, regenerated = pair
        md = regenerated / "tables" / "results.md"
        md.write_text(
            md.read_text(encoding="utf-8").replace("30.", "31.", 1), encoding="utf-8"
        )
        problems = compare_tables(committed, regenerated)
        assert any("results.md" in p for p in problems)

    def test_row_count_change_is_reported(self, pair: tuple[Path, Path]) -> None:
        committed, regenerated = pair
        _rewrite_csv(
            regenerated / "tables" / "seed_deltas.csv", lambda rows: rows.pop()
        )
        problems = compare_tables(committed, regenerated)
        assert any("seed_deltas.csv" in p for p in problems)

    def test_text_cell_change_is_reported(self, pair: tuple[Path, Path]) -> None:
        committed, regenerated = pair

        def edit(rows: list[list[str]]) -> None:
            rows[1][rows[0].index("config_id")] = "C"

        _rewrite_csv(regenerated / "tables" / "results.csv", edit)
        problems = compare_tables(committed, regenerated)
        assert any("results.csv" in p and "config_id" in p for p in problems)

    def test_manifest_run_ids_change_is_reported(self, pair: tuple[Path, Path]) -> None:
        committed, regenerated = pair
        manifest = _manifest(regenerated)
        manifest["run_ids"] = manifest["run_ids"][:-1]
        _write_manifest(regenerated, manifest)
        problems = compare_tables(committed, regenerated)
        assert any("run_ids" in p for p in problems)


FREEZE_TAG = "freeze-test"


@pytest.fixture
def frozen_repo(snapshot: tuple[Path, Path], tmp_path: Path) -> Path:
    """집계·실행 기록·설정이 커밋되고 `FREEZE_TAG` 주석 태그가 붙은 임시 저장소."""
    if shutil.which("git") is None:
        pytest.skip("git이 없는 환경")
    aggregated, runs_dir = snapshot
    root = tmp_path / "repo"
    shutil.copytree(aggregated, root / "results" / "aggregated")
    shutil.copytree(runs_dir, root / "results" / "runs")
    (root / "configs").mkdir(parents=True)
    for name in ("fair_comparison.yaml", "experiments.yaml"):
        shutil.copyfile(REPO_ROOT / "configs" / name, root / "configs" / name)
    git(tmp_path, "init", "-q", "-b", "main", str(root))
    git(root, "add", ".")
    git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
        "commit",
        "-q",
        "-m",
        "freeze",
    )
    git(
        root,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.com",
        "tag",
        "-a",
        FREEZE_TAG,
        "-m",
        "freeze",
    )
    return root


@pytest.fixture
def cli(frozen_repo: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "verify_snapshot", REPO_ROOT / "scripts" / "verify_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPO_ROOT", frozen_repo)
    monkeypatch.setattr(
        module, "DEFAULT_AGGREGATED_DIR", frozen_repo / "results" / "aggregated"
    )
    monkeypatch.setattr(module, "DEFAULT_RUNS_DIR", frozen_repo / "results" / "runs")
    return module


class TestVerifySnapshotCli:
    def test_passes_when_tree_matches_freeze_tag(
        self, cli: ModuleType, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli.main(["--freeze-tag", FREEZE_TAG]) == 0
        assert "FAIL" not in capsys.readouterr().out

    def test_fails_when_aggregated_file_committed_after_tag(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        commit_file(
            frozen_repo,
            "results/aggregated/tables/results.md",
            "# 손으로 고친 표\n",
            "edit after freeze",
        )
        assert cli.main(["--freeze-tag", FREEZE_TAG]) == 1

    def test_fails_when_run_record_changed_without_commit(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        summary = frozen_repo / "results" / "runs" / "c0-A-s0" / "summary.csv"
        summary.write_text(
            summary.read_text(encoding="utf-8").replace("complete", "incomplete"),
            encoding="utf-8",
        )
        assert cli.main(["--freeze-tag", FREEZE_TAG]) == 1

    def test_fails_when_untracked_file_added_to_aggregated(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        (frozen_repo / "results" / "aggregated" / "notes.txt").write_text(
            "x", encoding="utf-8"
        )
        assert cli.main(["--freeze-tag", FREEZE_TAG]) == 1

    def test_fails_when_config_changed_after_tag(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        commit_file(
            frozen_repo,
            "configs/experiments.yaml",
            "changed: true\n",
            "config after freeze",
        )
        assert cli.main(["--freeze-tag", FREEZE_TAG]) == 1

    def test_fails_when_tag_missing(self, cli: ModuleType) -> None:
        assert cli.main(["--freeze-tag", "no-such-tag"]) == 1

    def test_fails_when_traceability_broken(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        shutil.rmtree(frozen_repo / "results" / "runs" / "c0-A-s2")
        assert cli.main([]) == 1

    def test_fails_when_change_hidden_by_skip_worktree(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        rel = "results/aggregated/tables/results.md"
        git(frozen_repo, "update-index", "--skip-worktree", rel)
        (frozen_repo / rel).write_text("# 숨긴 수정\n", encoding="utf-8")
        assert cli.main(["--freeze-tag", FREEZE_TAG]) == 1

    def test_fails_when_tag_is_lightweight(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        git(frozen_repo, "tag", "freeze-light")
        assert cli.main(["--freeze-tag", "freeze-light"]) == 1

    def test_fails_when_tagged_commit_not_merged_to_main(
        self, cli: ModuleType, frozen_repo: Path
    ) -> None:
        git(frozen_repo, "checkout", "-q", "-b", "side")
        commit_file(frozen_repo, "docs/note.md", "x\n", "side only")
        git(
            frozen_repo,
            "-c", "user.name=t", "-c", "user.email=t@example.com",
            "tag", "-a", "freeze-side", "-m", "side",
        )  # fmt: skip
        assert cli.main(["--freeze-tag", "freeze-side"]) == 1

    def test_regenerate_refuses_non_default_dirs(
        self, cli: ModuleType, tmp_path: Path
    ) -> None:
        assert cli.main(["--regenerate", "--aggregated-dir", str(tmp_path)]) == 1
