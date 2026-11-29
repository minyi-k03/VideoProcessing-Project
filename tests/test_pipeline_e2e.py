"""주 경계(구성 + 시드 -> 실행 기록) 종단간 CPU 테스트 (SPEC.md Testing Decisions §1)."""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import yaml

from experiment_helpers import DATASETS, POOL_ID, REPO_ROOT, SYNTHETIC_PILOT_DETERMINED, args_for, git, only_run_dir

pytestmark = pytest.mark.usefixtures("restore_global_random_state")

EXPERIMENT_CONFIGS = yaml.safe_load((REPO_ROOT / "configs" / "experiments.yaml").read_text(encoding="utf-8"))["configs"]
METRICS = ["psnr_y", "ssim_y", "psnr_rgb", "edge_psnr", "lpips"]
TIMING_FIELDS = ["infer_ms_net", "infer_ms_total", "train_minutes"]

# SPEC.md "실행 기록 형식"
SUMMARY_COLUMNS = [
    "run_id", "commit", "config_id", "seed", "patch_pool_id", "switches", "dataset", *METRICS,
    "psnr_y_pre_rgb", "params", *TIMING_FIELDS, "status",
]
PER_IMAGE_COLUMNS = ["run_id", "dataset", "image_id", *METRICS]


@pytest.mark.parametrize("config_id", tuple(EXPERIMENT_CONFIGS))
def test_all_configs_run_end_to_end_on_tiny_synthetic_data(
    config_id: str, cli: ModuleType, tmp_path: Path, fair_path: Path, prepared_data: Path, code_repo: Path
) -> None:
    seed = 0
    cli.main(args_for(tmp_path, fair_path, config=config_id, seed=seed, data_dir=prepared_data))

    run_dir = only_run_dir(tmp_path / "records")
    commit = git(code_repo, "rev-parse", "HEAD")
    assert run_dir.name == f"{commit}-{config_id}-s{seed}"

    summary = pd.read_csv(run_dir / "summary.csv", dtype=str, keep_default_na=False)
    assert list(summary.columns) == SUMMARY_COLUMNS
    assert sorted(summary["dataset"]) == sorted(DATASETS)
    assert set(summary["run_id"]) == {run_dir.name}
    assert set(summary["commit"]) == {commit}
    assert set(summary["config_id"]) == {config_id}
    assert set(summary["seed"]) == {str(seed)}
    assert set(summary["patch_pool_id"]) == {POOL_ID}
    assert set(summary["status"]) == {"complete"}
    assert summary[METRICS].apply(pd.to_numeric).notna().all().all()

    switches = EXPERIMENT_CONFIGS[config_id]["switches"]
    expected_switches = "+".join(name for name in ("A", "B", "C", "Bp") if switches[name]) or "none"
    assert summary["switches"].eq(expected_switches).all()
    if switches["B"]:
        assert pd.to_numeric(summary["psnr_y_pre_rgb"]).notna().all()
    else:
        assert summary["psnr_y_pre_rgb"].eq("").all()

    numeric_fields = summary[["params", *TIMING_FIELDS]].apply(pd.to_numeric)
    assert np.isfinite(numeric_fields).all().all()
    if config_id == "bicubic":
        assert numeric_fields["infer_ms_net"].eq(0.0).all()

    per_image = pd.read_csv(run_dir / "per_image.csv")
    assert list(per_image.columns) == PER_IMAGE_COLUMNS
    assert set(per_image["run_id"]) == {run_dir.name}
    expected_images = {(dataset, image_id) for dataset in DATASETS for image_id in ("img0", "img1")}
    assert len(per_image) == len(expected_images)
    assert set(per_image[["dataset", "image_id"]].itertuples(index=False, name=None)) == expected_images
    assert per_image[METRICS].notna().all().all()

    representative = SYNTHETIC_PILOT_DETERMINED["representative_images"]
    expected_pngs = {
        f"{dataset}/{image_id}_{kind}{suffix}.png"
        for dataset, kinds in representative.items()
        for kind, image_id in kinds.items()
        for suffix in ("", "_roi")
    }
    images_dir = run_dir / "images"
    assert {path.relative_to(images_dir).as_posix() for path in images_dir.rglob("*.png")} == expected_pngs

    if config_id != "bicubic":
        train_log = json.loads((run_dir / "train_log.json").read_text(encoding="utf-8"))
        assert train_log["epochs_done"] == train_log["epochs_total"] == 1


@pytest.mark.parametrize("config_id", ["AB", "C"])  # AB: 에지 손실·Y 경로, C: 전역 잔차 경로
def test_same_config_and_seed_reproducible(
    config_id: str, cli: ModuleType, tmp_path: Path, fair_path: Path, prepared_data: Path
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for root in (first, second):
        cli.main(args_for(root, fair_path, config=config_id, seed=0, data_dir=prepared_data))
    first_run, second_run = only_run_dir(first / "records"), only_run_dir(second / "records")

    for file_name, timing_fields in (("summary.csv", TIMING_FIELDS), ("per_image.csv", [])):
        first_record, second_record = (
            pd.read_csv(run_dir / file_name, dtype=str, keep_default_na=False).drop(columns=timing_fields)
            for run_dir in (first_run, second_run)
        )
        pd.testing.assert_frame_equal(first_record, second_record, check_exact=True)
