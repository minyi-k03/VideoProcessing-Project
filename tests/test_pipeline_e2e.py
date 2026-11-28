"""주 경계(구성 + 시드 -> 실행 기록) 종단간 CPU 테스트 (SPEC.md Testing Decisions §1, T3.9)."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from sr_pipeline.data.prepare import create_patch_pool, pack_archive, prepare_testsets
from sr_pipeline.engine import trainer
from sr_pipeline.evaluation.evaluator import PER_IMAGE_FILENAME, SUMMARY_FILENAME
from sr_pipeline.reporting.aggregate import (
    compute_per_image_deltas,
    compute_result_tables,
    load_run_records,
    validate_unique_runs,
)

pytestmark = pytest.mark.usefixtures("restore_global_random_state")

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_FAIR_PATH = REPO_ROOT / "configs" / "fair_comparison.yaml"
REAL_EXPERIMENTS_PATH = REPO_ROOT / "configs" / "experiments.yaml"

DATASETS = ("Set5", "Set14", "BSD100", "Urban100")
SCALE = 4
PATCH_HR = 16
POOL_SIZE = 12
POOL_SEED = 42

SUMMARY_COLUMNS = [
    "run_id",
    "commit",
    "config_id",
    "seed",
    "patch_pool_id",
    "switches",
    "dataset",
    "psnr_y",
    "ssim_y",
    "psnr_rgb",
    "edge_psnr",
    "lpips",
    "psnr_y_pre_rgb",
    "params",
    "infer_ms_net",
    "infer_ms_total",
    "train_minutes",
    "status",
]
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
METRICS = ("psnr_y", "ssim_y", "psnr_rgb", "edge_psnr", "lpips")

EXPECTED_SWITCHES = {
    "bicubic": "none",
    "baseline": "none",
    "A": "A",
    "B": "B",
    "AB": "A+B",
    "C": "C",
    "Bp": "Bp",
    "AC": "A+C",
    "BC": "B+C",
    "ABC": "A+B+C",
}
EXPECTED_PARAMS = {
    "bicubic": 0,
    "baseline": 37_200,
    "A": 37_200,
    "B": 24_752,
    "AB": 24_752,
    "C": 37_200,
    "Bp": 37_200,
    "AC": 37_200,
    "BC": 24_752,
    "ABC": 24_752,
}
B_FAMILY = frozenset({"B", "AB", "BC", "ABC"})


class StubLpips(torch.nn.Module):
    """오프라인·소형 합성 영상에서도 동작하는 LPIPS 대역(실제 AlexNet은 test_evaluation.py가 검증)."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x - y).pow(2).mean().view(1, 1, 1, 1)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture(scope="module")
def synthetic_dataset(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """`data.prepare`로 만든 작은 합성 패치 풀·테스트셋 4종과 그 압축 파일."""
    root = tmp_path_factory.mktemp("e2e_data")
    rng = np.random.default_rng(0)

    div2k_hr = root / "div2k_hr"
    div2k_hr.mkdir()
    for idx in range(2):
        img = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)
        Image.fromarray(img).save(div2k_hr / f"div2k_{idx:02d}.png")

    testsets_hr = root / "testsets_hr"
    for name in DATASETS:
        (testsets_hr / name).mkdir(parents=True)
        for idx, (h, w) in enumerate(((32, 40), (28, 28))):
            grad = np.linspace(0, 255, w, dtype=np.float64)[None, :, None].repeat(h, 0).repeat(3, 2)
            noisy = np.clip(grad + rng.normal(0, 20, grad.shape), 0, 255).astype(np.uint8)
            Image.fromarray(noisy).save(testsets_hr / name / f"img{idx}.png")

    data_dir = root / "prepared"
    pool_meta = create_patch_pool(
        div2k_hr,
        data_dir,
        scale=SCALE,
        patch_size_hr=PATCH_HR,
        num_patches=POOL_SIZE,
        pool_seed=POOL_SEED,
        degradation="bicubic",
        bicubic_rule="matlab_imresize_antialias",
    )
    prepare_testsets(
        testsets_hr,
        data_dir,
        scale=SCALE,
        dataset_names=list(DATASETS),
        degradation="bicubic",
        bicubic_rule="matlab_imresize_antialias",
    )
    archive = pack_archive(data_dir, root / "sr_data.zip")
    return archive, pool_meta.patch_pool_id


@pytest.fixture
def fair_config_path(tmp_path: Path, synthetic_dataset: tuple[Path, str]) -> Path:
    """실제 `fair_comparison.yaml`의 `pilot_determined`만 테스트용 작은 값으로 채운 설정 파일."""
    _, pool_id = synthetic_dataset
    fair = yaml.safe_load(REAL_FAIR_PATH.read_text(encoding="utf-8"))
    fair["pilot_determined"] = {
        "patch_pool_id": pool_id,
        "patch_pool_size": POOL_SIZE,
        "patch_size_hr": PATCH_HR,
        "patches_per_epoch": 8,
        "epochs": 1,
        "batch_size": 4,
        "learning_rate": 1e-3,
        "optimizer": "adam",
        "scheduler": "none",
        "augmentation": "rot90x4_hflip",
        "edge_loss_lambda": 0.1,
        "edge_top_q": 10,
        "representative_images": {name: {"median": "img0", "worst": "img1"} for name in DATASETS},
    }
    fair["infer_benchmark"].update(lr_height=12, lr_width=16, sr_height=48, sr_width=64, warmup_runs=1, repeat_runs=2)
    path = tmp_path / "fair_e2e.yaml"
    path.write_text(yaml.safe_dump(copy.deepcopy(fair), allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def code_repo(tmp_path: Path) -> Path:
    root = tmp_path / "code_repo"
    for relative in ("src/module.py", "scripts/run.py", "configs/rules.yaml"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    _git(root, "add", ".")
    _git(root, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def cli_and_commit(code_repo: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, str]:
    spec = importlib.util.spec_from_file_location("run_experiment", REPO_ROOT / "scripts" / "run_experiment.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPO_ROOT", code_repo)
    real_evaluate = trainer.evaluate_model
    monkeypatch.setattr(
        trainer, "evaluate_model", lambda *args, **kwargs: real_evaluate(*args, lpips_model=StubLpips(), **kwargs)
    )
    commit = _git(code_repo, "rev-parse", "HEAD")
    return module, commit


def _read_run_csvs(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    str_cols = {"run_id": str, "commit": str, "config_id": str, "patch_pool_id": str, "switches": str, "dataset": str, "status": str, "image_id": str}
    summary = pd.read_csv(run_dir / SUMMARY_FILENAME, keep_default_na=False, na_values=[""], dtype=str_cols)
    per_image = pd.read_csv(run_dir / PER_IMAGE_FILENAME, keep_default_na=False, na_values=[""], dtype=str_cols)
    return summary, per_image


def _run_one(
    cli: ModuleType,
    fair_path: Path,
    *,
    config_id: str,
    seed: int,
    data_dir: Path,
    output_dir: Path,
    checkpoint_dir: Path,
    archive: Path | None = None,
) -> None:
    argv = [
        "--config",
        config_id,
        "--seed",
        str(seed),
        "--device",
        "cpu",
        "--fair-config",
        str(fair_path),
        "--experiments-config",
        str(REAL_EXPERIMENTS_PATH),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--checkpoint-dir",
        str(checkpoint_dir),
    ]
    if archive is not None:
        argv += ["--data-archive", str(archive)]
    cli.main(argv)


def test_all_configs_run_end_to_end_on_tiny_synthetic_data(
    cli_and_commit: tuple[ModuleType, str],
    synthetic_dataset: tuple[Path, str],
    fair_config_path: Path,
    tmp_path: Path,
) -> None:
    """모든 구성이 작은 합성 데이터·1에폭에서 완주하고 형식에 맞는 summary/per_image 행을 생성해야 합니다."""
    cli, commit = cli_and_commit
    archive, pool_id = synthetic_dataset
    configs = yaml.safe_load(REAL_EXPERIMENTS_PATH.read_text(encoding="utf-8"))["configs"]
    assert set(configs) == set(EXPECTED_SWITCHES)

    data_dir = tmp_path / "local_data"
    output_dir = tmp_path / "runs"
    checkpoint_dir = tmp_path / "checkpoints"

    for idx, config_id in enumerate(configs):
        # 첫 실행에서 압축을 풀고 이후 실행은 풀린 데이터 폴더를 재사용해 전체 파이프라인을 통과한다.
        _run_one(
            cli,
            fair_config_path,
            config_id=config_id,
            seed=0,
            data_dir=data_dir,
            output_dir=output_dir,
            checkpoint_dir=checkpoint_dir,
            archive=archive if idx == 0 else None,
        )

        run_id = f"{commit}-{config_id}-s0"
        run_dir = output_dir / run_id
        assert run_dir.is_dir()

        summary, per_image = _read_run_csvs(run_dir)
        assert list(summary.columns) == SUMMARY_COLUMNS
        assert list(per_image.columns) == PER_IMAGE_COLUMNS
        assert list(summary["dataset"]) == list(DATASETS)
        assert len(per_image) == len(DATASETS) * 2
        assert set(summary["run_id"]) == {run_id}
        assert set(summary["commit"]) == {commit}
        assert set(summary["config_id"]) == {config_id}
        assert set(summary["seed"]) == {0}
        assert set(summary["patch_pool_id"]) == {pool_id}
        assert set(summary["switches"]) == {EXPECTED_SWITCHES[config_id]}
        assert set(summary["params"]) == {EXPECTED_PARAMS[config_id]}
        assert set(summary["status"]) == {"complete"}

        if config_id in B_FAMILY:
            assert summary["psnr_y_pre_rgb"].notna().all()
            assert np.isfinite(summary["psnr_y_pre_rgb"]).all()
        else:
            assert summary["psnr_y_pre_rgb"].isna().all()

        if config_id == "bicubic":
            assert (summary["infer_ms_net"] == 0.0).all()
            assert (summary["train_minutes"] == 0.0).all()
            assert not (run_dir / "train_log.json").exists()
            assert not (checkpoint_dir / run_id).exists()
        else:
            assert (summary["infer_ms_net"] > 0.0).all()
            assert (summary["train_minutes"] >= 0.0).all()
            log = json.loads((run_dir / "train_log.json").read_text(encoding="utf-8"))
            assert log["run_id"] == run_id
            assert log["status"] == "complete"
            assert log["epochs_done"] == log["epochs_total"] == 1
            assert log["params"] == EXPECTED_PARAMS[config_id]
            assert len(log["epoch_losses"]) == 1 and np.isfinite(log["epoch_losses"][0])
            assert str(tmp_path) not in json.dumps(log)
            assert (checkpoint_dir / run_id / "weights.pt").is_file()
            assert (checkpoint_dir / run_id / "state.pt").is_file()

        assert (summary["infer_ms_total"] > 0.0).all()
        for dataset_name in DATASETS:
            rows = per_image[per_image["dataset"] == dataset_name]
            s_row = summary[summary["dataset"] == dataset_name].iloc[0]
            for metric in METRICS:
                assert np.isfinite(s_row[metric])
                assert s_row[metric] == pytest.approx(float(rows[metric].mean()), abs=1e-12)
            for suffix in ("img0_median.png", "img0_median_roi.png", "img1_worst.png", "img1_worst_roi.png"):
                assert (run_dir / "images" / dataset_name / suffix).is_file()

    # 생성된 실행 기록 전체가 집계 모듈의 스키마 검증과 표 계산까지 통과해야 한다.
    summary_all, per_image_all = load_run_records(output_dir)
    validate_unique_runs(summary_all)
    tables = compute_result_tables(summary_all, expected_seeds=[0])
    assert len(summary_all) == len(configs) * len(DATASETS)
    assert len(per_image_all) == len(configs) * len(DATASETS) * 2
    assert set(tables["results"]["config_id"]) == set(configs)
    per_image_deltas = compute_per_image_deltas(summary_all, per_image_all, expected_seeds=[0])
    assert not per_image_deltas["per_image_summary"].empty


def test_same_config_and_seed_reproducible(
    cli_and_commit: tuple[ModuleType, str],
    synthetic_dataset: tuple[Path, str],
    fair_config_path: Path,
    tmp_path: Path,
) -> None:
    """같은 구성·시드를 두 번 실행하면 동일한 지표를 얻어야 합니다."""
    cli, commit = cli_and_commit
    archive, _ = synthetic_dataset
    configs_to_verify = tuple(EXPECTED_SWITCHES)
    timing_cols = ["infer_ms_net", "infer_ms_total", "train_minutes"]

    data_dir = tmp_path / "local_data"
    out_a, out_b = tmp_path / "runs_a", tmp_path / "runs_b"
    ckpt_a, ckpt_b = tmp_path / "ckpt_a", tmp_path / "ckpt_b"

    for idx, config_id in enumerate(configs_to_verify):
        _run_one(
            cli,
            fair_config_path,
            config_id=config_id,
            seed=0,
            data_dir=data_dir,
            output_dir=out_a,
            checkpoint_dir=ckpt_a,
            archive=archive if idx == 0 else None,
        )
        _run_one(
            cli,
            fair_config_path,
            config_id=config_id,
            seed=0,
            data_dir=data_dir,
            output_dir=out_b,
            checkpoint_dir=ckpt_b,
        )

        run_id = f"{commit}-{config_id}-s0"
        summary_a, per_a = _read_run_csvs(out_a / run_id)
        summary_b, per_b = _read_run_csvs(out_b / run_id)
        pd.testing.assert_frame_equal(summary_a.drop(columns=timing_cols), summary_b.drop(columns=timing_cols))
        pd.testing.assert_frame_equal(per_a, per_b)

        if config_id != "bicubic":
            log_a = json.loads((out_a / run_id / "train_log.json").read_text(encoding="utf-8"))
            log_b = json.loads((out_b / run_id / "train_log.json").read_text(encoding="utf-8"))
            assert log_a["epoch_losses"] == log_b["epoch_losses"]

    # 시드가 다르면 다른 학습 손실과 평가 지표가 나온다.
    out_seed1 = tmp_path / "runs_seed1"
    _run_one(
        cli,
        fair_config_path,
        config_id="baseline",
        seed=1,
        data_dir=data_dir,
        output_dir=out_seed1,
        checkpoint_dir=tmp_path / "ckpt_seed1",
    )
    s0, _ = _read_run_csvs(out_a / f"{commit}-baseline-s0")
    s1, _ = _read_run_csvs(out_seed1 / f"{commit}-baseline-s1")
    assert not np.allclose(s0["psnr_y"].to_numpy(), s1["psnr_y"].to_numpy())
