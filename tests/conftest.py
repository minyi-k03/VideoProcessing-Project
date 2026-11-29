"""로컬 CPU 테스트용 공용 합성 데이터 픽스처 (SPEC.md Testing Decisions)."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

from experiment_helpers import (
    DATASETS, PATCH_HR, POOL_ID, POOL_SIZE, REPO_ROOT, SCALE, SYNTHETIC_PILOT_DETERMINED, git,
)
from sr_pipeline.data.prepare import prepare_testsets
from sr_pipeline.engine import trainer


@pytest.fixture
def restore_global_random_state() -> Iterator[None]:
    """set_model_seed가 바꾸는 프로세스 전역 상태(random·numpy·torch CPU/CUDA 난수, cuDNN 플래그, 결정적 알고리즘
    모드, CUBLAS_WORKSPACE_CONFIG)를 테스트가 끝나면 되돌려 다른 테스트에 새지 않게 한다.
    쓰는 모듈은 `pytestmark = usefixtures(...)`로 켠다."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    cudnn_flags = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    deterministic_mode = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    cublas_config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    yield
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_flags
    torch.use_deterministic_algorithms(deterministic_mode[0], warn_only=deterministic_mode[1])
    if cublas_config is None:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas_config


@pytest.fixture
def synthetic_image_pair():
    """GPU 없이 테스트할 수 있는 작은 합성 (LR, HR) 텐서 쌍 스텁."""
    pytest.skip("Skeleton fixture: provide small deterministic RGB LR/HR tensors once implemented.")


class StubLpips(torch.nn.Module):
    """AlexNet 가중치를 받지 않고, 한 변 64화소 미만 합성 영상도 받는 LPIPS 대역."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x - y).pow(2).mean().view(1, 1, 1, 1)


@pytest.fixture(scope="module")
def prepared_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`data.prepare`가 만드는 것과 같은 구조(`patch_pool/`, `testsets/`)의 작은 합성 데이터 루트."""
    root = tmp_path_factory.mktemp("prepared")
    rng = np.random.default_rng(0)
    hr_root = root / "hr_src"
    for name in DATASETS:
        (hr_root / name).mkdir(parents=True)
        for index, (h, w) in enumerate(((32, 40), (28, 28))):
            base = np.linspace(0, 255, w, dtype=np.float64)[None, :, None].repeat(h, 0).repeat(3, 2)
            noisy = np.clip(base + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
            Image.fromarray(noisy).save(hr_root / name / f"img{index}.png")
    data = root / "data"
    prepare_testsets(hr_root, data, SCALE, list(DATASETS), "bicubic", "matlab_imresize_antialias")
    pool = data / "patch_pool"
    pool.mkdir()
    np.save(pool / "hr.npy", rng.integers(0, 256, (POOL_SIZE, PATCH_HR, PATCH_HR, 3), dtype=np.uint8))
    np.save(pool / "lr.npy", rng.integers(0, 256, (POOL_SIZE, PATCH_HR // SCALE, PATCH_HR // SCALE, 3), dtype=np.uint8))
    (pool / "metadata.json").write_text(
        json.dumps({"patch_pool_id": POOL_ID, "scale": SCALE, "num_patches": POOL_SIZE}), encoding="utf-8"
    )
    return data


@pytest.fixture
def fair_path(tmp_path: Path) -> Path:
    fair = yaml.safe_load((REPO_ROOT / "configs" / "fair_comparison.yaml").read_text(encoding="utf-8"))
    fair["pilot_determined"] = copy.deepcopy(SYNTHETIC_PILOT_DETERMINED)
    fair["infer_benchmark"].update(lr_height=12, lr_width=16, sr_height=48, sr_width=64, warmup_runs=1, repeat_runs=2)
    path = tmp_path / "fair_for_test.yaml"
    path.write_text(yaml.safe_dump(fair, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def code_repo(tmp_path: Path) -> Path:
    """코드 커밋을 조회할 임시 저장소(`src/`·`scripts/`·`configs/`가 커밋된 상태)."""
    root = tmp_path / "code_repo"
    for relative in ("src/module.py", "scripts/run.py", "configs/rules.yaml"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    git(root, "add", ".")
    git(root, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")
    return root


@pytest.fixture
def cli(code_repo: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_experiment", REPO_ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPO_ROOT", code_repo)
    real_evaluate = trainer.evaluate_model
    monkeypatch.setattr(
        trainer, "evaluate_model", lambda *args, **kwargs: real_evaluate(*args, lpips_model=StubLpips(), **kwargs)
    )
    return module
