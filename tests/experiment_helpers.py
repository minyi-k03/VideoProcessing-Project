"""T3.8과 T3.9에서 공용으로 쓰는 합성 데이터 상수와 실행 CLI 보조 함수. 픽스처는 `conftest.py`에 있다."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Set5", "Set14", "BSD100", "Urban100")
SCALE, PATCH_HR, POOL_SIZE, POOL_ID = 4, 16, 12, "synthetic_pool"
SYNTHETIC_PILOT_DETERMINED: dict[str, Any] = {
    "patch_pool_id": POOL_ID,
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


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


# `resolve_code_commit`이 코드 커밋을 정하는 경로(src/·scripts/·configs/·requirements.txt)마다 파일 하나씩.
CODE_REPO_FILES = ("src/module.py", "scripts/run.py", "configs/rules.yaml", "requirements.txt")


def init_code_repo(root: Path, extra_files: tuple[str, ...] = ()) -> Path:
    """`CODE_REPO_FILES`(와 `extra_files`)를 한 번에 커밋한 임시 저장소를 만든다."""
    for relative in (*CODE_REPO_FILES, *extra_files):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    git(root, "add", ".")
    git(root, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "init")
    return root


def clone_repo(source: Path, destination: Path, *, shallow: bool) -> Path:
    """`source`의 같은 커밋을 전체 이력(`shallow=False`) 또는 `--depth 1`로 clone한다."""
    depth = ["--depth", "1"] if shallow else []
    subprocess.run(["git", "clone", "-q", *depth, source.resolve().as_uri(), str(destination)], check=True)
    return destination


def commit_file(repo: Path, relative: str, text: str, message: str = "change") -> str:
    """`repo`에 파일 하나를 쓰고 그것만 커밋해 새 HEAD를 돌려준다. `results/…`면 실행 기록 커밋, `src/…`면 코드 커밋이다."""
    path = repo / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    git(repo, "add", "--", relative)
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


def args_for(tmp_path: Path, fair_path: Path, *, config: str = "baseline", seed: int = 0, **paths: Path) -> list[str]:
    """Colab·Kaggle에서 달라지는 것은 아래 경로 인자뿐이다."""
    argv = [
        "--config", config, "--seed", str(seed), "--device", "cpu",
        "--fair-config", str(fair_path),
        "--data-dir", str(paths.get("data_dir", tmp_path / "local_data")),
        "--output-dir", str(paths.get("output_dir", tmp_path / "records")),
        "--checkpoint-dir", str(paths.get("checkpoint_dir", tmp_path / "ckpt")),
    ]
    if "archive" in paths:
        argv += ["--data-archive", str(paths["archive"])]
    return argv


def only_run_dir(output_dir: Path) -> Path:
    (run_dir,) = [path for path in output_dir.iterdir() if path.is_dir()]
    return run_dir
