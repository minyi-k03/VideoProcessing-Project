"""진단·실행 기록의 코드 커밋 확인 (Task T2.5 후속, T6.2 시작 조건).

`diagnosis_settings.json`·실행 기록의 `commit`(SPEC 실행 기록 필드 이름)은 결과를 만든 코드를 가리킨다.
`HEAD`가 아니라 `src/`·`scripts/`·`configs/`·`requirements.txt`를 마지막으로 바꾼 커밋이므로, 실행 기록(`results/`)·문서·
노트북을 커밋해 `HEAD`가 바뀌어도 코드가 같으면 `commit`(그래서 `run_id`)이 같고, 의존성 파일이 바뀌면 달라진다.
코드·설정·의존성에 커밋되지 않은 변경이 있으면 멈춘다. 얕은 clone(`--depth`)은 이력이 잘려 같은 커밋에서도 `commit`이
달라지므로 `allow_dirty`와 무관하게 거부한다. `engine.trainer.check_git_clean`이 본 실행에서 같은 규칙을 쓴다.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

# 결과에 영향을 주는 코드·설정·의존성 경로. `commit`은 이 경로를 마지막으로 바꾼 커밋이다.
# results/는 진단·학습 결과가 생기는 곳, docs/·notebooks/는 결과에 영향이 없는 곳이라 확인하지도, 커밋 기준으로 삼지도 않는다.
# 한계: requirements.txt는 `>=` 하한만 적어서 이 규칙은 파일 편집만 추적하고 실제로 설치된 버전은 기록하지 못한다.
CODE_DIRS = ("src", "scripts", "configs")
CODE_FILES = ("requirements.txt",)
CODE_PATHS = CODE_DIRS + CODE_FILES
SR_GENERATION_SETTINGS_FILENAME = "sr_generation_settings.json"


def code_paths_label() -> str:
    """오류 메시지용 경로 목록: 폴더에만 `/`를 붙인다(`src/·scripts/·configs/·requirements.txt`)."""
    return "·".join([*(f"{path}/" for path in CODE_DIRS), *CODE_FILES])


def _git(repo_root: Path, *args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args], capture_output=True, text=True, check=True
        )
    except FileNotFoundError as error:
        raise RuntimeError("git을 찾을 수 없습니다. git이 설치된 환경의 저장소에서 실행하세요.") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"git {' '.join(args)} 실패({repo_root}): {error.stderr.strip()}") from error
    return result.stdout.strip()


def resolve_code_commit(repo_root: Path, *, allow_dirty: bool = False) -> str:
    """`repo_root` 저장소에서 `src/`·`scripts/`·`configs/`·`requirements.txt`를 마지막으로 바꾼 커밋을 돌려줍니다(`HEAD`가 아니다).

    얕은 clone(`--depth`)이면 `allow_dirty`와 무관하게 `RuntimeError`: 이력이 잘려 `git log`가 실제 마지막 코드 변경이 아닌
    가장 최근 커밋을 돌려주므로, 같은 커밋인데 전체 clone과 `commit`·`run_id`가 달라진다.
    코드·설정·의존성에 커밋되지 않은 변경(추적되지 않는 새 파일 포함)이 있으면 `RuntimeError`.
    `allow_dirty=True`면 멈추지 않고 `"<코드 커밋>-dirty"`를 돌려줘, 기록만 보고도 깨끗하지 않은 실행임을 알 수 있다.
    이 경로에 커밋 이력이 없는 저장소(예: `results/`만 커밋됨)는 가리킬 코드 커밋이 없어 `RuntimeError`.
    """
    if _git(repo_root, "rev-parse", "--is-shallow-repository") == "true":
        raise RuntimeError(
            f"얕은 clone(--depth)이라 코드 커밋을 정할 수 없습니다({repo_root}): 같은 커밋이어도 전체 clone과 commit·run_id가 "
            "달라져 재개·중복 거부가 어긋납니다. `git fetch --unshallow`로 전체 이력을 받은 뒤 다시 실행하세요."
        )
    commit = _git(repo_root, "log", "-n", "1", "--format=%H", "--", *CODE_PATHS)
    if not commit:
        raise RuntimeError(
            f"{code_paths_label()} 코드 경로에 커밋 이력이 없어 코드 커밋을 정할 수 없습니다"
            f"({repo_root}). 코드와 설정을 커밋한 저장소에서 실행하세요."
        )
    changes = _git(repo_root, "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    if not changes:
        return commit
    if allow_dirty:
        return f"{commit}-dirty"
    raise RuntimeError(
        f"{code_paths_label()}에 커밋되지 않은 변경이 있어 결과를 커밋으로 추적할 수 없습니다. "
        f"커밋한 뒤 다시 실행하세요(그래도 실행하려면 allow_dirty):\n{changes}"
    )
